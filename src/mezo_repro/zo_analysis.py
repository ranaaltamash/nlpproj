"""Own extension (not in the paper): how good is MeZO's gradient estimate, really?

For one fixed k-shot training batch we compute the TRUE gradient g = dL/dtheta by backprop, then
for many random directions z (the same seeds MeZO would use) compare

    SPSA estimate      pg  = [L(theta + eps z) - L(theta - eps z)] / (2 eps)
    exact value        dd  = z . g            (directional derivative, what pg approximates)

Questions answered
  1. Finite-difference accuracy  |pg - dd| / |dd|  as a function of eps, in fp32 vs fp16 autocast.
     (Too large eps -> curvature/truncation error; too small eps -> floating-point cancellation.)
  2. Direction quality: cosine(pg*z, g) for one direction, and for the average of n directions
     (n-SPSA). Theory for Gaussian z in d dimensions: E|cos| = sqrt(2/(pi d)) for n = 1, and
     cos ~ sqrt(n/d) for n directions - i.e. ~ 5e-5 for d = 355M. MeZO still works because the
     *effective* (Hessian) rank of fine-tuning is tiny (paper Sec. 4), not because each step is a
     good gradient.
  3. Norm: |pg * z| is roughly sqrt(d) times |g| (|z| ~ sqrt(d), |pg| ~ |g|). Only the tiny
     component along g is signal; the rest is noise that averages out over steps. This is why the
     MeZO learning rate (1e-6) must be much smaller than the Adam/SGD one (1e-5).
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


@torch.no_grad()
def directional_derivative(params, grads, seed):
    """Regenerates z exactly as MeZO does (manual_seed, then per-tensor draws in order) and returns
    (z.g, |z|^2, sum(z))."""
    torch.manual_seed(seed)
    dot, sq = 0.0, 0.0
    for p, g in zip(params, grads):
        z = torch.normal(mean=0.0, std=1.0, size=p.shape, device=p.device, dtype=p.dtype)
        dot += float((z.double() * g.double()).sum())
        sq += float((z.double() ** 2).sum())
    return dot, sq


def run(model_name="roberta-large", seed=13, n_dirs=16, eps_list=(1e-1, 1e-2, 1e-3, 1e-4, 1e-5),
        out_dir="results/zo_analysis", max_len=128):
    from transformers import AutoTokenizer

    from .data import PromptEncoder, kshot_split, load_sst2
    from .mezo import MeZO
    from .model import PromptMLMClassifier
    from .data import collate
    from .train import set_seed

    os.makedirs(out_dir, exist_ok=True)
    set_seed(seed)
    dev = torch.device("cuda")
    train_all, _ = load_sst2()
    tr, _ = kshot_split(train_all, 16, seed)
    tok = AutoTokenizer.from_pretrained(model_name)
    enc = PromptEncoder(tok, True, max_len)
    batch = collate(enc.encode_examples(tr), tok.pad_token_id)
    batch = {k: v.to(dev) for k, v in batch.items()}
    inputs = {k: batch[k] for k in ("input_ids", "attention_mask", "mask_pos")}

    model = PromptMLMClassifier(model_name, enc.label_word_ids).to(dev).eval()
    params = [p for _, p in model.named_parameters() if p.requires_grad]
    d = sum(p.numel() for p in params)

    # 1) true gradient (fp32, dropout off - the same function MeZO differentiates)
    model.zero_grad(set_to_none=True)
    loss0 = F.cross_entropy(model(**inputs).float(), batch["labels"])
    loss0.backward()
    grads = [p.grad.detach().clone() for p in params]
    gnorm = math.sqrt(sum(float((g.double() ** 2).sum()) for g in grads))
    model.zero_grad(set_to_none=True)
    for p in params:
        p.grad = None

    rng = np.random.RandomState(1234)
    seeds = [int(s) for s in rng.randint(1_000_000_000, size=n_dirs)]
    exact = {s: directional_derivative(params, grads, s) for s in seeds}
    del grads
    torch.cuda.empty_cache()

    def make_loss(amp):
        def loss_fn():
            if amp:
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(**inputs)
            else:
                out = model(**inputs)
            return F.cross_entropy(out.float(), batch["labels"])
        return loss_fn

    rows = []
    for precision in ("fp32", "fp16"):
        loss_fn = make_loss(precision == "fp16")
        for eps in eps_list:
            opt = MeZO(model.named_parameters(), lr=0.0, eps=eps)
            for s in seeds:
                with torch.no_grad():
                    opt.perturb(s, +1.0); lp = float(loss_fn())
                    opt.perturb(s, -2.0); lm = float(loss_fn())
                    opt.perturb(s, +1.0)
                pg = (lp - lm) / (2 * eps)
                dd, zsq = exact[s]
                rows.append({"precision": precision, "eps": eps, "seed": s, "l_plus": lp, "l_minus": lm,
                             "projected_grad": pg, "z_dot_g": dd, "z_norm": math.sqrt(zsq),
                             "rel_err": abs(pg - dd) / max(abs(dd), 1e-12),
                             "cos_single": (np.sign(pg) * dd) / (math.sqrt(zsq) * gnorm)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "zo_estimates.csv"), index=False)

    # n-SPSA cosine, using fp32 / eps=1e-3 estimates (cross terms z_i.z_j ~ sqrt(d) << d are ignored)
    sub = df[(df.precision == "fp32") & (df.eps == 1e-3)].reset_index(drop=True)
    nspsa = []
    for n in range(1, len(sub) + 1):
        s = sub.iloc[:n]
        num = float((s.projected_grad * s.z_dot_g).sum()) / n
        den = math.sqrt(float((s.projected_grad ** 2 * s.z_norm ** 2).sum())) / n * gnorm
        nspsa.append({"n": n, "cos": num / den, "theory_sqrt_n_over_d": math.sqrt(n / d)})
    pd.DataFrame(nspsa).to_csv(os.path.join(out_dir, "nspsa_cosine.csv"), index=False)

    summary = {
        "d_params": d, "loss_at_theta": float(loss0), "true_grad_norm": gnorm, "n_dirs": n_dirs,
        "median_rel_err": df.groupby(["precision", "eps"]).rel_err.median().unstack(0).to_dict(),
        "mean_abs_cos_single_fp32_eps1e-3": float(sub.cos_single.abs().mean()),
        "theory_E_abs_cos_single": math.sqrt(2 / (math.pi * d)),
        "estimate_norm_over_true_norm_fp32_eps1e-3": float((sub.projected_grad.abs() * sub.z_norm).mean() / gnorm),
    }
    summary["median_rel_err"] = {str(k): {str(e): v for e, v in vals.items()} for k, vals in summary["median_rel_err"].items()}
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2), flush=True)
    return df, summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-dirs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out-dir", default="results/zo_analysis")
    a = ap.parse_args()
    run(seed=a.seed, n_dirs=a.n_dirs, out_dir=a.out_dir)
