"""Why is our linear-probing (LP) baseline 8 points above the paper's? A controlled check.

Our LP (train.py: train_lp) fits sklearn LogisticRegression(C=1) on the raw final-layer hidden state
at the <mask> position. The official MeZO code (medium_models/src/linearhead_trainer.py) instead
  (1) hooks the *input of lm_head.decoder*, i.e. the <mask> state after the LM head's
      dense -> GELU -> LayerNorm transform, and
  (2) fits LogisticRegressionCV (5-fold cross-validation over 10 values of C on the 32 examples).
This script crosses the two choices (2 features x 2 classifiers) on the same 5 k-shot seeds, so the
gap can be attributed to a concrete cause instead of guessed. Frozen model, forward passes only:
it runs on CPU in a few minutes.

    python -m mezo_repro.lp_variants --out results/lp_variants
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch


@torch.no_grad()
def features(model, feats, pad_id, device, bs=32):
    """Returns (raw <mask> hidden state, input of lm_head.decoder) for a list of encoded examples."""
    from .data import collate

    store = {}
    hook = model.mlm.lm_head.decoder.register_forward_hook(lambda m, i, o: store.__setitem__("x", i[0]))
    raw, dec = [], []
    try:
        for s in range(0, len(feats), bs):
            b = {k: v.to(device) for k, v in collate(feats[s:s + bs], pad_id).items()}
            h = model.mask_hidden(b["input_ids"], b["attention_mask"], b["mask_pos"])
            model.mlm.lm_head(h)                       # fires the hook: decoder input = LN(GELU(dense(h)))
            raw.append(h.float().cpu())
            dec.append(store["x"].float().cpu())
    finally:
        hook.remove()
    return torch.cat(raw).numpy(), torch.cat(dec).numpy()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="roberta-large")
    ap.add_argument("--seeds", default="13,21,42,87,100")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--out", default="results/lp_variants")
    args = ap.parse_args(argv)

    from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
    from transformers import AutoTokenizer

    from .data import PromptEncoder, kshot_split, load_sst2
    from .model import PromptMLMClassifier

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    enc = PromptEncoder(tok, prompt=True)
    model = PromptMLMClassifier(args.model, enc.label_word_ids).to(device).eval()
    train_all, test = load_sst2()
    y_te = np.array([e.label for e in test])
    te_raw, te_dec = features(model, enc.encode_examples(test), tok.pad_token_id, device)
    print(f"test features {te_raw.shape} in {time.time() - t0:.0f}s", flush=True)

    clfs = {"LogReg C=1 (ours)": lambda s: LogisticRegression(max_iter=5000, random_state=s),
            "LogRegCV (official)": lambda s: LogisticRegressionCV(max_iter=5000, random_state=0)}
    rows = []
    for seed in [int(s) for s in args.seeds.split(",")]:
        tr, _ = kshot_split(train_all, args.k, seed)
        y_tr = np.array([e.label for e in tr])
        tr_raw, tr_dec = features(model, enc.encode_examples(tr), tok.pad_token_id, device)
        for fname, Xtr, Xte in (("raw <mask> hidden (ours)", tr_raw, te_raw),
                                ("lm_head.decoder input (official)", tr_dec, te_dec)):
            for cname, make in clfs.items():
                clf = make(seed).fit(Xtr, y_tr)
                acc = float((clf.predict(Xte) == y_te).mean())
                C = float(np.ravel(clf.C_)[0]) if hasattr(clf, "C_") else 1.0
                rows.append(dict(seed=seed, feature=fname, classifier=cname, test_acc=acc, C=C))
                print(f"seed {seed:3d} | {fname:34s} | {cname:20s} | acc {100 * acc:5.1f} | C {C:.4g}", flush=True)

    import pandas as pd
    os.makedirs(args.out, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "lp_variants.csv"), index=False)
    summ = (df.groupby(["feature", "classifier"])["test_acc"].agg(["mean", "std"]) * 100).round(2).reset_index()
    summ.to_csv(os.path.join(args.out, "lp_variants_summary.csv"), index=False)
    print(summ.to_string(index=False))
    with open(os.path.join(args.out, "env.json"), "w") as f:
        json.dump({"device": device, "torch": torch.__version__, "seconds": time.time() - t0}, f, indent=1)


if __name__ == "__main__":
    main()
