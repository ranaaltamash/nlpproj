"""Run ONE experiment and write its raw outputs.

Examples
--------
python -m mezo_repro.run --method zeroshot --seed 13
python -m mezo_repro.run --method lp       --seed 13
python -m mezo_repro.run --method ft       --seed 13 --steps 1000 --lr 1e-5 --bs 8  --eval-every 100
python -m mezo_repro.run --method mezo     --seed 13 --steps 20000 --lr 1e-6 --eps 1e-3 --bs 64 --eval-every 1000
python -m mezo_repro.run --method mezo     --seed 13 --no-prompt --steps 5000 ...      (ablation)

Outputs (results/runs/<tag>/): metrics.json, curve.csv, history.csv, test_predictions.csv,
                               trajectory.npz (MeZO only)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time

import numpy as np
import pandas as pd
import torch


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, choices=["zeroshot", "lp", "ft", "mezo"])
    ap.add_argument("--model", default="roberta-large")
    ap.add_argument("--seed", type=int, default=13, help="data seed (LM-BFF: 13,21,42,87,100); also the training seed")
    ap.add_argument("--k", type=int, default=16, help="examples per class in train and in dev")
    ap.add_argument("--no-prompt", action="store_true", help="ablation: [CLS] head instead of prompt + MLM head")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--eps", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=500, help="MeZO: print running loss every N steps")
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--amp", action="store_true", help="fp16 autocast for training forward passes")
    ap.add_argument("--eval-amp", action="store_true", help="fp16 autocast for evaluation")
    ap.add_argument("--max-test", type=int, default=0, help="debug: cap the test set (0 = all 872)")
    ap.add_argument("--save-best", action="store_true", help="save best-dev weights (fp16) for the demo")
    ap.add_argument("--out-dir", default="results/runs")
    ap.add_argument("--tag", default=None)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    from transformers import AutoTokenizer

    from .data import PromptEncoder, check_leakage, kshot_split, load_sst2
    from .model import build_model, count_parameters
    from .train import evaluate, make_loader, set_seed, train_ft, train_lp, train_mezo

    prompt = not args.no_prompt
    tag = args.tag or f"{args.method}{'' if prompt else '-noprompt'}_seed{args.seed}"
    out = os.path.join(args.out_dir, tag)
    os.makedirs(out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    t_start = time.time()

    # ---- data -------------------------------------------------------------------------------
    train_all, test_ex = load_sst2()
    train_ex, dev_ex = kshot_split(train_all, args.k, args.seed)
    if args.max_test:
        test_ex = test_ex[: args.max_test]
    leakage = check_leakage(train_ex, dev_ex, test_ex)
    tok = AutoTokenizer.from_pretrained(args.model)
    enc = PromptEncoder(tok, prompt=prompt, max_len=args.max_len)
    train_f, dev_f, test_f = (enc.encode_examples(x) for x in (train_ex, dev_ex, test_ex))
    pad = tok.pad_token_id
    dev_loader = make_loader(dev_f, 64, pad, shuffle=False)
    test_loader = make_loader(test_f, 64, pad, shuffle=False)
    print(f"[data] train {len(train_f)} dev {len(dev_f)} test {len(test_f)} leakage {leakage} "
          f"label_word_ids {enc.label_word_ids}", flush=True)

    # ---- model ------------------------------------------------------------------------------
    model = build_model(args.model, prompt, enc.label_word_ids).to(device)
    n_params = count_parameters(model)
    print(f"[model] {args.model} prompt={prompt} trainable params {n_params/1e6:.1f}M device {device}", flush=True)
    log = lambda s: print(s, flush=True)

    result, extra = {}, {}
    if args.method == "zeroshot":
        assert prompt, "zero-shot needs the prompt (a random [CLS] head is meaningless)"
        dev = evaluate(model, dev_loader, device, args.eval_amp)
        test = evaluate(model, test_loader, device, args.eval_amp)
        result = {"best_dev_acc": dev["acc"], "best_step": 0, "best_test": test}
    elif args.method == "lp":
        train_loader = make_loader(train_f, 64, pad, shuffle=False)
        r = train_lp(model, train_loader, dev_loader, test_loader, device, seed=args.seed)
        result = {"best_dev_acc": r["dev"]["acc"], "best_step": 0, "best_test": r["test"]}
    elif args.method == "ft":
        result = train_ft(model, train_f, dev_loader, test_loader, device, pad, steps=args.steps, lr=args.lr,
                          batch_size=args.bs, eval_every=args.eval_every, seed=args.seed, amp=args.amp,
                          eval_amp=args.eval_amp, save_best_to=os.path.join(out, "best_fp16.pt") if args.save_best else None,
                          log=log)
    elif args.method == "mezo":
        result = train_mezo(model, train_f, dev_loader, test_loader, device, pad, steps=args.steps, lr=args.lr,
                            eps=args.eps, batch_size=args.bs, eval_every=args.eval_every, seed=args.seed,
                            weight_decay=args.wd, amp=args.amp, eval_amp=args.eval_amp,
                            checksum_steps=(min(1000, args.steps),), log_every=args.log_every,
                            save_best_to=os.path.join(out, "best_fp16.pt") if args.save_best else None, log=log)
        traj = np.array(result.pop("trajectory"), dtype=np.float64)
        np.savez_compressed(os.path.join(out, "trajectory.npz"), seed=traj[:, 0].astype(np.int64),
                            projected_grad=traj[:, 1], lr=args.lr, eps=args.eps, wd=args.wd,
                            best_step=result["best_step"], model=args.model)

    # ---- write outputs ----------------------------------------------------------------------
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    bt = result["best_test"]
    p, r, f, _ = precision_recall_fscore_support(bt["labels"], bt["preds"], labels=[0, 1], zero_division=0)
    sent = {e.idx: e.sentence for e in test_ex}
    pd.DataFrame({
        "idx": bt["idx"], "sentence": [sent[int(i)] for i in bt["idx"]], "label": bt["labels"],
        "pred": bt["preds"], "p_negative": bt["probs"][:, 0], "p_positive": bt["probs"][:, 1],
    }).to_csv(os.path.join(out, "test_predictions.csv"), index=False)
    for key in ("curve", "history"):
        if key in result:
            pd.DataFrame(result[key]).to_csv(os.path.join(out, f"{key}.csv"), index=False)

    metrics = {
        "tag": tag, "method": args.method, "prompt": prompt, "seed": args.seed, "k": args.k, "model": args.model,
        "test_acc": bt["acc"], "test_macro_f1": bt["macro_f1"], "best_dev_acc": result["best_dev_acc"],
        "best_step": result["best_step"], "precision": p.tolist(), "recall": r.tolist(), "f1": f.tolist(),
        "confusion_matrix": confusion_matrix(bt["labels"], bt["preds"], labels=[0, 1]).tolist(),
        "n_train": len(train_f), "n_dev": len(dev_f), "n_test": len(test_f), "leakage": leakage,
        "trainable_params": n_params, "param_checksums": result.get("checksums"), "train_time_s": result.get("train_time_s", 0.0),
        "wall_time_s": time.time() - t_start,
        "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None,
        "config": vars(args),
        "env": {"torch": torch.__version__, "python": platform.python_version(),
                "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"},
    }
    with open(os.path.join(out, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"[done] {tag}: test acc {bt['acc']:.4f} (best dev {result['best_dev_acc']:.4f} @ step {result['best_step']}) "
          f"wall {metrics['wall_time_s']:.0f}s peak mem {metrics['peak_gpu_mem_gb']}", flush=True)
    return metrics


if __name__ == "__main__":
    main()
