"""Peak GPU memory of inference vs MeZO vs backprop fine-tuning (paper Fig. 3 / Table 22).

Paper protocol (App. E.7): per-device batch size 1, MultiRC-length inputs (~400 tokens), plain
HF transformers, no gradient checkpointing. We use random token ids of length 400 (memory does not
depend on *which* tokens) and measure torch.cuda.max_memory_allocated / max_memory_reserved.
Every configuration runs in a fresh subprocess so the CUDA caching allocator starts empty.

  inference : fp16 weights, torch.no_grad() forward
  mezo      : fp16 weights, 3 full MeZO steps (2 forwards + in-place perturb/update)
  ft        : fp32 master weights + AdamW, fp16 autocast forward, backward, optimizer step
              (standard mixed-precision recipe; needs ~16 bytes/param before activations)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

import torch


def _load(model_name, dtype):
    from transformers import AutoModelForCausalLM, AutoModelForMaskedLM

    cls = AutoModelForMaskedLM if "roberta" in model_name or "bert" in model_name else AutoModelForCausalLM
    from .model import hf_from_pretrained

    return hf_from_pretrained(cls, model_name, dtype)


def profile_one(model_name: str, method: str, seq_len: int = 400, bs: int = 1, steps: int = 3):
    from .mezo import MeZO

    dev = torch.device("cuda")
    torch.manual_seed(0)
    dtype = torch.float16 if method in ("inference", "mezo") else torch.float32
    model = _load(model_name, dtype).to(dev)
    vocab = model.config.vocab_size
    ids = torch.randint(5, vocab - 1, (bs, seq_len), device=dev)
    batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids}
    weights_gb = torch.cuda.memory_allocated() / 2**30
    torch.cuda.reset_peak_memory_stats()
    if method == "inference":
        model.eval()
        with torch.no_grad():
            for _ in range(steps):
                model(**batch).loss.item()
    elif method == "mezo":
        model.eval()
        opt = MeZO(model.named_parameters(), lr=1e-6, eps=1e-3)
        for _ in range(steps):
            opt.step(lambda: model(**batch).loss)
    elif method == "ft":
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
        scaler = torch.amp.GradScaler("cuda")
        for _ in range(steps):
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(**batch).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
    else:
        raise ValueError(method)
    torch.cuda.synchronize()
    return {"model": model_name, "method": method, "seq_len": seq_len, "bs": bs,
            "n_params_M": sum(p.numel() for p in model.parameters()) / 1e6,
            "weights_gb": weights_gb,
            "peak_allocated_gb": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / 2**30, "status": "ok"}


def profile_all(models, methods, seq_len=400, out_csv="results/memory/memory_profile.csv"):
    """Runs each (model, method) in a subprocess; an OOM is recorded, not raised."""
    import os

    import pandas as pd

    rows = []
    for m in models:
        for meth in methods:
            cmd = [sys.executable, "-m", "mezo_repro.memory", "--model", m, "--method", meth, "--seq-len", str(seq_len)]
            p = subprocess.run(cmd, capture_output=True, text=True)
            line = [l for l in p.stdout.splitlines() if l.startswith("{")]
            if p.returncode == 0 and line:
                row = json.loads(line[-1])
            else:
                oom = "out of memory" in (p.stderr + p.stdout).lower()
                row = {"model": m, "method": meth, "seq_len": seq_len, "status": "OOM" if oom else "error",
                       "error_tail": (p.stderr or p.stdout)[-300:]}
            print(row, flush=True)
            rows.append(row)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--method", required=True, choices=["inference", "mezo", "ft"])
    ap.add_argument("--seq-len", type=int, default=400)
    a = ap.parse_args()
    print(json.dumps(profile_one(a.model, a.method, a.seq_len)), flush=True)
