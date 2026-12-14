"""Live demo: classify NEW sentences (not in SST-2) with zero-shot / MeZO / FT models.

    # zero-shot (no checkpoint needed, works on CPU)
    python -m mezo_repro.demo --mode zeroshot "The plot was thin but the acting rescued it."

    # MeZO: rebuild the fine-tuned model from pre-trained weights + trajectory (GPU, same type as training)
    python -m mezo_repro.demo --mode mezo --trajectory results/runs/mezo_seed42/trajectory.npz "..."

    # FT: load saved fp16 best-dev weights
    python -m mezo_repro.demo --mode ft --weights /kaggle/working/.../best_fp16.pt "..."

For each sentence it prints the exact model input (tokens), P(negative), P(positive), the
prediction, and the top-5 vocabulary words the MLM head puts at <mask> - showing that the
classifier really is a language model "filling in the blank".
"""
from __future__ import annotations

import argparse
import time
from typing import List

import numpy as np
import torch

from .data import LABEL_NAMES, PromptEncoder, collate
from .mezo import MeZO
from .model import PromptMLMClassifier


def load_model(mode: str, model_name="roberta-large", trajectory=None, weights=None, upto_best=True, device=None):
    from transformers import AutoTokenizer

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    enc = PromptEncoder(tok, prompt=True)
    model = PromptMLMClassifier(model_name, enc.label_word_ids).to(device).eval()
    if mode == "mezo":
        z = np.load(trajectory)
        n = int(z["best_step"]) if upto_best else len(z["seed"])
        opt = MeZO(model.named_parameters(), lr=float(z["lr"]), eps=float(z["eps"]), weight_decay=float(z["wd"]))
        t0 = time.time()
        opt.replay(zip(z["seed"][:n], z["projected_grad"][:n]), exact=True)
        print(f"[demo] rebuilt MeZO model from {n} recorded steps in {time.time() - t0:.0f}s "
              f"(trajectory file: {len(z['seed'])} steps)")
    elif mode == "ft":
        sd = torch.load(weights, map_location="cpu")
        model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
    return model, tok, enc, device


@torch.no_grad()
def predict(model, tok, enc, sentences: List[str], device, topk=5):
    feats = []
    for i, s in enumerate(sentences):
        f = enc.encode(s.strip())
        f.update(label=0, idx=i)
        feats.append(f)
    b = {k: v.to(device) for k, v in collate(feats, tok.pad_token_id).items()}
    h = model.mask_hidden(b["input_ids"], b["attention_mask"], b["mask_pos"])
    vocab_logits = model.mlm.lm_head(h)                       # [B,V]
    class_logits = vocab_logits[:, model.label_word_ids]      # [B,2]
    probs = class_logits.float().softmax(-1).cpu().numpy()
    top = vocab_logits.topk(topk, dim=-1).indices.cpu().tolist()
    out = []
    for i, s in enumerate(sentences):
        out.append({
            "sentence": s,
            "model_input": tok.convert_ids_to_tokens(feats[i]["input_ids"]),
            "p_negative": float(probs[i, 0]), "p_positive": float(probs[i, 1]),
            "prediction": LABEL_NAMES[int(probs[i].argmax())],
            "top_mask_words": [tok.decode([t]).strip() for t in top[i]],
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sentences", nargs="+")
    ap.add_argument("--mode", default="zeroshot", choices=["zeroshot", "mezo", "ft"])
    ap.add_argument("--trajectory")
    ap.add_argument("--weights")
    ap.add_argument("--full-trajectory", action="store_true", help="replay all steps, not only up to best dev")
    a = ap.parse_args()
    model, tok, enc, device = load_model(a.mode, trajectory=a.trajectory, weights=a.weights, upto_best=not a.full_trajectory)
    for r in predict(model, tok, enc, a.sentences, device):
        print("-" * 80)
        print("input  :", " ".join(r["model_input"]))
        print(f"P(neg)={r['p_negative']:.3f}  P(pos)={r['p_positive']:.3f}  ->  {r['prediction'].upper()}")
        print("top <mask> fillers:", r["top_mask_words"])


if __name__ == "__main__":
    main()
