"""Training / evaluation loops for the four methods of the paper's Table 18:

  zero-shot : pre-trained MLM + prompt, no training                        (evaluate only)
  LP        : linear probing - logistic regression on the frozen <mask> feature
  FT        : full fine-tuning with backpropagation + Adam(W), 1,000 steps, lr 1e-5, bs 8
  MeZO      : full fine-tuning with forward passes only, constant lr 1e-6, eps 1e-3, bs 64

Model selection follows the paper (App. E.3): evaluate on the k-shot *dev* set every 1/10 of
training and report *test* accuracy of the checkpoint with the best dev accuracy.
"""
from __future__ import annotations

import contextlib
import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import collate
from .mezo import MeZO


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def autocast_ctx(device: torch.device, amp: bool):
    if amp and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def to_device(batch: Dict[str, torch.Tensor], device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def model_inputs(batch):
    return {k: batch[k] for k in ("input_ids", "attention_mask", "mask_pos")}


def make_loader(features, batch_size, pad_id, shuffle, seed=0):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        features,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=g if shuffle else None,
        collate_fn=lambda fs: collate(fs, pad_id),
    )


# ----------------------------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, device, amp: bool = False) -> Dict[str, object]:
    """Accuracy (the paper's metric) plus macro-F1, mean CE loss, and per-example outputs."""
    from sklearn.metrics import f1_score

    was_training = model.training
    model.eval()
    all_logits, all_labels, all_idx = [], [], []
    for batch in loader:
        batch = to_device(batch, device)
        with autocast_ctx(device, amp):
            logits = model(**model_inputs(batch))
        all_logits.append(logits.float().cpu())
        all_labels.append(batch["labels"].cpu())
        all_idx.append(batch["idx"].cpu())
    model.train(was_training)
    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    probs = logits.softmax(-1)
    preds = probs.argmax(-1)
    return {
        "acc": float((preds == labels).float().mean()),
        "macro_f1": float(f1_score(labels.numpy(), preds.numpy(), average="macro")),
        "loss": float(F.cross_entropy(logits, labels)),
        "preds": preds.numpy(),
        "probs": probs.numpy(),
        "labels": labels.numpy(),
        "idx": torch.cat(all_idx).numpy(),
    }


def _scalar(m):  # strip per-example arrays for logging
    return {k: v for k, v in m.items() if not isinstance(v, np.ndarray)}


class BestTracker:
    """Keeps the test result of the checkpoint with the best dev accuracy (strict improvement,
    first occurrence wins - as in LM-BFF/MeZO's trainer)."""

    def __init__(self):
        self.best_dev = -1.0
        self.best_step = None
        self.best_test = None

    def update(self, step, dev, test) -> bool:
        if dev["acc"] > self.best_dev:
            self.best_dev, self.best_step, self.best_test = dev["acc"], step, test
            return True
        return False


def _eval_point(model, dev_loader, test_loader, device, eval_amp):
    dev = evaluate(model, dev_loader, device, eval_amp)
    test = evaluate(model, test_loader, device, eval_amp)
    return dev, test


# ----------------------------------------------------------------------------------------------
# FT: backpropagation + AdamW
# ----------------------------------------------------------------------------------------------
def train_ft(model, train_feats, dev_loader, test_loader, device, pad_id, *, steps=1000, lr=1e-5,
             batch_size=8, eval_every=100, seed=0, max_grad_norm=1.0, amp=False, eval_amp=False,
             save_best_to: Optional[str] = None, log=print):
    from transformers import get_linear_schedule_with_warmup

    model.to(device).train()  # train(): dropout ON (p = 0.1) - regularisation for backprop FT
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=0, num_training_steps=steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    loader = make_loader(train_feats, batch_size, pad_id, shuffle=True, seed=seed)
    it = iter(loader)
    tracker, history, curve = BestTracker(), [], []

    dev, test = _eval_point(model, dev_loader, test_loader, device, eval_amp)
    tracker.update(0, dev, test)
    curve.append({"step": 0, "dev_acc": dev["acc"], "test_acc": test["acc"], "dev_loss": dev["loss"], "test_loss": test["loss"]})
    if save_best_to:  # step 0 is the first "best" checkpoint; overwritten whenever dev improves
        torch.save({k: v.half().cpu() for k, v in model.state_dict().items()}, save_best_to)
    t0 = time.time()
    for step in range(1, steps + 1):
        try:
            batch = next(it)
        except StopIteration:  # new epoch (k=16 -> 32 examples -> 4 batches per epoch)
            it = iter(loader)
            batch = next(it)
        batch = to_device(batch, device)
        with autocast_ctx(device, amp):
            logits = model(**model_inputs(batch))                 # forward  [B,C]
            loss = F.cross_entropy(logits.float(), batch["labels"])  # mean CE over the batch
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()                              # backprop: dL/dtheta for all 355M params
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(opt)                                           # Adam: uses 2 extra state tensors / param
        scaler.update()
        sched.step()                                               # linear decay to 0
        history.append({"step": step, "loss": loss.item(), "lr": sched.get_last_lr()[0], "time": time.time() - t0})
        if step % eval_every == 0 or step == steps:
            dev, test = _eval_point(model, dev_loader, test_loader, device, eval_amp)
            improved = tracker.update(step, dev, test)
            curve.append({"step": step, "dev_acc": dev["acc"], "test_acc": test["acc"], "dev_loss": dev["loss"], "test_loss": test["loss"]})
            log(f"[FT] step {step:5d} loss {loss.item():.4f} dev {dev['acc']:.4f} test {test['acc']:.4f}"
                f"{'  *best*' if improved else ''}  ({time.time() - t0:.0f}s)")
            if improved and save_best_to:
                torch.save({k: v.half().cpu() for k, v in model.state_dict().items()}, save_best_to)
    return {"history": history, "curve": curve, "best_step": tracker.best_step, "best_dev_acc": tracker.best_dev,
            "best_test": tracker.best_test, "train_time_s": time.time() - t0}


# ----------------------------------------------------------------------------------------------
# MeZO: forward passes only
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def param_checksum(model) -> float:
    """float64 sum of all parameters - a fingerprint used to prove that replaying the saved
    trajectory rebuilds exactly the same weights."""
    return float(sum(p.double().sum() for p in model.parameters()))


def train_mezo(model, train_feats, dev_loader, test_loader, device, pad_id, *, steps=100_000, lr=1e-6,
               eps=1e-3, batch_size=64, eval_every=10_000, seed=0, weight_decay=0.0, amp=False,
               eval_amp=False, log_every=500, checksum_steps=(), save_best_to: Optional[str] = None, log=print):
    model.to(device).eval()  # eval(): dropout OFF - both losses of a step must see the same function
    for p in model.parameters():
        p.requires_grad_(True)   # "trainable" set; no .grad is ever allocated
    opt = MeZO(model.named_parameters(), lr=lr, eps=eps, weight_decay=weight_decay, seed=seed)
    loader = make_loader(train_feats, min(batch_size, len(train_feats)), pad_id, shuffle=True, seed=seed)
    it = iter(loader)
    tracker, history, curve = BestTracker(), [], []

    dev, test = _eval_point(model, dev_loader, test_loader, device, eval_amp)
    tracker.update(0, dev, test)
    curve.append({"step": 0, "dev_acc": dev["acc"], "test_acc": test["acc"], "dev_loss": dev["loss"], "test_loss": test["loss"]})
    t0 = time.time()
    run_loss, checksums = [], {0: param_checksum(model)}
    checksums["best"] = checksums[0]
    if save_best_to:
        torch.save({k: v.half().cpu() for k, v in model.state_dict().items()}, save_best_to)
    for step in range(1, steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        batch = to_device(batch, device)
        inputs, labels = model_inputs(batch), batch["labels"]

        def loss_fn():
            with autocast_ctx(device, amp):
                return F.cross_entropy(model(**inputs).float(), labels)

        loss, pg = opt.step(loss_fn)
        run_loss.append(loss)
        history.append({"step": step, "loss": loss, "projected_grad": pg})
        if step in checksum_steps:
            checksums[step] = param_checksum(model)
        if step % log_every == 0:
            log(f"[MeZO] step {step:6d} loss(avg {log_every}) {np.mean(run_loss[-log_every:]):.4f} "
                f"|pg| {np.mean(np.abs([h['projected_grad'] for h in history[-log_every:]])):.3f} "
                f"({(time.time() - t0) / step:.3f}s/step)")
        if step % eval_every == 0 or step == steps:
            dev, test = _eval_point(model, dev_loader, test_loader, device, eval_amp)
            improved = tracker.update(step, dev, test)
            curve.append({"step": step, "dev_acc": dev["acc"], "test_acc": test["acc"], "dev_loss": dev["loss"], "test_loss": test["loss"]})
            if improved:
                checksums["best"] = param_checksum(model)
                if save_best_to:
                    torch.save({k: v.half().cpu() for k, v in model.state_dict().items()}, save_best_to)
            log(f"[MeZO] step {step:6d} dev {dev['acc']:.4f} test {test['acc']:.4f}{'  *best*' if improved else ''}"
                f"  ({time.time() - t0:.0f}s)")
    return {"history": history, "curve": curve, "best_step": tracker.best_step, "best_dev_acc": tracker.best_dev,
            "best_test": tracker.best_test, "train_time_s": time.time() - t0, "trajectory": opt.trajectory,
            "checksums": {str(k): v for k, v in checksums.items()}}


# ----------------------------------------------------------------------------------------------
# LP: linear probing on frozen features
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def extract_features(model, loader, device):
    model.eval()
    feats, labels, idx = [], [], []
    for batch in loader:
        batch = to_device(batch, device)
        feats.append(model.mask_hidden(batch["input_ids"], batch["attention_mask"], batch["mask_pos"]).float().cpu())
        labels.append(batch["labels"].cpu())
        idx.append(batch["idx"].cpu())
    return torch.cat(feats).numpy(), torch.cat(labels).numpy(), torch.cat(idx).numpy()


def train_lp(model, train_loader, dev_loader, test_loader, device, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score

    Xtr, ytr, _ = extract_features(model, train_loader, device)
    Xdv, ydv, _ = extract_features(model, dev_loader, device)
    Xte, yte, ite = extract_features(model, test_loader, device)
    clf = LogisticRegression(max_iter=5000, random_state=seed).fit(Xtr, ytr)
    out = {}
    for name, X, y, ids in (("dev", Xdv, ydv, None), ("test", Xte, yte, ite)):
        probs = clf.predict_proba(X)
        preds = probs.argmax(-1)
        out[name] = {"acc": float((preds == y).mean()), "macro_f1": float(f1_score(y, preds, average="macro")),
                     "preds": preds, "probs": probs, "labels": y, "idx": ids}
    return out
