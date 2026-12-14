"""Data pipeline: SST-2 -> k-shot splits -> prompt-formatted token ids -> padded batches.

Paper protocol (MeZO App. E.1, inherited from LM-BFF, Gao et al. 2021):
  * train / dev  : k examples *per class* sampled from the GLUE SST-2 training set
                   (train = first k of each class after a seeded shuffle, dev = the next k)
  * test         : the original GLUE SST-2 validation set (872 sentences; the real test labels
                   are hidden), capped at 1,000 examples - so all 872 are used.
  * data seeds   : {13, 21, 42, 87, 100}

`kshot_split` re-implements LM-BFF's `tools/generate_k_shot_data.py` index-for-index:
`np.random.seed(seed); np.random.shuffle(lines)` permutes a list of length N in a way that only
depends on N and the seed, so shuffling indices gives exactly the official split.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

# ----------------------------------------------------------------------------------------------
# Task definition (MeZO Table 13):  "<S1> It was [MASK] ."   label words {terrible, great}
# ----------------------------------------------------------------------------------------------
LABEL_NAMES = {0: "negative", 1: "positive"}
# The leading space matters: RoBERTa's byte-level BPE encodes " great" as the single token
# 'Ġgreat' (id 372) - the word as it appears *after* a space, which is how it would follow "was".
LABEL_WORDS = {0: " terrible", 1: " great"}
TEMPLATE_PREFIX = " It was"   # text between the sentence and the mask token
TEMPLATE_SUFFIX = "."         # text after the mask token
LMBFF_SEEDS = (13, 21, 42, 87, 100)


@dataclass
class Example:
    idx: int          # index in the original HF split (traceability for error analysis)
    sentence: str
    label: int


def clean_sentence(s: str) -> str:
    """GLUE SST-2 sentences are already lower-cased & tokenised by spaces (e.g. "it 's a charming
    ... "). The only cleaning we do is stripping the trailing space that most lines carry, so the
    template does not create a double space (which BPE would turn into an extra 'Ġ' token)."""
    return " ".join(s.strip().split())


def load_sst2(cache_dir: str | None = None):
    """Returns (train_examples, validation_examples) from the GLUE SST-2 dataset on the HF Hub."""
    from datasets import load_dataset

    ds = load_dataset("nyu-mll/glue", "sst2", cache_dir=cache_dir)
    train = [Example(i, clean_sentence(r["sentence"]), int(r["label"])) for i, r in enumerate(ds["train"])]
    val = [Example(i, clean_sentence(r["sentence"]), int(r["label"])) for i, r in enumerate(ds["validation"])]
    return train, val


def kshot_split(train: Sequence[Example], k: int, seed: int):
    """LM-BFF k-shot sampling: shuffle with `seed`, take the first k of each class as train and
    the next k of each class as dev. Train and dev are therefore disjoint by construction."""
    order = list(range(len(train)))
    np.random.seed(seed)
    np.random.shuffle(order)
    by_label: Dict[int, List[Example]] = {}
    for i in order:
        ex = train[i]
        by_label.setdefault(ex.label, []).append(ex)
    tr, dv = [], []
    for label in by_label:  # LM-BFF iterates labels in first-seen order
        tr += by_label[label][:k]
        dv += by_label[label][k: 2 * k]
    return tr, dv


def check_leakage(train: Sequence[Example], dev: Sequence[Example], test: Sequence[Example]) -> Dict[str, int]:
    """Counts exact-string overlaps between splits (should all be 0)."""
    s = lambda xs: {x.sentence for x in xs}
    return {
        "train&dev": len(s(train) & s(dev)),
        "train&test": len(s(train) & s(test)),
        "dev&test": len(s(dev) & s(test)),
    }


# ----------------------------------------------------------------------------------------------
# Encoding
# ----------------------------------------------------------------------------------------------
class PromptEncoder:
    """Turns a sentence into model inputs.

    prompt=True  (the paper's setting):
        <s> {sentence} It was <mask> . </s>          -> input_ids, attention_mask, mask_pos
    prompt=False (ablation, App. A.1 "No Prompt"):
        <s> {sentence} </s>                           -> classified from the <s> ([CLS]) vector
    """

    def __init__(self, tokenizer, prompt: bool = True, max_len: int = 128):
        self.tok = tokenizer
        self.prompt = prompt
        self.max_len = max_len
        enc = lambda t: tokenizer.encode(t, add_special_tokens=False)
        self.prefix_ids = enc(TEMPLATE_PREFIX)
        self.suffix_ids = enc(TEMPLATE_SUFFIX)
        self.label_word_ids = []
        for c in sorted(LABEL_WORDS):
            ids = enc(LABEL_WORDS[c])
            assert len(ids) == 1, f"label word {LABEL_WORDS[c]!r} must be a single token, got {ids}"
            self.label_word_ids.append(ids[0])

    def encode(self, sentence: str) -> Dict[str, object]:
        t = self.tok
        sent_ids = t.encode(sentence, add_special_tokens=False)
        if self.prompt:
            budget = self.max_len - (len(self.prefix_ids) + len(self.suffix_ids) + 3)  # <s>, <mask>, </s>
            sent_ids = sent_ids[:budget]  # truncate the sentence, never the template
            ids = [t.cls_token_id] + sent_ids + self.prefix_ids + [t.mask_token_id] + self.suffix_ids + [t.sep_token_id]
            mask_pos = 1 + len(sent_ids) + len(self.prefix_ids)
            assert ids[mask_pos] == t.mask_token_id
        else:
            sent_ids = sent_ids[: self.max_len - 2]
            ids = [t.cls_token_id] + sent_ids + [t.sep_token_id]
            mask_pos = 0  # unused; [CLS] is at position 0
        return {"input_ids": ids, "mask_pos": mask_pos}

    def encode_examples(self, examples: Sequence[Example]) -> List[Dict[str, object]]:
        out = []
        for ex in examples:
            d = self.encode(ex.sentence)
            d["label"] = ex.label
            d["idx"] = ex.idx
            out.append(d)
        return out


def collate(features: List[Dict[str, object]], pad_id: int):
    """Dynamic padding to the longest sequence in the batch (right padding).

    Returns torch tensors: input_ids [B,T], attention_mask [B,T], mask_pos [B], labels [B], idx [B]
    """
    import torch

    T = max(len(f["input_ids"]) for f in features)
    B = len(features)
    input_ids = torch.full((B, T), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((B, T), dtype=torch.long)
    for i, f in enumerate(features):
        n = len(f["input_ids"])
        input_ids[i, :n] = torch.tensor(f["input_ids"], dtype=torch.long)
        attention_mask[i, :n] = 1
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "mask_pos": torch.tensor([f["mask_pos"] for f in features], dtype=torch.long),
        "labels": torch.tensor([f["label"] for f in features], dtype=torch.long),
        "idx": torch.tensor([f["idx"] for f in features], dtype=torch.long),
    }
