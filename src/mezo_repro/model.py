"""Models.

PromptMLMClassifier  - the paper's model: RoBERTa-large *with its pre-trained masked-LM head*.
                       Classification = "which label word is most likely at the <mask>?"
                       No new parameters are introduced, so zero-shot prediction is possible.

CLSHeadClassifier    - ablation ("no prompt"): RoBERTa-large + a freshly initialised linear
                       head on the <s> token (standard fine-tuning set-up, Devlin et al. 2019).

Tensor shapes (B = batch, T = padded length, H = 1024 hidden size, V = 50,265 vocab, C = 2 classes)

  input_ids [B,T] --embeddings--> [B,T,H] --24 x (self-attention + FFN)--> hidden [B,T,H]
  hidden[b, mask_pos[b]]                    -> h_mask  [B,H]
  lm_head(h_mask) = W_dec . LN(GELU(W_d h_mask)) + b  -> vocab logits [B,V]
  vocab_logits[:, label_word_ids]           -> class logits [B,C]   (C = 2: ' terrible', ' great')
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


def hf_from_pretrained(cls, model_name: str, torch_dtype=torch.float32, **kw):
    """transformers v5 renamed the `torch_dtype` argument to `dtype`; support both versions."""
    import transformers

    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    key = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
    return cls.from_pretrained(model_name, **{key: torch_dtype}, **kw)


class PromptMLMClassifier(nn.Module):
    def __init__(self, model_name: str, label_word_ids: List[int], torch_dtype=torch.float32):
        super().__init__()
        from transformers import AutoModelForMaskedLM

        self.mlm = hf_from_pretrained(AutoModelForMaskedLM, model_name, torch_dtype)
        assert hasattr(self.mlm, "lm_head"), "this wrapper expects a RoBERTa-style model with .lm_head"
        self.register_buffer("label_word_ids", torch.tensor(label_word_ids, dtype=torch.long), persistent=False)

    def mask_hidden(self, input_ids, attention_mask, mask_pos):
        """Final-layer hidden state at the <mask> position: [B,H]. Also the linear-probing feature."""
        hidden = self.mlm.base_model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return hidden[torch.arange(hidden.size(0), device=hidden.device), mask_pos]

    def forward(self, input_ids, attention_mask, mask_pos):
        h_mask = self.mask_hidden(input_ids, attention_mask, mask_pos)    # [B,H]
        vocab_logits = self.mlm.lm_head(h_mask)                            # [B,V]
        return vocab_logits[:, self.label_word_ids]                         # [B,C]


class CLSHeadClassifier(nn.Module):
    def __init__(self, model_name: str, num_labels: int = 2, torch_dtype=torch.float32):
        super().__init__()
        from transformers import AutoModelForSequenceClassification

        self.clf = hf_from_pretrained(AutoModelForSequenceClassification, model_name, torch_dtype, num_labels=num_labels)

    def forward(self, input_ids, attention_mask, mask_pos=None):
        return self.clf(input_ids=input_ids, attention_mask=attention_mask).logits  # [B,C]


def build_model(model_name: str, prompt: bool, label_word_ids: List[int], torch_dtype=torch.float32):
    if prompt:
        return PromptMLMClassifier(model_name, label_word_ids, torch_dtype)
    return CLSHeadClassifier(model_name, len(label_word_ids), torch_dtype)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
