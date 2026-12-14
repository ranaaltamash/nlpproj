# Paper selection

## What I was looking for

The assignment sets five requirements. I added a sixth of my own:

| # | Requirement |
|---|-------------|
| R1 | Published at a top venue (ACL/EMNLP/NAACL/EACL/COLING/TACL/NeurIPS/ICLR/ICML), ideally 2023–2026 |
| R2 | Clearly an NLP paper |
| R3 | Official public code, or simple enough to implement from the paper; public HF models/datasets |
| R4 | Core claim checkable on **one 16 GB GPU** (≤ ~1.5B params or a data subset), within ~6 GPU-hours |
| R5 | Rich in NLP concepts to explain in a viva (tokenisation, embeddings, attention, objective, decoding, metrics …) |
| R6 | *(mine)* Not the "obvious" pick (LoRA, QLoRA, DPO and chain-of-thought get reproduced all the time). It should also leave room for an analysis the paper does not contain, and it should fit the course rubric's "training pipeline / loss / optimisation" section, not just inference. |

## The three candidates

### Candidate A: Contrastive Decoding (Li et al., ACL 2023)
*"Contrastive Decoding: Open-ended Text Generation as Optimization", arXiv:2210.15097.*

- **Idea:** generate text by maximising `log p_expert(x) − log p_amateur(x)` (e.g. GPT-2 XL against GPT-2 small) inside an "adaptive plausibility" constraint. This removes the generic, repetitive failure modes that large and small LMs share.
- **Pros:** the paper's exact model pair (GPT-2 XL 1.5B + GPT-2 small) fits on a T4. There are lots of decoding concepts to discuss (greedy, beam, nucleus, typical sampling).
- **Cons:** it only does inference, so it gives nothing for the rubric's *training pipeline / loss / optimiser* criteria (B4, B5). The headline metrics (MAUVE, and coherence measured with SimCSE) depend heavily on the reference corpus and sample size, so small-scale numbers are hard to compare with the paper. Its human evaluation cannot be reproduced at all.

### Candidate B: VeRA (Kopiczko et al., ICLR 2024)
*"VeRA: Vector-based Random Matrix Adaptation", arXiv:2310.11454.*

- **Idea:** like LoRA, but the low-rank matrices A and B are **frozen random** matrices shared across layers. Only two scaling vectors per layer are trained, which gives about 10× fewer trainable parameters than LoRA (RoBERTa-base: 0.043M against 0.3M) at similar GLUE scores.
- **Pros:** short to implement, and part of HF `peft`. RoBERTa-base on GLUE fits easily on a T4. It brings in the PEFT concepts.
- **Cons:** the paper's GLUE recipe trains for many epochs on the full SST-2/QNLI training sets (tens of thousands of examples, with a hyper-parameter grid per task). Cutting that to 1–2 runs would mostly measure under-training. It is also a close relative of LoRA, which classmates are likely to pick, so it would not stand out.

### Candidate C: MeZO (Malladi et al., NeurIPS 2023) ✅ chosen
*"Fine-Tuning Language Models with Just Forward Passes", arXiv:2305.17333.*
Official code: <https://github.com/princeton-nlp/MeZO>

- **Idea:** fine-tune a language model **without backpropagation**. Each step estimates the gradient by perturbing all weights with random noise `z` in two directions (`θ+εz`, `θ−εz`) and taking the difference of the two losses (SPSA, a *zeroth-order* method). MeZO's trick is to regenerate `z` from a saved random seed instead of storing it, so training needs **the same memory as inference**: up to 12× less than Adam fine-tuning.
- **Core claim, at a scale I can test:** on RoBERTa-large (355M) with only 16 examples per class and a prompt, MeZO comes close to full fine-tuning (SST-2 k=16: **MeZO 90.5 against FT 91.9**, zero-shot 79.0; paper Table 18). It also needs about the memory of inference (Fig. 3 / Table 22).
- **Pros:**
  - The model is 355M parameters and the data is 32 training examples, so it runs on one T4. The paper gives every hyper-parameter (Table 15) and the prompt (Table 13).
  - It covers **two** families of NLP concepts. On the NLP side: masked-LM prompting with a verbaliser ("It was [MASK]." → great/terrible), tokenisation, the [MASK] embedding, the Transformer encoder, and cross-entropy over label words. On the optimisation side: backprop against finite differences, the memory cost of Adam, learning rate, ε, and the effective-rank argument for why ZO works at all.
  - It fits **every** rubric row: preprocessing, a model forward pass with tensor shapes, the training loop, loss and metrics, and a live demo that classifies new sentences.
  - It is not a common choice. It also leaves room for analyses of my own: (i) measuring **how noisy** the zeroth-order gradient actually is against the true backprop gradient, and how fp16 changes that; (ii) the fact that a MeZO "checkpoint" can be stored as **a list of (seed, scalar) pairs** (a few hundred KB) and replayed to rebuild the model exactly.
- **Cons / risks:** the paper runs MeZO for 100k steps and averages over 5 data seeds. I have to cut steps and seeds (see the reproduction plan) and say so clearly.

## Comparison summary

| | R1 venue | R2 NLP | R3 code/data | R4 fits 1×T4 | R5 concepts | R6 distinctive + training |
|---|---|---|---|---|---|---|
| A. Contrastive Decoding | ACL'23 ✅ | ✅ | ✅ | ✅ | ✅ decoding | ❌ inference only, metric hard to compare |
| B. VeRA | ICLR'24 ✅ | ✅ | ✅ (peft) | ⚠️ needs many epochs on full GLUE | ✅ PEFT | ⚠️ too close to LoRA |
| **C. MeZO** | **NeurIPS'23 ✅** | **✅** | **✅ official repo, HF models/data** | **✅ 355M model, k=16** | **✅✅ prompting + optimisation** | **✅ training-centric, room for own analysis** |

**Decision: MeZO.** It is the only candidate where (a) the paper's own model and data setting fits on a Kaggle T4, (b) the central claim (forward-only training ≈ backprop training, at inference-level memory) can be tested directly and cheaply, and (c) every row of the course rubric has a concrete artefact behind it.

## What I will reproduce

| Paper artefact | My reduced-scale version |
|---|---|
| **Table 18, SST-2, k=16** (main target): zero-shot 79.0 · LP 76.0 · MeZO 90.5 · FT 91.9 | Same model (RoBERTa-large), prompt, k, and MeZO/FT hyper-parameters. Fewer MeZO steps than 100k and fewer data seeds (details in `docs/progress_log.md` and the report). |
| **Appendix A.1, Table 5**: MeZO with vs without prompt (SST-2 89.6 vs 51.9 at a 10k-forward-pass budget) | Same budget: 5k MeZO steps = 10k forward passes |
| **Figure 3 / Table 22**: peak memory, MeZO ≈ inference ≪ FT | Same measurement for OPT-125M/350M/1.3B and RoBERTa-large on a 16 GB T4 |
| *(own extension)* | Quality of the SPSA gradient estimate against the true gradient; fp32 against fp16; trajectory replay |
