# Fine-tuning with forward passes only: a small-scale reproduction of MeZO on RoBERTa-large and SST-2

**NLP semester lab project · reproduction of Malladi et al., *Fine-Tuning Language Models with Just Forward Passes*, NeurIPS 2023**
Code, raw results and the executed notebook: this repository (`notebooks/reproduction.ipynb`, `src/mezo_repro/`, `results/`).

<div class="abstract">

**Abstract.** Fine-tuning a language model with backpropagation needs several times the GPU memory of
running it. MeZO (Malladi et al., 2023) replaces the gradient with a two-forward-pass estimate along a random
direction (SPSA). It regenerates the direction from a seed instead of storing it, so training needs only the
memory of inference. We re-implement MeZO and three baselines from scratch and reproduce the paper's
RoBERTa-large result on SST-2 with 16 examples per class, using the paper's prompt and hyper-parameters on two
free 16 GB T4 GPUs. We scaled the budget down to 20k MeZO steps and 2 data seeds. MeZO reaches **91.1 %**
test accuracy (paper: 90.5 ± 1.2), against 91.6 % for Adam fine-tuning (paper: 91.9). The difference is not
statistically significant (exact McNemar, p = 0.16 and 0.10 per seed), and MeZO is far above zero-shot
prompting (83.6 %) and linear probing (84.1 %). Without the prompt, MeZO stays at the majority class (50.0 %;
paper 51.9 %). MeZO's peak memory equals inference for four models up to 1.3B parameters, while Adam
fine-tuning of OPT-1.3B does not fit on the GPU at all. Beyond the paper, we measure that one SPSA estimate has
cosine 4.7 × 10⁻⁵ with the true gradient, as theory predicts, and that ε = 10⁻³ keeps the estimate accurate in
fp16. We also find that MeZO's predictions are better calibrated than fine-tuning's, and that a complete MeZO
fine-tune can be stored as 195 KB of seeds and replayed bit-exactly. We document two discrepancies in the paper's
baselines: our zero-shot accuracy equals an independently published value, and the paper's linear-probing number
could not be reproduced with either of the official code's design choices.

</div>


## 1. Introduction and motivation

Fine-tuning a pre-trained language model is the default way to adapt it to a
new task, but it needs several times the memory of running the model. Backpropagation
has to keep every intermediate activation for the backward pass; it then stores a
gradient for every parameter, and Adam keeps two more running averages per
parameter. For a model with *d* parameters the training state is roughly 4*d*
numbers plus activations, against *d* for inference. Malladi et al. (2023) report
that fine-tuning with Adam needs up to 12× the GPU memory of inference (OPT-13B).
Memory, not arithmetic, is what stops a student with one 16 GB GPU from
fine-tuning anything beyond ~1B parameters.

**MeZO** (Memory-efficient Zeroth-Order optimiser; Malladi et al., NeurIPS 2023)
attacks this directly: it estimates the gradient from *two forward passes* along
a random direction (classical SPSA, Spall 1992), updates the weights in place,
and regenerates the random direction from a stored seed instead of storing it.
Its memory footprint is the inference footprint. The paper's surprising claim is
not that this is *possible* — zeroth-order optimisation is decades old and was
believed hopeless in hundreds of millions of dimensions — but that, combined
with a **prompt**, it fine-tunes billion-parameter models nearly as well as Adam.

This project asks a concrete, checkable question:

> On a single 16 GB GPU, with the paper's own model (RoBERTa-large, 355M),
> task (SST-2, 16 examples per class), prompt and hyper-parameters, does MeZO
> (i) beat zero-shot prompting and linear probing, (ii) come close to full
> fine-tuning with backprop, (iii) collapse without the prompt, and (iv) use
> about as little memory as inference?

Beyond reproducing the numbers we add three analyses that are not in the paper:
a measurement of how accurate one SPSA estimate actually is (relative error vs
ε in fp32 and fp16; cosine to the true gradient vs number of directions), an
error analysis of what MeZO gets wrong on SST-2 (negation, contrast, length),
and a demonstration that a whole MeZO fine-tuning run can be stored as a few
hundred kilobytes of (seed, scalar) pairs and replayed bit-exactly.

**Report structure.** §2 explains the NLP concepts the method depends on, §3
summarises the paper, §4 describes our set-up and what we scaled down, §5 gives
the results next to the paper's, §6 analyses them (including errors on real
test sentences), §7 lists limitations and §8 concludes.


## 2. Background: the NLP concepts this project rests on

This section explains every idea needed to follow the paper and the code, and ties each to where it appears
in the implementation.

### 2.1 Text classification and the SST-2 task
Sentiment classification maps a piece of text *x* to a label *y* ∈ {negative, positive}. **SST-2** (Stanford
Sentiment Treebank, binary version; Socher et al., 2013) contains single sentences from movie reviews
(e.g. *"it 's a charming and often affecting journey ."*). It is part of the GLUE benchmark (Wang et al.,
2019): 67,349 training sentences and an 872-sentence validation set, which, as in the paper, serves as our
test set because GLUE's test labels are hidden. The text is already lower-cased and split on spaces (`it 's`).
We only strip trailing spaces (`data.py: clean_sentence`).

**Few-shot learning (k-shot).** Instead of all 67k examples, the model sees only *k* = 16 labelled examples
per class: 32 training sentences in total. A further 16 per class form a *development* (dev) set, which is
used only to pick the best checkpoint. This protocol comes from LM-BFF (Gao et al., 2021).
Results vary a lot with which 32 examples are drawn, so the paper averages over 5 *data seeds*.

### 2.2 Tokenisation: byte-level BPE
Neural networks work on integer ids, not strings. RoBERTa uses **byte-level Byte-Pair Encoding** (BPE;
Sennrich et al., 2016; Radford et al., 2019). The vocabulary starts as the 256 possible bytes, and the most
frequent adjacent pair is merged repeatedly until there are 50,265 symbols. Frequent words become a single token, and
rare words split into sub-words, so there is never an "unknown word". A space is attached to the *following*
word and printed as `Ġ`. So `" great"` → `Ġgreat` (id 372) and `"great"` at the start of a text → a different
id. This is why our label words are written with a leading space (`data.py: LABEL_WORDS`) and why the code
asserts that each label word is exactly one token.

Special tokens: `<s>` (id 0, the "[CLS]" position), `</s>` (2, end/separator), `<pad>` (1) and `<mask>` (50264).

### 2.3 Embeddings
Each token id indexes a row of the **embedding matrix** *E* ∈ ℝ^{50265×1024}, which gives a dense
1024-dimensional vector. A learned **position embedding** (RoBERTa: up to 512 positions) is added, because
self-attention by itself ignores word order. The result is LayerNorm-ed and becomes the input to layer 1.
Interesting detail: RoBERTa's MLM output layer reuses (*ties*) the same matrix *E* to score words, so
"which word fits here?" is literally a dot product with the word's input embedding.

### 2.4 The Transformer encoder and self-attention
RoBERTa-large has 24 identical layers. Each layer has two sub-layers, each wrapped in a residual connection and
LayerNorm:

1. **Multi-head self-attention.** For token vectors *H* ∈ ℝ^{T×1024}, each of 16 heads computes
   *Q = HW_Q, K = HW_K, V = HW_V* (64 dimensions per head) and
   **Attention(Q,K,V) = softmax(QKᵀ/√64 + M) V**.
   Each token's new vector is a weighted average of all tokens' values, and the weights measure query–key
   similarity. *M* is −∞ at padding positions. This is how the `attention_mask` from our collate function stops
   the model from attending to `<pad>`. The 16 heads are concatenated and projected back to 1024 dimensions.
   Because it is bidirectional, the `<mask>` token can attend to every word of the review.
2. **Position-wise feed-forward network**: 1024 → 4096 (GELU) → 1024, applied to each token separately.

Output: one contextual vector per token, `last_hidden_state` ∈ ℝ^{B×T×1024}.

### 2.5 Pre-training: masked language modelling (MLM)
RoBERTa (Liu et al., 2019) was pre-trained on about 160 GB of text by hiding 15 % of tokens and predicting them.
The **MLM head** maps the final hidden vector *h* to a distribution over the whole vocabulary:
*p(w | context) = softmax(E · LN(GELU(W h)) + b)*. Predicting "great" vs "terrible" after "It was" is *exactly*
the kind of thing it learned to do.

### 2.6 Prompt-based fine-tuning: template + verbaliser
Standard fine-tuning (Devlin et al., 2019) puts a **new, randomly initialised** linear layer on the `<s>`
vector and trains it with the rest of the network. With 32 examples that new layer starts from nothing.
**Prompt-based fine-tuning** (Schick & Schütze, 2021; Gao et al., 2021) instead rewrites the input with a
*template* and maps each class to a *label word* (the **verbaliser**):

```
<s> it 's a charming and often affecting journey . It was <mask> . </s>
             negative ↔ " terrible"       positive ↔ " great"
```

The class score is the MLM logit of the label word at `<mask>`, and the softmax is taken over the two label words only
(`model.py: PromptMLMClassifier.forward`). Benefits: (i) **zero new parameters**, so the model works
*zero-shot*; (ii) the fine-tuning task looks like the pre-training task, so the starting point is already
good and the loss landscape near it is well behaved. Point (ii) is exactly the assumption MeZO's theory
relies on (Section 3.4).

### 2.7 Objective, loss and metrics
**Cross-entropy loss** over the *C* = 2 classes for a batch of *B* examples:

  𝓛(θ) = −(1/B) Σᵢ log softmax(sᵢ)_{yᵢ},  where sᵢ = (logit of "terrible", logit of "great") for example *i*.

It is the negative log-likelihood of the correct label. It is differentiable (needed by backprop), and it is the
loss MeZO evaluates twice per step.
**Accuracy** = fraction of test sentences where argmax_c p(c|x) equals the gold label. This is the paper's metric,
and it is appropriate because SST-2's test split is nearly balanced (428 negative / 444 positive). We also
report **precision, recall and F1** per class (F1 = 2PR/(P+R)) and **macro-F1** (the mean of the two class
F1s), which would reveal a model biased towards one class even when accuracy looks fine.

### 2.8 Training by backpropagation: what it costs
Fine-tuning (FT) minimises 𝓛 with gradient-based updates. **Backpropagation** applies the chain rule
backwards through the 24 layers to obtain ∇𝓛(θ) for all 355M parameters. To do so it must **store every
intermediate activation** from the forward pass. **Adam** (Kingma & Ba, 2015) then keeps two extra tensors per
parameter: the running means of the gradient and of the squared gradient. It updates
θ ← θ − η · m̂/(√v̂ + ε_A). Memory for FT ≈ weights + gradients + 2 Adam states + activations. That is about 4×
the weights before activations, and the activations grow with batch size × sequence length × layers. Inference
needs only the weights plus one layer's activations at a time. This gap (up to 12× in the paper) is the problem MeZO
attacks.

FT also uses a linearly decaying learning rate, gradient clipping (norm ≤ 1) and dropout (p = 0.1).

### 2.9 Zeroth-order optimisation and SPSA
A *zeroth-order* (ZO) method uses only **function values**, never derivatives. The simplest
idea is a finite difference: the slope of 𝓛 in direction *z* is
  (𝓛(θ + εz) − 𝓛(θ − εz)) / 2ε ≈ zᵀ∇𝓛(θ)  (central difference; error O(ε²)).
**SPSA** (Simultaneous Perturbation Stochastic Approximation; Spall, 1992) picks *z* ~ N(0, I_d) at random
and uses ĝ = [that scalar] · z as a gradient estimate. Because E[zzᵀ] = I, E[ĝ] ≈ ∇𝓛, so the estimate is unbiased.
But its variance is huge: E‖ĝ‖² = (d + n − 1)/n · E‖∇𝓛‖² (paper Lemma 2), and *d* = 355 million here.
Classical theory therefore predicts that ZO is about *d* times slower than SGD. The surprise of the paper is
that for fine-tuning a pre-trained, prompted LM it is not (Section 3.4).


## 3. The original paper

**Malladi, S., Gao, T., Nichani, E., Damian, A., Lee, J. D., Chen, D., & Arora, S. (2023). *Fine-Tuning
Language Models with Just Forward Passes*. NeurIPS 2023.** Princeton University.

### 3.1 Problem and motivation
LLMs keep growing, and fine-tuning them by backpropagation needs far more GPU memory than running them. The
authors measure up to **12× the memory of inference** for OPT-13B with Adam. In their words, a single A100-80GB
can run inference on a 30B model, but Adam fine-tuning on it is feasible only up to about 2.7B. Parameter-efficient methods
(LoRA, prefix-tuning) help but still store activations for backprop: about 6× inference in their profiling.
Earlier ZO methods avoided backprop but (a) were believed far too slow for millions of parameters, and
(b) a naive implementation stores *z*, which **doubles** memory. **Target users:** practitioners and
researchers with limited GPUs who want to adapt a large pre-trained model, and anyone who needs to optimise
a **non-differentiable** objective such as accuracy or F1 directly.

### 3.2 Method (Algorithm 1)
```
for t = 1..T:
    sample minibatch B, sample integer seed s
    θ ← θ + ε z(s)        ;  ℓ+ = L(θ; B)        # z regenerated from s, in place
    θ ← θ − 2ε z(s)       ;  ℓ− = L(θ; B)
    θ ← θ + ε z(s)                               # back to θ
    g  = (ℓ+ − ℓ−) / 2ε                           # "projected_grad", one scalar
    θ ← θ − η g z(s)                              # regenerate z(s) once more
```
The **contributions** beyond classical ZO-SGD are:
1. **In-place, seed-based implementation.** *z* is never materialised for the whole model. Resetting the
   RNG to *s* reproduces it tensor by tensor, so memory = inference + the largest single weight matrix.
2. **Compatibility.** MeZO plugs into full-parameter tuning, LoRA and prefix-tuning, works with momentum and
   Adam variants, and can optimise non-differentiable objectives (Table 3: accuracy, F1).
3. **Large-scale evidence.** RoBERTa-large on 6 tasks (Table 18), OPT-13B/30B/66B on SuperGLUE and QA
   (Tables 1–2): MeZO beats zero-shot, in-context learning and linear probing, and comes within about 1 % of FT on
   7 of 11 tasks with OPT-13B.
4. **Theory explaining why it is not d-times slower.** Under a *local effective-rank* assumption on the
   Hessian (tr(H)/‖H‖_op ≤ r), the per-step loss decrease depends on *r*, not on *d* (Theorem 1). Pre-trained
   LMs fine-tuned with a prompt plausibly have small *r*.

### 3.3 Claims we test
| ID | Claim | Paper evidence | Our test |
|---|---|---|---|
| C1 | MeZO is far better than zero-shot and LP, and approaches FT | Table 18: SST-2 k=16: 79.0 / 76.0 / **90.5** / 91.9 | Same table row, 2 seeds, 20k instead of 100k steps |
| C2 | The prompt is crucial for MeZO | Table 5: 89.6 (prompt) vs 51.9 (no prompt) at 10k forward passes | Same budget (5k steps), 2 seeds |
| C3 | MeZO needs about the memory of inference; FT needs much more | Fig. 3 / Table 22 (OPT, A100) | Same measurement on a T4 for OPT-125M/350M/1.3B and RoBERTa-large |
| C4 *(own)* | Each SPSA step is an extremely noisy gradient estimate, yet training works | Lemma 2 / Sec. 4 (theory only) | Measured cosine and finite-difference error against the true gradient |

### 3.4 Assumptions and where the method should fail
* The fine-tuning loss must have a **low effective rank** near the starting point. That holds when the task
  is close to pre-training: hence the prompt. Without a prompt, a random classifier head must be learned
  from scratch and MeZO should barely move (claim C2).
* It needs **many more steps** than FT (100k vs 1k here). One MeZO step is cheaper than one FT step,
  but the total compute is often similar or higher for small models.
* **Low numerical precision.** The loss difference ℓ+ − ℓ− is tiny (about ε·zᵀ∇𝓛). In fp16 it can be swamped by
  rounding (we measure this in §6.4).
* For tasks far from pre-training (new output spaces, long generation), the low-rank assumption is less
  plausible. The paper's own gap to FT is largest on SNLI/MNLI (about 9–11 points at k=16).


## 4. Reproduction set-up

### 4.1 What we kept identical to the paper
| Item | Paper (App. E) | Ours |
|---|---|---|
| Model | RoBERTa-large (355M), HF `roberta-large` | same (355,412,057 trainable parameters incl. MLM head) |
| Task / data | SST-2 from GLUE; k = 16 per class for train and dev; test = GLUE validation (872) | same; k-shot sampler re-implemented index-for-index from LM-BFF's `generate_k_shot_data.py` |
| Prompt | `<S1> It was [MASK] .`, label words {terrible, great} | same (`Ġterrible` = 6587, `Ġgreat` = 372) |
| Max length | 128 (LM-BFF default) | 128 (no test sentence exceeds 66 tokens) |
| MeZO | batch 64 (→ full batch of 32), lr 1e-6 constant, ε = 1e-3, wd 0, dropout off, `n` = 1 direction | same |
| FT | Adam, batch 8, lr 1e-5, linear decay, 1,000 steps, eval every 100 | AdamW (wd = 0, i.e. Adam), same values; grad-clip 1.0 (HF Trainer default) |
| LP | logistic regression on frozen features | logistic regression (scikit-learn, L2, C = 1) on the `<mask>` hidden state |
| Model selection | best k-shot-dev accuracy, evaluated every 1/10 of training | FT every 100 steps; MeZO every 1,000 steps (= 1/20; finer than the paper) |
| Metric | accuracy | accuracy (+ macro-F1, per-class P/R/F1, confusion matrix) |

### 4.2 What we scaled down, and why
| Item | Paper | Ours | Reason / expected effect |
|---|---|---|---|
| MeZO steps | 100,000 | **20,000** | 100k steps would take ≈ 7.4 T4-hours *per seed*, above the 6 GPU-hour budget. Accuracy rises with steps, so ours is expected to be a **lower bound**. |
| Data seeds | 5 (13, 21, 42, 87, 100) | **2 for MeZO** (13, 42); 5 for FT and LP | MeZO dominates the cost; 2-seed means are noisier. |
| Hyper-parameter grid | best of lr ∈ {1e-7, 1e-6, 1e-5} (MeZO), {1e-5, 3e-5, 5e-5} × bs {2, 4, 8} (FT) | **one** setting each: the official scripts' defaults (MeZO lr 1e-6; FT lr 1e-5, bs 8) | A grid costs 3–9×; one setting can only make us ≤ the paper's best-of-grid. |
| Precision | fp32 (RoBERTa experiments) | **MeZO forward passes in fp16 autocast** (weights, perturbations and updates stay fp32); FT and all evaluation in fp32 | 2× faster per step on a T4 (0.27 vs 0.6 s); justified in §6.4 (same SPSA error at ε = 1e-3). |
| Memory profiling | OPT-1.3B…66B on A100-80GB, `nvidia-smi` | OPT-125M/350M/1.3B + RoBERTa-large on T4-16GB, `torch.cuda.max_memory_allocated` | Smaller GPU; the allocator excludes the CUDA context (~0.3–0.5 GB). |
| Prompt ablation | best of the Table-4 grid at 10k forward passes | one setting (lr 1e-6, ε 1e-3), 5k steps = 10k forward passes | Budget. "With prompt" is read from the first 5k steps of the main run (identical to a 5k run: MeZO is deterministic). |

### 4.3 Hardware and software
Kaggle notebook, **2 × NVIDIA Tesla T4 (16 GB, Turing, no bf16)**, Python 3.13, PyTorch 2.x (CUDA), transformers 5.x, datasets 4.x, scikit-learn. Exact versions are written into every `metrics.json → env`. The two GPUs run two independent job queues in parallel (one MeZO seed each); every experiment is a separate process, so GPU memory measurements and random-number streams are not shared.

### 4.4 Reproducibility controls
* `set_seed(seed)` seeds Python, NumPy and PyTorch (CPU + CUDA) at the start of every run; the data seed is also the training seed.
* MeZO's perturbation seeds come from `numpy.RandomState(seed)`; every step's `(seed, projected_grad)` is saved (`trajectory.npz`) and **replaying it reproduces the trained weights bit-for-bit** (verified by a float64 checksum, notebook §7).
* All raw outputs are kept: per-step loss (`history.csv`), every evaluation (`curve.csv`), all 872 test predictions with probabilities (`test_predictions.csv`), full logs.
* Leakage check: exact-string overlap between train/dev/test is computed and stored in every `metrics.json` (all zero).


## 5. Results

All numbers below are test accuracy (%) on the 872 sentences of the GLUE SST-2 validation set, read from
`results/summary_table.csv` and `results/runs/*/metrics.json`. Checkpoints are selected on the 32-sentence
k-shot dev set, never on test.

### 5.1 Main comparison (claim C1)

**Table 1.** RoBERTa-large, SST-2, k = 16. Ours: mean ± sample std over data seeds (per-seed values in
brackets). Paper: Table 18, mean (std) over 5 seeds.

| Method | Ours | Seeds | Paper | Δ (ours − paper) |
|---|---|---|---|---|
| Zero-shot (prompt, no training) | **83.6** | 13, 42 (identical) | 79.0 | +4.6 |
| Linear probing (LP) | **84.1 ± 2.9** [83.4, 86.7, 79.7, 86.7, 84.1] | 5 | 76.0 (2.8) | +8.1 |
| FT, backprop + Adam, 1k steps | **91.6 ± 1.7** [92.4, 91.1, 92.5, 88.8, 93.1] | 5 | 91.9 (1.8) | −0.3 |
| **MeZO, forward passes only, 20k steps** | **91.1 ± 0.2** [91.3, 90.9] | 13, 42 | 90.5 (1.2) | +0.6 |
| FT on MeZO's seeds only | 92.5 ± 0.1 [92.4, 92.5] | 13, 42 | – | – |
| *MeZO, last checkpoint (not a protocol number)* | *92.1 ± 0.3* [92.3, 91.9] | 13, 42 | – | – |

![Figure 1. Paper (grey, error bar = paper std) vs ours (colour, dots = individual data seeds). Dotted line: chance.](../figures/fig1_main_comparison.png)

**Reading.** The paper's central result reproduces. MeZO, which never computes a gradient, reaches
91.1%. That is within the paper's error bar (90.5 ± 1.2), 7.5 points above zero-shot and 7 above linear
probing, and 1.4 points below backprop fine-tuning on the same two seeds. FT reproduces almost exactly
(91.6 vs 91.9). Two baselines come out *higher* than in the paper; §5.5 investigates why.

### 5.2 Is the MeZO–FT gap real? (paired tests)

Both methods label the **same** 872 sentences, so we use the exact McNemar test. It looks only at
sentences where exactly one method is right (`results/significance_tests.csv`).

**Table 2.** Paired comparison per data seed. CI = 95 % bootstrap interval over test sentences.

| Seed | MeZO (CI) | FT (CI) | only MeZO right | only FT right | McNemar p |
|---|---|---|---|---|---|
| 13 | 91.3 [89.4, 93.1] | 92.4 [90.6, 94.2] | 16 | 26 | 0.16 |
| 42 | 90.9 [89.0, 92.8] | 92.5 [90.7, 94.3] | 24 | 38 | 0.10 |

| Seed | MeZO vs zero-shot: only MeZO / only ZS right, p | MeZO vs LP: only MeZO / only LP right, p |
|---|---|---|
| 13 | 78 / 11, p ≈ 1 × 10⁻¹³ | 93 / 24, p ≈ 9 × 10⁻¹¹ |
| 42 | 83 / 19, p ≈ 1 × 10⁻¹⁰ | 131 / 33, p ≈ 5 × 10⁻¹⁵ |

On each seed FT is ahead by 1.1–1.6 points, but neither difference is significant at the 5 % level.
The paper reports the same direction (FT − MeZO = 1.4 over 5 seeds). The gains of MeZO over zero-shot
and LP are overwhelming. **The 95 % intervals are about ±1.9 points wide**, so a difference of 0.6
between our MeZO and the paper's is far inside measurement noise.

### 5.3 Learning dynamics

![Figure 2. Accuracy during training. Solid: test (872); dashed: dev (32); dotted verticals: selected checkpoint. MeZO's x-axis is 20× longer than FT's.](../figures/fig2_learning_curves.png)

* **MeZO** starts exactly at zero-shot (83.6 at step 0), passes 89% after 1,000 steps and then rises slowly to
  91.9–92.3 at 20k. Seed 42 is *still rising* (91.4 → 91.9 over the last 10k steps), consistent with the
  paper's 100k steps.
* **The dev set saturates.** One of 32 dev sentences is worth 3.1 points. Both MeZO seeds reach 30/32 by step 2k
  (seed 13) or 5k (seed 42) and never improve, so the first best-dev checkpoint is an early one. That is why the
  "5k steps" number equals the main one, and the last checkpoint is 1 point better. The paper evaluates every 10k
  steps, so its earliest possible checkpoint is at 10k.
* **FT** peaks on dev after 100–200 steps. Its weak seed 87 (88.8%) is the same effect: dev hits 30/32 at step 200,
  and later checkpoints with the same dev score reach 91.5 on test.

**Training loss** (Fig. 3 in `figures/`). MeZO drives the loss on the 32 training sentences from 0.53 to 0.002,
while the **test loss rises from 0.25 (step 2k) to 0.33–0.37 (step 20k)** and test accuracy still edges up. The model
grows over-confident on sentences it already gets right. The SPSA scalar |g| shrinks about 60× (≈ 15–20 → 0.25–0.3)
as the loss flattens. Because the step is η·g·z, **MeZO takes smaller steps near a minimum** even at a constant
learning rate.

### 5.4 Prompt ablation (claim C2) and memory (claim C3)

**Table 3.** MeZO at a budget of 10k forward passes (5k steps), seeds 13 and 42; paper Table 5.

| | Ours | Paper |
|---|---|---|
| MeZO with prompt (`It was [MASK] .`, MLM head) | 91.1 ± 0.2 | 89.6 (1.2) |
| MeZO without prompt (new `[CLS]` head) | **50.0 ± 1.3** [50.9, 49.1] | 51.9 (2.9) |

Without the prompt MeZO learns nothing (Fig. 5 in `figures/`). Both runs predict **one class for all 872
sentences**: all positive for seed 13 (50.9% = 444/872) and all negative for seed 42 (49.1%). P(positive) varies by
less than 0.09 across the test set, and the training loss only drifts from 0.71 to 0.695, close to ln 2 = 0.693
(uniform guessing). This is claim C2 exactly; §6.2 explains why.

**Table 4.** Peak GPU memory (GB, `torch.cuda.max_memory_allocated`), batch 1, 400 tokens
(`results/memory/memory_profile.csv`, paper Fig. 3 protocol).

| Model | Params | Inference | MeZO | FT (Adam, fp16 mixed precision) | FT / MeZO |
|---|---|---|---|---|---|
| OPT-125M | 125M | 0.45 | 0.45 | 2.36 | 5.2× |
| OPT-350M | 331M | 0.85 | 0.85 | 6.19 | 7.3× |
| RoBERTa-large | 355M | 0.75 | 0.77 | 3.88 | 5.1× |
| OPT-1.3B | 1.3B | 2.74 | 2.74 | **out of memory (> 15 GB)** | > 5.5× |

![Figure 6. Peak memory per method; hatched bar = out of memory on the 16 GB T4.](../figures/fig6_memory.png)

MeZO's peak memory equals inference to within 0.02 GB for every model (claim C3). OPT-1.3B **cannot be
fine-tuned with Adam on our GPU at all**, while MeZO needs 2.7 GB. Its fp32 weights, gradients and two
Adam moments alone take 4 × 5.3 = 21 GB. The paper reports 27 GB for 1.3B FT and 4 GB for MeZO on an A100,
consistent with this. In the actual training runs (different batch sizes) MeZO peaked at 2.0 GB with a batch
of 32 sentences, and FT at 6.7 GB with a batch of 8.

**The price is compute.** A MeZO step took 0.27–0.28 s against about 0.4 s for an FT step, but 20k MeZO steps took
83–94 min per seed (over the two runs) against 7 min for a full FT run: about 12× more GPU time for a slightly lower accuracy.

### 5.5 Discrepancies with the paper, and what we did about them

**Zero-shot: 83.6 vs 79.0.** Zero-shot involves no randomness and no training. Our 83.6 is *identical to
the number LM-BFF reports* (Gao et al., 2021, Table 3, "prompt-based zero-shot", SST-2 = 83.6) for the
same template, label words and test set. MeZO's prompts are taken from LM-BFF, so our implementation of the
prompt, the tokenisation and the label-word scoring is confirmed by an independent published number. The
paper's 79.0 must come from a different zero-shot evaluation (for example a different code path or
template variant). We cannot tell which from the paper alone. Since zero-shot is also MeZO's step 0, a higher
starting point could make our MeZO look slightly better, but the dynamics in Fig. 2 show MeZO adding +7.5
points on top of it.

**Linear probing: 84.1 vs 76.0.** This is the largest gap, so we treated it as a bug hunt (rubric B6).
Reading the official code (`medium_models/src/linearhead_trainer.py`) showed two differences: it uses as
feature the input of `lm_head.decoder` (the `<mask>` state *after* the LM head's dense → GELU → LayerNorm),
and it fits `LogisticRegressionCV` (cross-validated regularisation) rather than a fixed C = 1. We wrote
`lp_variants.py` to cross the two choices on all 5 seeds (GPU, final run: `results/lp_variants/`; a CPU re-run is in `results/run1_kaggle_v1/lp_variants_local_cpu/`):

**Table 5.** LP test accuracy, mean ± std over 5 seeds.

| Feature \ classifier | LogReg C = 1 (ours) | LogRegCV (official) |
|---|---|---|
| raw `<mask>` hidden state (ours) | 84.1 ± 2.9 | 83.9 ± 3.1 |
| `lm_head.decoder` input (official) | 83.7 ± 2.9 | 82.4 ± 5.4 |

![Figure 8. LP variants vs the paper's LP.](../figures/fig8_lp_variants.png)

None of the four variants comes near 76.0, so **the gap is not explained by either implementation
difference**. The official recipe is the *least stable*. On seed 13, cross-validation on 32 sentences chose
C ≈ 8 × 10⁻⁴ (almost no fit) and scored 74.0 (74.1 on CPU), which shows how a few unlucky seeds could pull a 5-seed mean
down. We report the paper's LP number as *not reproduced* and note that it is the paper's weakest baseline.
As a side result, our LP setting computed on a **CPU in fp32** gives exactly the same five numbers as on
the T4 GPUs. The feature pipeline is deterministic across hardware.

### 5.6 Run-to-run reproducibility

The whole notebook was run twice on Kaggle, from a fresh session each time (run 1 = kernel v1,
kept in `results/run1_kaggle_v1/`; the final run = kernel v2, in `results/`). Each took about 2.3 h on 2 × T4.
Before any conclusion we compared the two runs file by file:

**Table 6.** What changed between two full runs with the same seeds.

| Output | Run 1 vs final run |
|---|---|
| Test predictions (all 16 runs, 872 sentences each) | byte-identical |
| Dev curves and train-loss histories (FT, MeZO) | identical; only the wall-clock column differs |
| MeZO trajectories (20,000 seeds + projected gradients) | identical (`np.array_equal`) |
| Summary table, significance tests | identical to every digit |
| LP variants with `LogisticRegressionCV`, final GPU run vs local CPU run | within 0.2 points |

So every number in this report is **exactly reproducible** with the seeds given, not just "close". That is
less obvious than it sounds for MeZO: its noise *z* is re-generated from a seed at every step, and any change
in random-number consumption (e.g. a dropout layer left on) would change the whole trajectory. The identity
of the stored projected gradients confirms that the seed-replay design works as the paper claims. Note what
this does *not* show: the variation that matters scientifically is **across seeds** (k-shot samples), and
that spread (±1.7 for FT) is much larger than any run-to-run noise (zero). The only hardware-dependent part was
the cross-validated LP study: features computed on CPU and on GPU differ in the last bits, which is enough
for `LogisticRegressionCV` to pick a different C on one seed (seed 21) and to move four other cells by
≤ 0.2 points. Accuracies with a fixed C = 1 are identical on both.


## 6. Analysis and discussion

### 6.1 Error analysis on real test sentences

We analyse data seed 42, where every method was run (`results/error_analysis_predictions_seed42.csv` has one
row per test sentence with every method's prediction and probability). MeZO makes 79 errors out of 872 and FT 65.
41 sentences are wrong for both, and 15 are wrong for all four methods.

**Table 7.** Accuracy (%) on linguistically motivated slices of the test set (seed 42).

| Slice | n | Zero-shot | LP | FT | MeZO |
|---|---|---|---|---|---|
| all | 872 | 83.6 | 79.7 | 92.5 | 90.9 |
| contains negation (*not, n't, no, never…*) | 200 | 79.5 | 79.0 | 91.0 | **91.5** |
| contains contrast (*but, although, yet…*) | 161 | 85.1 | 78.3 | 91.3 | 88.8 |
| long (> 25 words) | 225 | 81.3 | 76.9 | 90.2 | 90.7 |
| true label negative | 428 | **72.4** | 86.9 | 91.6 | 89.0 |
| true label positive | 444 | 94.4 | 72.7 | 93.5 | 92.8 |

![Figure 4. Confusion matrices, seed 42 (rows = true, columns = predicted).](../figures/fig4_confusion_matrices.png)

**What training fixed.** The zero-shot prompt is **biased towards "great"**. It labels 118 of 428 negative reviews
positive but only 25 of 444 positive ones negative. MeZO cuts the first number to 47. Against zero-shot it fixes
83 sentences and breaks 19, for example *"a sometimes tedious film ."* (P(pos) 0.68 → 0.30) and *"manages to be
both repulsively sadistic and mundane ."* (0.73 → 0.04).

**Negation is not MeZO's weakness.** One might expect a random-direction optimiser to learn only surface word
polarity. Yet MeZO is as accurate on the 200 sentences with negation (91.5%) as overall, 12 points above zero-shot
and LP on them. The pre-trained model's handling of negation survives MeZO's small update. Contrast sentences are
MeZO's weakest slice relative to FT (−2.5), but at n = 161 that is 4 sentences, so it is only suggestive.

**The most confident MeZO errors** (P > 0.99 for the wrong class) fall into four groups:

1. *Sarcasm with positive surface words*, wrong for **every** method: *"it has all the excitement of eating
   oatmeal ."* (gold negative, P(pos) = 0.999) and *"sit through this one , and you wo n't need a magic watch to
   stop time ; your dvd player will do it for you ."* (0.999). These need world knowledge that 32 examples cannot
   supply.
2. *Negative vocabulary praising a genre*: *"fresnadillo 's dark and jolting images have a way of plying into
   your subconscious like the nightmare you had a week ago that wo n't go away ."* (gold positive, P(pos) =
   0.0004; all methods wrong).
3. *Mixed polarity, with the gold label following one clause*: *"it 's somewhat clumsy and too lethargically paced
   -- but its story … offers … a terrific climax …"* is gold **negative**, while *"harrison 's flowers puts its
   heart in the right place , but its brains are in no particular place at all ."* is gold **positive**. The
   "X but Y" rule goes opposite ways, so these are annotation ambiguities as much as model errors.
4. *Possible label noise*: *"this riveting world war ii moral suspense story deals with the shadow side of american
   culture …"* is gold negative. MeZO says positive (0.98) and FT follows the gold label (0.007).

**MeZO vs FT disagreements** (62 sentences): FT is right on 38 and MeZO on 24. On FT's wins MeZO is typically
*unsure* rather than wrong with confidence. For *"it 's not the ultimate depression-era gangster movie ."* FT
gives 1.6 × 10⁻⁵ and MeZO 0.60. This fits a model that moved less far from its pre-trained starting point (§6.3).

### 6.2 Why the prompt matters so much (claim C2, Theorem 1)

With the prompt, step 0 *is* the zero-shot model, already at 83.6%. MeZO only has to refine a good solution, in
a landscape the paper argues has low *effective rank*: few directions of large curvature. A random direction in 355M
dimensions still has a usable component along those few directions. Without the prompt, the classifier is a freshly
initialised head (1024 × 1024 dense + 1024 × 2 output, 1.05M parameters) on the `<s>` vector, and it carries no
task information. Every MeZO step perturbs all 355M parameters equally, and the head is only 0.3% of them, so the
loss change caused by learning the head is buried in noise. In 5k steps the model only drifts towards predicting one
class (loss 0.71 → 0.695). FT has no such problem, because backprop computes the head's gradient exactly. **The prompt
is what turns fine-tuning into a problem that a zeroth-order method can solve.**

### 6.3 Calibration: MeZO stays closer to the pre-trained model

**Table 8.** Confidence on the 872 test sentences, seed 42 (`results/calibration_seed42.csv`). ECE = expected
calibration error over 10 confidence bins.

| Method | Acc. | Mean confidence | Median confidence of errors | Errors with conf > 0.95 | ECE |
|---|---|---|---|---|---|
| Zero-shot | 83.6 | 0.84 | 0.69 | 8 / 143 | **0.033** |
| LP | 79.7 | 0.75 | 0.62 | 0 / 177 | 0.044 |
| FT | 92.5 | 0.995 | **1.00** | **59 / 65** | 0.073 |
| MeZO | 90.9 | 0.96 | 0.81 | 26 / 79 | 0.048 |

FT drives its training loss to 0 within about 50 steps and becomes certain about everything: 59 of its 65 errors
are made with more than 95% confidence. MeZO also fits the 32 training sentences (loss 0.002 at 20k steps), yet on
new sentences its ECE is a third lower than FT's, at 1.6 points lower accuracy. With one seed this is a hypothesis.
Our explanation: MeZO's small, noisy steps keep the model near the well-calibrated pre-trained model.

### 6.4 How good is one SPSA gradient estimate? (own extension, claim C4)

On the seed-13 training batch we computed the exact gradient ∇L by backprop and compared it with 16 random
directions (`results/zo_analysis/`).

![Figure 7. Left: relative error of (ℓ⁺ − ℓ⁻)/2ε against the exact directional derivative zᵀ∇L, by ε and precision. Right: cosine between the n-direction SPSA estimate and ∇L.](../figures/fig7_zo_gradient_quality.png)

* **The scalar is accurate; the direction is not.** At ε = 10⁻³ the finite difference matches zᵀ∇L to a median
  relative error of 0.29 (fp32) / 0.25 (fp16). The estimate ĝ = (zᵀ∇L)·z, however, has cosine **4.7 × 10⁻⁵** with
  ∇L. Theory for Gaussian *z* in *d* = 355,412,057 dimensions gives √(2/(πd)) = **4.2 × 10⁻⁵**. Its norm is
  16,000× ‖∇L‖, close to the √d ≈ 18,900 that Lemma 2 predicts for n = 1. Each MeZO step is almost orthogonal to the
  gradient, so progress comes only from accumulating thousands of steps.
* **Averaging n directions** raises the cosine like √(n/d) (right panel). Even n = 16 reaches only 2 × 10⁻⁴,
  which is why the paper prefers n = 1 and more steps.
* **ε and precision.** In fp32 the error falls steadily as ε shrinks, because the O(ε²) truncation error
  dominates. In fp16 it is lowest at ε ≈ 10⁻⁴ and explodes at 10⁻⁵ (median 2.9), where ℓ⁺ − ℓ⁻ is smaller than
  fp16 rounding. **ε = 10⁻³ is safe in half precision**, which justifies our fp16-autocast speed-up (§4.2).

### 6.5 A fine-tuned model as 195 KB of seeds (own extension)

A MeZO run is fully described by the pre-trained model plus its list of (seed, projected_grad) pairs:
`trajectory.npz` is 195 KB for 20k steps, against 776 MB for the fp16 fine-tuned weights. Notebook §7 replays the
trajectory and recovers the trained weights **bit-for-bit** (identical float64 checksum). This makes it practical to
store many task-specific fine-tunes of one base model, and to audit exactly what training did.

## 7. Limitations

* **Scale.** We ran 20k instead of 100k MeZO steps, 2 instead of 5 MeZO seeds, and one hyper-parameter setting
  instead of a grid. Two seeds understate the variance (our std is 0.2, the paper's 1.2), so our MeZO and FT numbers
  are *consistent with* the paper, not more precise than it.
* **One task, one model.** SST-2 is the easiest task in Table 18 and has the strongest zero-shot prompt. The paper's
  MeZO–FT gap is much larger on SNLI (68.5 vs 77.5) and TREC (76.9 vs 85.0), and we did not test any LLM-scale
  (13B–66B) result, which is where MeZO's memory saving matters most.
* **Model selection** on 32 dev sentences is coarse (3.1 points per sentence) and picked early checkpoints for
  both MeZO and FT. The last checkpoints are about 1 point better (Table 1).
* **Baselines.** Our zero-shot (+4.6) and LP (+8.1) are higher than the paper's. Zero-shot equals LM-BFF's published
  number, but the paper's LP number remains unexplained.
* **fp16 autocast for MeZO** is our deviation. The ε study (§6.4) supports it, but we did not train an fp32 MeZO
  run to the end for comparison.
* **Memory** was measured with PyTorch's allocator (excluding the CUDA context) on a 16 GB T4, so ratios are
  comparable to the paper's and absolute values are not.
* **Error analysis** uses one seed and regular-expression slices, which miss implicit negation and contrast.
  Per-slice differences of 1–3 points are statistically weak.
* **Compute.** MeZO used about 12× the GPU time of FT here. It saves memory, not time.

## 8. Conclusion

We re-implemented MeZO from scratch (10 modules, ≈ 1,650 lines: data protocol, prompt classifier, the in-place
seed-based optimiser, three baselines and all analyses) and reproduced its RoBERTa-large SST-2 result on two free
16 GB GPUs.

* **C1 holds.** With forward passes only, MeZO reaches **91.1%** (paper 90.5), against 91.6% for backprop FT (paper
  91.9). The gap is not significant on either seed, and MeZO is far above zero-shot (83.6) and LP (84.1).
* **C2 holds sharply.** Without the prompt, MeZO stays at the majority class (**50.0%**, paper 51.9).
* **C3 holds.** MeZO's peak memory equals inference for four models, and OPT-1.3B, which Adam cannot fit on a 16 GB
  GPU, trains with MeZO in 2.7 GB.
* **C4 (our measurement).** One SPSA estimate has cosine 4.7 × 10⁻⁵ with the true gradient, as theory predicts, and
  ε = 10⁻³ makes it robust to fp16.

Beyond the paper, MeZO is better calibrated than FT, and a MeZO fine-tune can be stored as 195 KB of seeds and
replayed exactly. We documented two baseline discrepancies: one resolved by an independent published number, one
still open. With more compute, the next steps would be 100k steps on all 5 seeds with the paper's learning-rate grid,
the harder tasks (SNLI, TREC), and OPT-1.3B/2.7B trained with MeZO on the same GPU where Adam cannot fit them.


## References

1. Malladi, S., Gao, T., Nichani, E., Damian, A., Lee, J. D., Chen, D., & Arora, S. (2023). *Fine-Tuning Language Models with Just Forward Passes.* NeurIPS 2023. arXiv:2305.17333. Code: https://github.com/princeton-nlp/MeZO
2. Spall, J. C. (1992). *Multivariate stochastic approximation using a simultaneous perturbation gradient approximation.* IEEE Transactions on Automatic Control, 37(3), 332–341.
3. Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., & Stoyanov, V. (2019). *RoBERTa: A Robustly Optimized BERT Pretraining Approach.* arXiv:1907.11692.
4. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL 2019.
5. Gao, T., Fisch, A., & Chen, D. (2021). *Making Pre-trained Language Models Better Few-shot Learners* (LM-BFF). ACL 2021.
6. Schick, T., & Schütze, H. (2021). *Exploiting Cloze Questions for Few Shot Text Classification and Natural Language Inference.* EACL 2021.
7. Socher, R., Perelygin, A., Wu, J., Chuang, J., Manning, C. D., Ng, A., & Potts, C. (2013). *Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank.* EMNLP 2013.
8. Wang, A., Singh, A., Michael, J., Hill, F., Levy, O., & Bowman, S. R. (2019). *GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding.* ICLR 2019.
9. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need.* NeurIPS 2017.
10. Sennrich, R., Haddow, B., & Birch, A. (2016). *Neural Machine Translation of Rare Words with Subword Units.* ACL 2016.
11. Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language Models are Unsupervised Multitask Learners.* OpenAI technical report.
12. Kingma, D. P., & Ba, J. (2015). *Adam: A Method for Stochastic Optimization.* ICLR 2015.
13. Loshchilov, I., & Hutter, F. (2019). *Decoupled Weight Decay Regularization.* ICLR 2019.
14. Zhang, S., Roller, S., Goyal, N., et al. (2022). *OPT: Open Pre-trained Transformer Language Models.* arXiv:2205.01068.
15. Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
16. Chen, T., Xu, B., Zhang, C., & Guestrin, C. (2016). *Training Deep Nets with Sublinear Memory Cost* (gradient checkpointing). arXiv:1604.06174.
17. Wolf, T., et al. (2020). *Transformers: State-of-the-Art Natural Language Processing.* EMNLP 2020 (System Demonstrations).
