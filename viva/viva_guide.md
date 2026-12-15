# Viva guide: MeZO reproduction (RoBERTa-large, SST-2)

How to use this guide. §1 is the opening statement, to be spoken. §2 explains every concept, first in one
sentence and then in depth. §3 holds the examiner questions, grouped as theory, design choices, "why not X",
more compute, code and figures, and results. §4 walks through the notebook cell by cell. §5 is the live-demo
script, §6 your individual contribution, and §7 the weak points with how to defend them. All numbers are from
`results/` and match the report.

## 1. Two-minute spoken summary (≈ 300 words; read aloud at a calm pace)

> My project reproduces **MeZO**, a NeurIPS 2023 paper from Princeton: *Fine-Tuning Language Models with
> Just Forward Passes*.
>
> **The problem.** Fine-tuning a language model with backpropagation needs far more memory than running it. You
> store every activation for the backward pass, a gradient for every weight, and Adam's two extra copies. The
> paper measures up to twelve times the memory of inference.
>
> **The idea.** MeZO never computes a gradient. Each step it picks a random direction, nudges *all* the weights
> a tiny bit forward along it and then backward, and runs the model twice. The difference between the two
> losses tells it whether that direction is uphill or downhill, and it moves the weights accordingly. The trick
> that makes it memory-free is that the random direction is never stored: it is regenerated from a random seed.
> So training uses exactly as much memory as inference.
>
> **What I did.** I re-implemented everything from scratch in PyTorch: the few-shot data protocol, the prompt
> "*It was [mask].*", the optimiser and three baselines. I ran it on RoBERTa-large on the SST-2 sentiment task with
> sixteen examples per class, on Kaggle's free T4 GPUs.
>
> **Results.** MeZO reaches **91.1 %** test accuracy; the paper reports 90.5. Ordinary fine-tuning gets 91.6; the paper
> has 91.9. The gap is not statistically significant. MeZO is seven points above zero-shot prompting and linear
> probing. Without the prompt, MeZO learns nothing, 50 % in our runs and 52 in the paper's. MeZO's memory equals
> inference: a 1.3-billion-parameter model that cannot be fine-tuned with Adam on my 16 GB GPU fits with MeZO in 2.7 GB.
>
> **Beyond the paper.** I measured that one MeZO gradient estimate points almost at random, a cosine of five in
> a hundred thousand with the true gradient, exactly as theory predicts. I showed that a whole MeZO fine-tune can
> be stored as 195 kilobytes of seeds and replayed bit-exactly. I found that MeZO is better calibrated than
> backprop fine-tuning. And I tracked down two places where the paper's baselines disagree with mine.
>
> The limitation: I ran 20 thousand steps on two seeds instead of 100 thousand on five, so my numbers are
> consistent with the paper but less precise.

## 2. Key concepts: simple first, then in depth

Each concept below has a one-line **simple** version (say this first) and an **in-depth** version (use it if the examiner pushes).

### 2.1 Tokenisation (byte-level BPE)
- **Simple:** the text is chopped into sub-word pieces from a fixed list of 50,265, and each piece gets a number.
- **In depth:** BPE starts from the 256 bytes and repeatedly merges the most frequent adjacent pair. Being byte-level means any string can be encoded, so there is no `<unk>`. `Ġ` marks a leading space, so `" great"` (372) ≠ `"great"`. We require each label word to be one token (`assert len(ids) == 1` in `PromptEncoder.__init__`); otherwise "the probability of the word" would need several mask positions. GLUE text is pre-tokenised (`it 's`), so `'s` becomes `Ġ'` + `s`. That is harmless because RoBERTa saw similar text in pre-training.
- **Where:** `data.py: PromptEncoder.encode`; demonstrated in notebook §2.

### 2.2 Embeddings
- **Simple:** each token number looks up a learned list of 1,024 numbers that describes its meaning.
- **In depth:** an embedding matrix E ∈ ℝ^{50265×1024}, plus learned position embeddings (512 positions), plus LayerNorm. The MLM decoder is *tied* to E, so the "great" score at `<mask>` is a dot product with the input embedding of `Ġgreat`, plus a bias. That is why the label-word choice matters: semantically good label words already lie in the right direction.

### 2.3 Self-attention / Transformer encoder
- **Simple:** every word looks at every other word and decides how much to borrow from each one.
- **In depth:** softmax(QKᵀ/√d_k + M)V, with 16 heads of 64 dimensions. *M* = −∞ for padding (from `attention_mask`), so pads get weight 0. Then a feed-forward net 1024→4096→1024 with GELU, residual connections and LayerNorm, ×24 layers. √d_k keeps the dot products from growing with dimension, which would push the softmax into saturation. Being bidirectional, `<mask>` sees the whole review on both sides. Cost O(T²) per layer, which is fine at T ≈ 30.

### 2.4 Masked-language-model pre-training & the MLM head
- **Simple:** RoBERTa learned by filling in hidden words in a lot of text. We ask it to fill in one more blank.
- **In depth:** the head is dense(1024→1024) → GELU → LayerNorm → decoder (tied to E) + bias. It outputs vocabulary logits of shape [B, 50265]. We take 2 columns of it, giving [B, 2].

### 2.5 Prompt-based fine-tuning (template + verbaliser)
- **Simple:** instead of bolting on a new classifier, we turn the task into a fill-in-the-blank question: "… It was ___." → great/terrible.
- **In depth:** there are no new parameters, so zero-shot works (≈ 79 %). The starting point is already a good classifier, and the fine-tuning objective is aligned with pre-training. MeZO's theory needs exactly this property: a low effective rank of the Hessian, i.e. only a few directions matter. Without the prompt, a random 2×1024 head must be learned from zero. MeZO's random directions almost never hit those few useful head parameters (2,050 out of 355M), so it stays near chance.

### 2.6 Cross-entropy loss
- **Simple:** the penalty is large when the model puts low probability on the correct answer.
- **In depth:** 𝓛 = −mean log softmax(s)_y. It equals the negative log-likelihood, or KL(one-hot ‖ p) up to a constant. Its gradient with respect to the logits is p − onehot(y). It is smooth, which matters for finite differences (MeZO) as well as for backprop. MeZO can also optimise accuracy directly (paper Table 3), because it only needs values, not derivatives.

### 2.7 Backpropagation and Adam
- **Simple:** backprop works out exactly how to nudge every weight, but has to remember everything it computed on the way forward.
- **In depth:** reverse-mode autodiff costs about 2× the forward FLOPs and stores activations O(B·T·L·H). Adam keeps m and v per parameter. In fp32 that is 4 B (weights) + 4 B (grads) + 8 B (Adam) = 16 B per parameter, so 355M → about 5.7 GB before activations. For OPT-1.3B → about 21 GB, which does not fit on a 16 GB T4 (our memory experiment shows the OOM).

### 2.8 Zeroth-order optimisation / SPSA / MeZO
- **Simple:** wiggle *all* the weights a tiny bit in one random direction, see whether the loss goes up or down, and step the other way. Never store the direction; remember only the random seed that made it.
- **In depth:** projected_grad = (𝓛(θ+εz) − 𝓛(θ−εz))/2ε ≈ zᵀ∇𝓛. The update is −η·projected_grad·z. It is unbiased in expectation, but E‖ĝ‖² ≈ d‖∇𝓛‖², so the learning rate must be about 1/d smaller in the worst case (Lemma 2). Theorem 1 says the slowdown is really r (the effective rank of the Hessian), not d. In memory terms: z is regenerated 4 times per step from `torch.manual_seed(seed)`, so the extra memory is one tensor's worth of noise.

### 2.9 Learning rate and ε
- **Simple:** the learning rate sets the step size. ε sets how far we wiggle to measure the slope.
- **In depth:** MeZO uses lr 1e-6 vs FT 1e-5 (Adam's step is normalised per parameter; MeZO's step size is |pg|·|z_i| per coordinate). If ε is too big, curvature adds an O(ε²) error. If ε is too small, ℓ+ − ℓ− falls below floating-point resolution. Our ε-sweep (Fig. 7) measures exactly this.

### 2.10 Few-shot evaluation protocol & model selection
- **Simple:** we train on 32 sentences, choose the best checkpoint on 32 other sentences, and test once on 872 sentences never seen.
- **In depth:** LM-BFF sampling uses data seeds {13, 21, 42, 87, 100}. A tiny dev set makes checkpoint selection noisy: one dev example is worth 3.1 %. The test set is used only for reporting. Variance across seeds is large (paper std ≈ 1–2 points), which is why we report each seed.

### 2.11 Accuracy, precision, recall, F1, confusion matrix
- **Simple:** accuracy = % correct. The confusion matrix shows what kind of mistake: negatives called positive, or the reverse.
- **In depth:** precision_c = TP/(TP+FP), recall_c = TP/(TP+FN), F1 = harmonic mean. Macro-F1 averages over classes and exposes a bias toward one label (e.g. zero-shot leaning "great").

### 2.12 Mixed precision (fp32 vs fp16)
- **Simple:** fp16 numbers are half the size and faster on tensor cores, but less precise.
- **In depth:** fp16 has about 3 significant decimal digits (10-bit mantissa) and a maximum of 65,504. Autocast runs matmuls in fp16 and reductions/softmax in fp32. For MeZO the issue is cancellation: ℓ+ and ℓ− differ in roughly the 4th–6th digit. Our analysis shows the error at ε = 1e-3 in each precision, and that decides which one we use.

## 3. Examiner questions and answers

Each answer is written to be *spoken* in 20–60 seconds. Where a number is
quoted it comes from `results/` (see the Results section of the report).

### A. Theory

**Q1. In one sentence, what does MeZO do?**
It fine-tunes a language model using only two forward passes per step: it nudges
all weights along one random direction *z*, measures how the loss changes, and
moves the weights along *z* scaled by that change, so it needs no backprop and
no stored activations, gradients or optimiser state.

**Q2. What is SPSA and why is it an unbiased gradient estimator?**
SPSA estimates ∇L as ĝ = [(L(θ+εz) − L(θ−εz)) / 2ε]·z with z ~ N(0, I). By
Taylor expansion the bracket ≈ zᵀ∇L, so ĝ ≈ z zᵀ ∇L, and E[z zᵀ] = I, hence
E[ĝ] ≈ ∇L. The O(ε²) Taylor remainder is the only bias; it vanishes as ε → 0.

**Q3. If it is unbiased, why is it slow?**
Because its variance is enormous. Lemma 2 of the paper: E‖ĝ‖² = (d+n−1)/n ·
‖∇L‖², with d ≈ 3.55 × 10⁸ for RoBERTa-large. Each single estimate points
almost orthogonally to the true gradient — we *measured* the cosine: ≈ 4.7×10⁻⁵,
matching the theoretical √(2/(πd)) ≈ 4.2×10⁻⁵. So each step makes a tiny amount
of progress, and MeZO needs ~10–100× more steps than Adam.

**Q4. Then why does it work at all on a 355M-parameter model?**
The paper's Theorem 1: the slow-down depends on the *effective rank* of the loss
Hessian, not on d. Fine-tuning a pre-trained model from a good prompt happens in
a low-dimensional landscape, so progress per step is governed by a small r, not
by 355M. This is also why the prompt matters so much (Q7).

**Q5. What is the memory argument exactly?**
Backprop must keep every layer's activations for the backward pass, plus
gradients (1×params) and Adam's two moments (2×params). MeZO only runs forward
passes in inference mode and regenerates z from a seed, so the extra memory is
essentially zero: its footprint equals inference. Our measurement at batch 1, 400 tokens:
RoBERTa-large inference 0.75 GB, MeZO 0.77 GB, FT 3.88 GB; OPT-1.3B MeZO 2.7 GB while
FT does not fit in 15 GB at all. In the real training runs: MeZO 2.0 GB with a batch of 32, FT 6.7 GB with a batch of 8.

**Q6. What is the "seed trick"?**
Storing z would cost as much memory as the model. Instead we store one integer
seed per step; re-seeding `torch.manual_seed(seed)` regenerates the identical z
three times (perturb +, perturb −2, restore +1) and a fourth time for the update.
It also means the *whole* fine-tuning run is the list of (seed, projected_grad)
pairs: 20k steps are a few hundred KB instead of a 776 MB checkpoint.

**Q7. Why is the prompt essential for MeZO?**
With the prompt "<S> It was [MASK] ." and label words great/terrible, the
pre-trained MLM head already solves the task (zero-shot 79.0% in the paper, 83.6%
here). Fine-tuning only has to *sharpen* an existing solution — a low
effective-rank problem. Without the prompt we use a fresh randomly-initialised
classification head on [CLS], which must be learned from scratch, and a
random-direction optimiser cannot do that in a few thousand steps: the paper
gets 51.9% (chance), we get 50.0%. Both our runs predict a single class for all 872 sentences.

**Q8. What is masked language modelling and how do we use it as a classifier?**
RoBERTa was pre-trained to predict masked tokens. We place one <mask> token in
the template and read the logits of the MLM head at that position, restricted
to the two label-word ids (6587 " terrible", 372 " great"). Softmax over those
two logits gives P(neg), P(pos). No new parameters are introduced.

**Q9. What is byte-level BPE and why do label words have a leading space?**
RoBERTa's tokenizer works on bytes and merges frequent pairs; a space is part of
the following token (shown as Ġ). " great" (with space) is a single token 372,
while "great" without a space is a different id. Our code asserts each label word
is exactly one token, otherwise the classifier would be ill-defined.

**Q10. Why cross-entropy, and how is it computed in MeZO?**
Same loss as FT: CE over the two label-word logits. MeZO only needs the scalar
loss value at θ+εz and θ−εz; it never differentiates it.

**Q11. What does ε control?**
The finite-difference step. Too large → the Taylor approximation fails (bias);
too small → the loss difference drowns in floating-point rounding. Our
measurement (Fig. 7): in fp32 the relative error is minimal at ε ≈ 1e-5…1e-4, but
in fp16 small ε collapses (median relative error 2.9 at 1e-5, i.e. pure rounding noise) and 1e-3, the paper's
value, is the safe choice in half precision (0.25 in fp16 vs 0.29 in fp32).

### B. Design choices

**Q12. Why this paper over the others you considered?**
Three candidates (docs/paper_selection.md): Contrastive Decoding, VeRA, MeZO.
MeZO is training-centric (rubric B wants a training pipeline), runs on a 16 GB
T4 at 355M params, has an exact table to compare against (Table 18, k=16), and
has interesting maths (SPSA variance, effective rank) to explain.

**Q13. Why RoBERTa-large and SST-2?**
That is the paper's own small-model setting, so our numbers are directly
comparable to Table 18. SST-2 is the task with the clearest prompt and the
largest zero-shot signal.

**Q14. Why k = 16 examples per class?**
It is the paper's (and LM-BFF's) protocol: 16 train + 16 dev per class sampled
with seeds {13, 21, 42, 87, 100}. Few-shot is also where FT memory is the
bottleneck the paper cares about, and it keeps each run cheap.

**Q15. Why 20k MeZO steps instead of 100k?**
GPU budget (≤ 6 GPU-h requested). At 0.28 s/step with fp16 autocast, 100k steps ×
5 seeds would be ~39 GPU-h. We ran 20k steps × 2 seeds; the paper's own learning
curve shows most of the gain arrives by 20k. This is a scaled-down reproduction
and the report says so.

**Q16. Why fp16 autocast for MeZO?**
2× speed (0.54–0.78 → 0.27–0.29 s/step on T4). Weights stay fp32 so the tiny
updates (lr·pg ~ 1e-6) are not lost to fp16 rounding; only the forward pass
runs in half precision. We checked with the ε study that ε=1e-3 is still
accurate in fp16.

**Q17. Why model.eval() during MeZO training?**
Dropout would make L(θ+εz) and L(θ−εz) use different random masks, so their
difference would contain dropout noise far larger than the ε-signal. The
official code also disables dropout.

**Q18. Why batch size 64 with only 32 training examples?**
With k=16 per class there are only 32 training examples, so a batch of 64 is
capped at the whole set (`min(batch_size, len(train_feats))` in train.py; the
official HF-Trainer code behaves the same, since a loader over 32 examples cannot
return 64). Every step is therefore full-batch: both forward passes see the same
32 sentences, so the loss difference contains no mini-batch noise.

**Q19. How do you pick the reported checkpoint?**
Evaluate on the 32-example dev set every N steps; keep the first checkpoint with
strictly best dev accuracy; report its *test* accuracy. Test is never used for
selection — same as the paper.

**Q20. Why is linear probing (LP) a baseline?**
It isolates "how good are the frozen features?". LP fits logistic regression on
the frozen <mask> hidden state. If MeZO beats LP, it is actually changing the
network, not just reading features.

### C. "Why not X?"

**Q21. Why not LoRA or prefix tuning?**
They reduce *optimiser and gradient* memory, but still need backprop activations.
MeZO is orthogonal and in fact composes with them (paper Table 18 has MeZO+LoRA,
MeZO+prefix). Our point was to test the full-parameter claim.

**Q22. Why not just use gradient checkpointing for FT?**
Checkpointing trades compute for activation memory but still stores gradients
and Adam state (3× params) — 4.3 GB for RoBERTa-large in fp32 — and still runs
a backward pass. MeZO's memory equals inference.

**Q23. Why not average several z per step (n-SPSA)?**
It reduces variance by n (we show cosine grows ~√n in Fig. 7b) but costs 2n
forward passes; the paper found n=1 with more steps to be the best use of
forward passes.

**Q24. Why not a larger model such as OPT-1.3B?**
It fits for MeZO on a T4, but FT of 1.3B needs ~27 GB (paper Fig. 3) and would
not fit — so we could not run the baseline under identical conditions. We
instead measured memory only (Fig. 6) for OPT-125m/350m/1.3B.

### D. More compute

**Q25. What would you do with more compute?**
(1) 100k MeZO steps × all 5 seeds, to match Table 18 exactly; (2) the lr grid
{1e-7, 1e-6, 1e-5}; (3) other tasks (SST-5, SNLI, RTE) where the paper's gap
between MeZO and FT is larger; (4) k=512; (5) OPT-13B on SuperGLUE, where
MeZO's memory advantage really bites.

**Q26. Do you expect the MeZO–FT gap to close with more steps?**
Partly: the paper's 100k-step MeZO is 90.5 vs FT 91.9, so a ~1.4-point gap
remains even at full budget. Our test curve is nearly flat after 5k steps but still creeping up
(seed 42: 91.4 at 10k → 91.9 at 20k), and our last checkpoints (92.3 / 91.9) are already within 0.5 of FT
on the same seeds. The limiting factor is less the step count than the 32-sentence dev set used for selection.

### E. Code and figures

**Q27. Explain `p.add_(z, alpha=scale * eps)`.**
In-place θ ← θ + scale·ε·z. scale is +1, −2, +1 for the three calls, so the
weights go to θ+εz, then θ−εz, then back to θ. In-place avoids allocating a
copy of the model.

**Q28. Explain `pg = (loss_pos - loss_neg) / (2 * eps)`.**
The central finite difference: an estimate of the directional derivative zᵀ∇L.
It is the only number the optimiser keeps per step, together with the seed.

**Q29. How do you know replaying the trajectory really gives the same model?**
§7 of the notebook replays the saved (seed, pg) list from the pre-trained
weights and compares a float64 checksum of all parameters with the checksum
logged during training: identical to the last digit (−613106.6249770909 in the
smoke test), on the same hardware.

**Q30. How do you know the test set does not leak?**
`check_leakage` asserts no k-shot train/dev sentence appears in the 872 test
sentences; `metrics.json` records the result. The demo also checks that the
six new sentences are not in SST-2.

**Q31. Interpret Fig. 2 (learning curves).**
x = MeZO steps, y = dev and test accuracy. Curves start at the zero-shot level
(step 0 = prompt only) and rise; dev is noisy because it has only 32 examples
(one example = 3.1 points). The dot marks the selected best-dev step.

**Q32. Interpret Fig. 7 (ZO gradient quality).**
(a) relative error of the finite difference vs ε, for fp32 and fp16: a U-shape —
truncation error on the right, rounding error on the left; fp16's left side
rises much earlier. (b) cosine between n-SPSA estimate and the true gradient vs
n: tiny (~1e-4) and growing like √n — the visual form of Lemma 2.

**Q33. Interpret the confusion matrices.**
Rows true, columns predicted. Zero-shot is biased towards "great": 118 of 428 negative
reviews are called positive, but only 25 of 444 positives are called negative. MeZO cuts the first number to 47
and FT to 36, so training mostly fixes the negative class (zero-shot 72.4% → MeZO 89.0% on negatives).

**Q34. What did you change relative to the official code? (ownership)**
Rewritten from scratch, ~1k lines, single-file modules: (1) explicit trajectory
storage + bit-exact replay check; (2) fp16 autocast for the ZO forward passes;
(3) an ε × precision study and an n-SPSA cosine study not in the paper; (4) error
analysis by slice (negation, contrast, length); (5) a 2-GPU job queue for
Kaggle; (6) a demo that can reconstruct the MeZO model from 2 KB–300 KB of seeds.

**Q35. What bugs did you hit?**
(1) Smoke v2 crashed: best checkpoint was only written on improvement, so a run
whose step-0 dev accuracy was never beaten had no file → save at step 0.
(2) transformers v5 renamed `torch_dtype` → `dtype`. (3) The first Kaggle account
silently ran on CPU (no phone verification). (4) Kaggle does not export executed
notebooks → copy `__notebook__.ipynb` at the end.

### F. Results and their interpretation

**Q36. Your zero-shot is 83.6 but the paper says 79.0. Is your prompt wrong?**
No. Zero-shot involves no randomness, and 83.6 is *exactly* the number LM-BFF (Gao et al. 2021,
Table 3) reports for this template and these label words, and MeZO takes its prompts from LM-BFF.
So an independent published number confirms our template, tokenisation and label-word scoring. The
MeZO paper's 79.0 must come from a different zero-shot evaluation; the paper does not say which.

**Q37. Your linear probe is 8 points better than the paper's. Did you cheat?**
I treated it as a bug hunt. The official code uses (a) a different feature, the input of
`lm_head.decoder`, and (b) `LogisticRegressionCV`. `lp_variants.py` crosses both on 5 seeds. All four
variants give 82–84%. The official recipe is the *least* stable, with one seed at 74.1 because
cross-validation on 32 examples picks C ≈ 0.0008. So neither difference explains 76.0, and I report it as
not reproduced. LP uses no test information: the classifier sees only the 32 training sentences.

**Q38. Why does the "5k steps" row equal the main MeZO row?**
Best-dev selection. The dev set has 32 sentences, and both seeds reach 30/32 by step 2k or 5k and never beat it.
The tracker keeps the *first* maximum, so the selected checkpoint lies inside the first 5k steps either way.
That is why I also show the last checkpoint (92.1 mean), clearly labelled as not a protocol number.

**Q39. Is MeZO really worse than FT, or is it noise?**
Paired exact McNemar test on the same 872 sentences: seed 13, 16 vs 26 discordant sentences, p = 0.16;
seed 42, 24 vs 38, p = 0.10. Not significant. The paper's 1.4-point gap has the same direction. Bootstrap
95% intervals are about ±1.9 points wide.

**Q40. What surprised you most?**
Calibration. FT is right more often, but 59 of its 65 errors are made with more than 95% confidence (ECE 0.073).
MeZO's ECE is 0.048, and the zero-shot model 0.033. MeZO's tiny noisy steps seem to keep the model close to the
calibrated pre-trained model. One seed only, so it is a hypothesis.

**Q41. Show me an error and explain it.**
*"it has all the excitement of eating oatmeal ."* Gold negative, MeZO P(positive) = 0.999, and FT and
zero-shot are wrong too. "Excitement" is a positive word. The negativity comes from world knowledge that eating
oatmeal is dull, i.e. sarcasm. Sixteen training examples cannot teach that.

**Q42. Is your result reproducible?**
Three levels. (1) Every run is seeded, and MeZO's trajectory replays bit-exactly (checksum identical).
(2) The LP features computed on a CPU in fp32 gave exactly the same five accuracies as on the T4 GPUs.
(3) The whole notebook was run twice on Kaggle in fresh sessions (2.3 h each). All 16 runs' test predictions are
byte-identical, the MeZO trajectories are `np.array_equal`, and the summary and significance tables match to every
digit; only wall-clock times differ (report §5.6, Table 6). The honest caveat: run-to-run noise is zero, but
seed-to-seed variation (which k-shot sentences you draw) is ±1.7 for FT, and that is the variation that matters.

## 4. Code walkthrough, cell by cell (notebook `notebooks/reproduction.ipynb`)

The notebook writes each module to disk with `%%writefile`, so a code cell *is* the file in `src/mezo_repro/`. Line numbers refer to the repo files.

| § / cell | What it does | What to say if asked |
|---|---|---|
| **0a Config** | `SMOKE`, model name, `K = 16`, seeds, and the hyper-parameter dicts `MEZO`, `FT`, `ABL` | "Every number the paper specifies is here: MeZO lr 1e-6, ε 1e-3, batch 64; FT lr 1e-5, batch 8, 1,000 steps. The only scaled-down value is MeZO steps: 20k instead of 100k." |
| **0b Env check** | prints the Python/torch/transformers versions and the GPUs; fails fast without a GPU | "This assertion caught our first Kaggle run, which silently ran on CPU because that account wasn't phone-verified." |
| **0c Reuse** | copies results from an attached earlier run (off by default) | "With no input attached it does nothing, so every experiment trains from scratch." |
| **1.1 `data.py`** | `load_sst2` (l.47) → `kshot_split` (l.57) → `PromptEncoder.encode` (l.109) → `collate` (l.134) | k-shot: `np.random.seed(seed); np.random.shuffle(order)` then first 16 per label = train, next 16 = dev (l.57–71), so they are disjoint by construction. Template ids are built by hand: `[cls] + sentence + " It was" + [mask] + "." + [sep]`. `mask_pos = 1 + len(sent_ids) + len(prefix_ids)` (l.117); the assert checks it really points at `<mask>`. Truncation cuts the sentence only (the `budget` on l.113), never the template. `collate` pads to the batch maximum and builds `attention_mask`. |
| **1.2 `model.py`** | `PromptMLMClassifier` (l.34): `mask_hidden` (l.43) and `forward` (l.48) | Shapes: `input_ids [B,T]` → encoder → `[B,T,1024]`; gather at `mask_pos` with `hidden[torch.arange(B), mask_pos]` (l.46) → `[B,1024]`; `lm_head` → `[B,50265]`; select the two label ids → `[B,2]`. "We apply the LM head only at the mask position, which saves computing 50k logits for every token." `CLSHeadClassifier` is the no-prompt ablation: HF `AutoModelForSequenceClassification` with a new random head. |
| **1.3 `mezo.py`** | `perturb` (l.43), `update` (l.51), `step` (l.62), `replay` (l.79) | `torch.manual_seed(seed)` then one `torch.normal` per parameter **in the same order** gives the same `z` every time. In `p.add_(z, alpha=scale*eps)` the trailing underscore means in-place, so no copy of the weights is made. `step`: +ε → loss, −2ε → loss, +ε (restore), `projected_grad = (l+ − l−)/2ε` (l.72), then `update` regenerates `z` again. `@torch.no_grad()` means autograd records nothing, so no activations are kept. |
| **1.4 `train.py`** | `evaluate` (l.65), `BestTracker` (l.99), `train_ft` (l.124), `train_mezo` (l.183), `train_lp` | **FT:** `model.train()` (dropout on) → forward → CE → `backward()` → clip to 1.0 → AdamW step → linear LR decay. **MeZO:** `model.eval()` (dropout off!) → `loss_fn` closure over a *fixed* batch → `opt.step(loss_fn)`. **Selection:** `BestTracker.update` keeps the test result of the first checkpoint with the strictly best dev accuracy. |
| **1.5 `run.py`** etc. (+ `memory.py`, `zo_analysis.py`, `analysis.py`, `demo.py`, `lp_variants.py`) | CLI wrapper: data → model → method → writes `metrics.json`, `curve.csv`, `history.csv`, `test_predictions.csv`, `trajectory.npz` | "One experiment = one process. That keeps GPU memory and RNG state independent and lets both GPUs work in parallel." |
| **2 Data walkthrough** | shows raw sentences, a k-shot sample, the token table, `mask_pos`, the padded batch and the attention mask | rubric C2: the live preprocessing demonstration |
| **3 Forward pass** | prints the tensor shape at every stage and the top-5 words the MLM head puts at `<mask>` for 4 test sentences | rubric B2: tensor dimensions |
| **4 Experiments** | builds the 2 GPU queues, runs them in threads with `subprocess.call`, prints progress every 15 min, then shows the evaluation lines of the logs | "Queues: GPU0 = ZO analysis, MeZO seed 13, ablation 13, cheap runs; GPU1 = memory profile (first, so the GPU is empty), MeZO seed 42, …" |
| **5 Results** | `analysis.run_all` → summary tables + 8 figures; paired McNemar tests; the LP-variants table | Read the figures in order Fig 1 → 8. "The significance table is why I say MeZO ≈ FT: p = 0.16 and 0.10. The LP-variants table is a bug hunt: the paper's LP is 8 points lower than ours, and I tested the two code differences I found in the official repo. Neither explains it." |
| **6 Error analysis** | slice accuracies (negation, contrast, length, class) + the most confident MeZO errors + MeZO/FT disagreements | |
| **7 Replay** | rebuilds the model from `trajectory.npz` (first 1,000 steps) and compares float64 checksums | "Bit-exact, because we also replay the ±ε perturbations, so the float rounding is identical." |
| **8 Demo** | new sentences → zero-shot / MeZO / FT probabilities + top `<mask>` words; checks the sentences aren't in SST-2 | rubric C3–C5 |
| **last** | copies papermill's executed notebook into the outputs | |

### "Explain this line" quick answers
* `hidden[torch.arange(hidden.size(0), device=hidden.device), mask_pos]`: advanced indexing that takes, for each row *b*, the vector at position `mask_pos[b]`. Result `[B, H]`.
* `vocab_logits[:, self.label_word_ids]`: keeps 2 of the 50,265 columns, so the softmax is over {terrible, great} only.
* `F.cross_entropy(logits.float(), labels)`: computes log-softmax and NLL in one numerically stable call. `.float()` upcasts fp16 logits before the softmax.
* `self.rng.randint(1_000_000_000)`: draws the per-step perturbation seed from a NumPy generator seeded with the data seed. That makes a run reproducible and replayable.
* `p.add_(z, alpha=-self.lr * projected_grad)`: θ ← θ − η·g·z, in place.
* `scaler.scale(loss).backward()`: with fp16, multiplies the loss so small gradients don't underflow. We train FT in fp32, so the scaler is disabled (`enabled=False`) and this is a plain `backward()`.
* `torch.nn.utils.clip_grad_norm_(…, 1.0)`: rescales the whole gradient vector if its L2 norm > 1. It stabilises early FT steps.
* `get_linear_schedule_with_warmup(opt, 0, steps)`: the LR decays linearly from 1e-5 to 0 over 1,000 steps.

## 5. Live demo script (rubric C, about 5 minutes)

**Before the viva:** open the private Kaggle notebook **"MeZO Live Demo"** while logged in as the account that ran
the reproduction (it is `notebooks/live_demo.ipynb` in the repo). Check that the right-hand panel lists
*mezo-reproduction-sst2* under **Input**; if it does not, use *Add Input → Your Work → Notebooks →
mezo-reproduction-sst2*. Turn **Internet on** (Settings). Click *Run all* once, so that the models are cached. With the
input attached, it needs no GPU and loads all three models in about a minute.

*If the input cannot be attached* (another account, Colab, your laptop), the notebook still runs. On a GPU it
rebuilds MeZO exactly from `trajectory.npz` and retrains FT (about 16 min on a T4: do it before the viva, not during).
On a CPU it shows only the zero-shot model. Also keep the executed main notebook open (`notebooks/reproduction.ipynb`,
or the Kaggle version of "MeZO Reproduction SST2") for the training logs and figures.

| Step | What to show | What to say |
|---|---|---|
| 1. Execution (C1) | Main notebook §4: the job table (every job `ok`, minutes per job) and the log excerpt (`[MeZO] step 20000 loss … 0.28s/step`) | "Both T4 GPUs ran in parallel: MeZO seed 13 on one and seed 42 on the other, each about an hour and a half." |
| 2. Data and preprocessing (C2) | Demo §1: the token table, `mask_pos`, the padded batch and attention mask | "The review becomes a cloze question. `Ġ` is the space marker of byte-level BPE. Position 20 is the mask. Padding is on the right and masked out by the attention mask. Note that SST-2 is lower-cased and pre-tokenised (\"it 's\"), while my demo sentences are normal English. That is a small domain shift, and the model still handles it." |
| 3. Inference on unseen input (C3) | Demo §3, then type the examiner's own sentence into the last cell | "None of these sentences are in SST-2; the cell checks it." |
| 4. Interpret the output (C4) | P(neg)/P(pos) and top-5 mask words for the three models | Read §4 of the demo notebook: zero-shot's bias towards *great*, FT's extreme confidence, MeZO's more moderate probabilities. On the stopped-clock sarcasm sentence zero-shot is fooled but MeZO and FT are not; point out that the oatmeal sentence in the test set still fools all three. The top-5 words stay ordinary English (*okay, fine, decent* for the mixed review), so fine-tuning did not wipe the LM's vocabulary. |
| 5. Workflow (C5) | README diagram / notebook table of contents | "Config → data → model → MeZO/FT/LP → metrics.json → analysis → figures. Every figure is regenerated from raw files by `python -m mezo_repro.analysis`." |

**If the examiner asks to see training happen live:** run main notebook §2–3 on a GPU (1 minute), or run
`python -m mezo_repro.run --method mezo --steps 50 --eval-every 25 --max-test 64 --seed 13` in a Kaggle terminal.
It shows the loss and |projected_grad| per step. Say up front that 50 steps will not change the accuracy much.

## 6. Individual contribution (rubric E)

Point to `docs/progress_log.md`, which has a dated row per decision and per bug. Things that are mine, not the paper's:
* A from-scratch implementation (10 modules, ≈ 1,650 lines). The official code was read for the protocol, not copied.
* The **gradient-quality study** (Fig. 7): ε × precision, and cosine vs number of directions.
* **Trajectory replay** with a checksum (bit-exact), and the "195 KB fine-tune" observation.
* **Debugging the paper's LP number** (Table 5, `lp_variants.py`) and resolving the zero-shot number via LM-BFF.
* **Paired significance tests** and **calibration analysis** (Tables 2 and 8).
* **Engineering:** fp16 autocast for MeZO (2× faster, justified by the ε study); two-GPU job queues; and debugging three failures:
  CPU-only Kaggle account, the missing step-0 checkpoint, and Kaggle not exporting the executed notebook.

## 7. Honest weak points and how to defend them

| Weak point | Likely question | Defence |
|---|---|---|
| 20k MeZO steps, not 100k | "So you didn't reproduce it?" | "I reproduced the *claim* under a 5× smaller budget. The paper's own learning curves rise with steps, so 20k is a lower bound, and I still match their 100k number. My last checkpoints (92.1) show more is available." |
| 2 MeZO seeds vs 5 | "Your std of 0.2 is meaningless." | "Agreed, two seeds underestimate the variance. I report per-seed values, bootstrap CIs and McNemar tests instead of leaning on the std. The paper's std of 1.2 is the honest spread." |
| No hyper-parameter grid | "Maybe a different lr is much better?" | "I used the official scripts' default lr (1e-6). A grid can only raise MeZO, and I already match the paper's best-of-grid." |
| Zero-shot and LP differ from the paper | "Then your baselines are wrong?" | "Zero-shot equals LM-BFF's published 83.6 exactly. For LP I tested the two code differences I found. Neither explains the gap, and I say so in the report rather than tuning my baseline down." |
| Best-dev selection picks early checkpoints | "Your selection is broken." | "It is the paper's protocol. The 32-sentence dev set is coarse (3.1 points per sentence). I show the effect openly with a last-checkpoint row that I do *not* use as the headline." |
| fp16 autocast for MeZO (paper: fp32) | "You changed the method." | "Only the forward-pass arithmetic. Weights, perturbations and updates stay fp32. I measured that at ε = 1e-3 the finite-difference error is the same in fp16 and fp32 (Fig. 7). This is exactly where fp16 would hurt, and it doesn't." |
| Only SST-2, the easiest task | "Would it hold on NLI?" | "Probably less well. The paper's own MeZO–FT gap is 9 points on SNLI. That is the first thing I would run with more compute." |
| MeZO is 12× slower than FT here | "Then why use it?" | "It saves memory, not time. At 1.3B parameters FT does not fit on this GPU at all, so MeZO is the only full-parameter option." |
| Error-analysis slices use regexes on one seed | "That's not rigorous." | "It's exploratory, and I say so. The examples are real test sentences with the model's probabilities, which is what the rubric asks for." |
| Calibration finding is one seed | "Overclaiming?" | "I present it as a hypothesis, with its evidence (ECE 0.048 vs 0.073, 26 vs 59 over-confident errors)." |
