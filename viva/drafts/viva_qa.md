## Examiner questions and answers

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
almost orthogonally to the true gradient — we *measured* the cosine: ≈ 4.6×10⁻⁵,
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
essentially zero: its footprint equals inference. Our Kaggle measurement:
MeZO peak 1.72 GB vs FT 6.66 GB for RoBERTa-large at our batch sizes.

**Q6. What is the "seed trick"?**
Storing z would cost as much memory as the model. Instead we store one integer
seed per step; re-seeding `torch.manual_seed(seed)` regenerates the identical z
three times (perturb +, perturb −2, restore +1) and a fourth time for the update.
It also means the *whole* fine-tuning run is the list of (seed, projected_grad)
pairs: 20k steps are a few hundred KB instead of a 776 MB checkpoint.

**Q7. Why is the prompt essential for MeZO?**
With the prompt "<S> It was [MASK] ." and label words great/terrible, the
pre-trained MLM head already solves the task (zero-shot 79% in the paper, 81.0%
here [fill]). Fine-tuning only has to *sharpen* an existing solution — a low
effective-rank problem. Without the prompt we use a fresh randomly-initialised
classification head on [CLS], which must be learned from scratch, and a
random-direction optimiser cannot do that in a few thousand steps: the paper
gets 51.9% (chance), we get [fill].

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
in fp16 small ε collapses (relative error 2.2 at 1e-5) and 1e-3 — the paper's
value — is the safe choice in half precision.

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
remains even at full budget. Our curve [fill: still rising / flat] at 20k.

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
Rows true, columns predicted. Zero-shot RoBERTa leans towards one label; FT and
MeZO balance it out. [fill with numbers].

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
