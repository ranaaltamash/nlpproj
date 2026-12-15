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
