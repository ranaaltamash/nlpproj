## 6. Analysis and discussion

### 6.1 Error analysis on real test sentences

We analyse data seed 42, the seed for which every method was run
(`results/error_analysis_predictions_seed42.csv`, one row per test sentence with every method's prediction
and probability). MeZO makes 79 errors out of 872. FT makes 65. **41 sentences are wrong for both**, and 15 are
wrong for all four methods.

**Table 6.** Accuracy (%) on linguistically motivated slices of the test set (seed 42).

| Slice | n | Zero-shot | LP | FT | MeZO |
|---|---|---|---|---|---|
| all | 872 | 83.6 | 79.7 | 92.5 | 90.9 |
| contains negation (*not, n't, no, never…*) | 200 | 79.5 | 79.0 | 91.0 | **91.5** |
| contains contrast (*but, although, though, yet…*) | 161 | 85.1 | 78.3 | 91.3 | 88.8 |
| short (≤ 10 words) | 152 | 83.6 | 77.6 | 91.4 | 90.8 |
| long (> 25 words) | 225 | 81.3 | 76.9 | 90.2 | 90.7 |
| true label negative | 428 | **72.4** | 86.9 | 91.6 | 89.0 |
| true label positive | 444 | 94.4 | 72.7 | 93.5 | 92.8 |

![Figure 4. Confusion matrices, seed 42 (rows = true, columns = predicted).](../figures/fig4_confusion_matrices.png)

**What training fixed.** The zero-shot prompt is **biased towards "great"**: it labels 118 of 428
negative reviews positive but only 25 of 444 positive reviews negative, so it is 72.4% accurate on
negatives. MeZO removes most of this bias (89.0% on negatives). Against zero-shot it fixes 83 sentences
and breaks 19. Typical fixes are negative sentences that the prompt alone read as positive:

* *"a sometimes tedious film ."*: 0.68 → 0.30
* *"manages to be both repulsively sadistic and mundane ."*: 0.73 → 0.04
* *"the title not only describes its main characters , but the lazy people behind the camera as well ."*: 0.67 → 0.15

**Negation is not MeZO's weakness.** One might expect a random-direction optimiser to learn only
"surface" word polarity. Yet MeZO is as good on sentences with negation (91.5%) as on the rest, and it
beats both zero-shot (+12.0) and LP (+12.5) on them. The negation handling comes from the pre-trained
model and survives MeZO's small update. Contrast sentences are MeZO's weakest slice relative to FT (−2.5),
but with n = 161 one sentence is 0.6 points, so this is suggestive only.

**What remains wrong: a taxonomy of the most confident MeZO errors** (P > 0.99 for the wrong class):

1. *Sarcasm and irony with positive surface words*, wrong for **every** method:
   *"it has all the excitement of eating oatmeal ."* (gold negative, MeZO P(pos) = 0.999);
   *"sit through this one , and you wo n't need a magic watch to stop time ; your dvd player will do it
   for you ."* (0.999); *"the iditarod lasts for days - this just felt like it did ."* (0.9995).
   Understanding these needs world knowledge (oatmeal is dull, the Iditarod is long). A 16-example
   fine-tune cannot supply this, and neither can a sentence-level polarity lexicon.
2. *Negative vocabulary in a positive review*: *"fresnadillo 's dark and jolting images have a way of
   plying into your subconscious like the nightmare you had a week ago that wo n't go away ."* (gold
   positive, P(pos) = 0.0004). *dark, jolting, nightmare* describe a horror film's *success*. All four
   methods fail.
3. *Mixed-polarity sentences where the gold label follows one clause*: *"it 's somewhat clumsy and too
   lethargically paced -- but its story … offers a solid build-up , a terrific climax , and some nice
   chills along the way ."* (gold **negative**, MeZO 0.998 positive) and *"harrison 's flowers puts its
   heart in the right place , but its brains are in no particular place at all ."* (gold **positive**,
   MeZO 0.003). SST-2 labels whole sentences by the annotators' overall impression. "X but Y" goes to
   the *but*-clause in the first case and to the main clause in the second, so these are arguably
   annotation ambiguities rather than model errors.
4. *Possible label noise*: *"this riveting world war ii moral suspense story deals with the shadow side of
   american culture : racial prejudice in its ugly and diverse forms ."* is gold **negative**. FT
   follows the gold label (P(pos) = 0.007) and MeZO says positive (0.98). Most readers would side with MeZO.

**MeZO vs FT disagreements** (62 sentences, seed 42): FT is right on 38 and MeZO on 24. FT's extra
wins are mostly sentences needing a finer reading of a clause (*"in execution , this clever idea is far less
funny than the original"*: FT 1.5 × 10⁻⁷, MeZO 0.69; *"it 's not the ultimate depression-era gangster
movie ."*: FT 1.6 × 10⁻⁵, MeZO 0.60). MeZO is *unsure* here (P near 0.5–0.7), while FT is
certain. This fits a model that moved less far from its pre-trained starting point.

### 6.2 Why the prompt matters so much (claim C2, and Theorem 1)

With the prompt, step 0 *is* the zero-shot model: it already scores 83.6%. MeZO only has to make a
good solution slightly better, which is a local refinement in a landscape the paper argues has low
*effective rank* (few directions with large curvature). A random direction *z* in 355M dimensions has a
non-negligible component along those few important directions, so the loss difference ℓ⁺ − ℓ⁻ carries
signal.

Without the prompt, the classifier is a freshly initialised head (a 1024 × 1024 dense layer and a
1024 × 2 output layer, 1.05M parameters) on top of the `<s>` (`[CLS]`) vector. Its starting point carries **no task information** (50%), and the head must be learned from
scratch. Every MeZO step perturbs *all* 355M parameters with the same ε. The head that has to be learned
is 0.3% of the parameters, so its share of ‖z‖² and of the loss change is tiny, so the projected gradient is almost pure
noise. In 5k steps the model only drifts along the "predict one class" direction (loss 0.71 → 0.695),
exactly as the paper's 51.9% suggests. FT has no such problem, because backprop computes the head's
gradient exactly. **Prompting is what turns fine-tuning into a problem a zeroth-order method can solve.**

### 6.3 Calibration: MeZO stays closer to the pre-trained model

**Table 7.** Confidence and calibration on the 872 test sentences, seed 42 (`results/calibration_seed42.csv`).
ECE = expected calibration error over 10 confidence bins.

| Method | Accuracy | Mean confidence | Median confidence of errors | Errors with conf > 0.95 | ECE |
|---|---|---|---|---|---|
| Zero-shot | 83.6 | 0.84 | 0.69 | 8 / 143 | **0.033** |
| LP | 79.7 | 0.75 | 0.62 | 0 / 177 | 0.044 |
| FT | 92.5 | 0.995 | **1.00** | **59 / 65** | 0.073 |
| MeZO | 90.9 | 0.96 | 0.81 | 26 / 79 | 0.048 |

FT drives the training loss to 0 in about 50 steps (Fig. 3) and becomes certain about everything: 59 of its
65 errors are made with more than 95% confidence. MeZO also overfits the 32 training sentences (training loss
0.002 at 20k steps), but its predictions on new sentences stay noticeably more cautious. Its ECE is a third lower
than FT's, at 1.6 points lower accuracy. This is one data seed, so we read it as a hypothesis: the tiny,
noisy MeZO steps keep the model in the neighbourhood of the (well-calibrated) pre-trained model.

### 6.4 How good is one SPSA gradient estimate? (own extension, claim C4)

Using the exact gradient ∇L (backprop, fp32) on the seed-13 training batch, we compared 16 random
directions *z* (`results/zo_analysis/`).

![Figure 7. Left: relative error of the finite difference (ℓ⁺ − ℓ⁻)/2ε against the exact directional derivative zᵀ∇L. Right: cosine between the n-direction SPSA estimate and the true gradient.](../figures/fig7_zo_gradient_quality.png)

* **The scalar is accurate; the direction is not.** At the paper's ε = 10⁻³ the finite difference
  approximates the directional derivative zᵀ∇L with a median relative error of 0.29 (fp32) and 0.25 (fp16).
  The estimate ĝ = (zᵀ∇L) z, however, has a cosine of only **4.7 × 10⁻⁵** with the true gradient. Theory for
  a Gaussian *z* in *d* = 355,412,057 dimensions gives √(2/(πd)) = **4.2 × 10⁻⁵**. Its norm is about
  16,000× the true gradient's norm, close to √d ≈ 18,900 as Lemma 2 predicts for one direction
  (E‖ĝ‖² = (d + n − 1)/n · ‖∇L‖² with n = 1). So each MeZO step is
  almost orthogonal to the gradient, and progress comes only from averaging over thousands of steps.
* **Averaging n directions** raises the cosine like √(n/d) (right panel, measured vs dashed theory).
  Even n = 16 only reaches 2 × 10⁻⁴. This is why the paper prefers n = 1 and more steps.
* **ε and precision.** In fp32 the error falls steadily as ε shrinks (Taylor truncation error ∝ ε²
  dominates). In fp16 it bottoms out at ε ≈ 10⁻⁴ and explodes at 10⁻⁵ (median error 2.9). There, ℓ⁺ − ℓ⁻ is
  smaller than the fp16 rounding error of the loss. **The paper's ε = 10⁻³ is the safe choice when the
  forward pass runs in half precision**, which justifies our fp16-autocast speed-up (§4.2).

### 6.5 A fine-tuned model in 2 KB per 100 steps (own extension)

Because every perturbation is regenerated from a seed, a MeZO training run is fully described by the
pre-trained model plus a list of (seed, projected_grad) pairs. Our `trajectory.npz` for 20k steps is
195 KB, against 776 MB for an fp16 copy of the fine-tuned weights. Notebook §7 replays the
trajectory from the pre-trained weights and recovers the trained model **bit-for-bit** (float64 checksum
identical to the one logged during training). Notebook §8 uses the replayed model for live inference. This
has practical uses the paper only hints at: sharing many task-specific fine-tunes of one base model for
almost no storage, and auditing exactly what training did.

## 7. Limitations

* **Scale of the reproduction.** 20k instead of 100k MeZO steps, 2 instead of 5 data seeds for MeZO,
  and one hyper-parameter setting instead of a grid. Our MeZO std of 0.2 over two seeds understates the
  real seed-to-seed variation. The paper's std of 1.2 over five seeds shows that other k-shot samples can be
  1–2 points worse. Our MeZO and FT numbers should be read as "consistent with the paper", not as a
  more precise estimate.
* **One task, one model.** SST-2 is the *easiest* task in Table 18, the one with the strongest
  zero-shot prompt. The paper's MeZO–FT gap is much larger on SNLI (68.5 vs 77.5) and TREC (76.9 vs 85.0).
  We have not tested whether that larger gap reproduces, nor any OPT/LLM-scale result (13B–66B), which is the
  setting where MeZO's memory saving matters most.
* **Model selection with a 32-sentence dev set** is coarse: one sentence is 3.1 points. Both MeZO and FT
  selected early checkpoints. A larger dev set or selection on dev loss would change the reported
  numbers by up to about 1 point (Table 1, last row).
* **Two baselines do not match the paper** (zero-shot +4.6, LP +8.1). We showed that our zero-shot
  equals an independent published number (LM-BFF), and that the two implementation differences we could
  find in the official code do not explain the LP gap. The paper's LP remains unexplained.
* **fp16 autocast for MeZO** is our deviation. We justified it by measurement (§6.4) but did not run an
  fp32 MeZO training run to the end for comparison (smoke tests only).
* **Memory numbers** come from PyTorch's allocator counter (excluding the CUDA context) at batch 1 and
  400 tokens on a 16 GB T4, not from `nvidia-smi` on an 80 GB A100. Ratios are comparable; absolute values
  are not.
* **Error analysis** uses one data seed and keyword-based slices. Negation and contrast detection by regular
  expression misses implicit negation and contrast, and slice sizes (150–500) make per-slice differences
  of 1–3 points statistically weak.
* **Compute.** MeZO used about 12× the GPU time of FT for slightly lower accuracy here. MeZO saves memory,
  not time, at this scale.

## 8. Conclusion

We re-implemented MeZO from scratch: data sampling, prompt encoder, MLM-head classifier, the in-place
seed-based SPSA optimiser, FT/LP/zero-shot baselines and all analyses, about 1,650 lines of Python in 10 modules.
We reproduced its RoBERTa-large SST-2 result on a single pair of free 16 GB GPUs.

* **Claim C1 holds.** MeZO with forward passes only reaches **91.1%** (paper 90.5), against 91.6%
  for backprop FT (paper 91.9). It is far above zero-shot (83.6) and LP (84.1), and the gap to FT is not
  statistically significant on either seed.
* **Claim C2 holds sharply.** Without the prompt MeZO stays at the majority class (**50.0%**, paper 51.9).
  The prompt is what makes zeroth-order fine-tuning possible.
* **Claim C3 holds.** MeZO's peak memory equals inference for four models, and OPT-1.3B, which FT cannot
  fit on a 16 GB GPU, trains with MeZO in 2.7 GB.
* **Claim C4 (our measurement)**: one SPSA estimate has cosine 4.7 × 10⁻⁵ with the true gradient, matching
  theory. MeZO works *despite* nearly random individual steps, and ε = 10⁻³ is what makes it robust to fp16.

Beyond the paper we found that MeZO's predictions are better calibrated than FT's, that a whole MeZO
fine-tune can be stored as a 195 KB list of seeds and replayed exactly, and we documented two
discrepancies with the paper's baselines: one resolved by an independent published number, one still open.
With more compute, the next steps would be 100k steps on all 5 seeds and the paper's learning-rate grid,
the harder tasks (SNLI, TREC) where the paper's MeZO–FT gap is larger, and OPT-1.3B/2.7B with MeZO on the
same GPU that cannot fine-tune them with Adam.
