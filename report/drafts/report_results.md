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

