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
