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
