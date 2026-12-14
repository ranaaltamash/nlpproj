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
| MeZO steps | 100,000 | **20,000** | 100k steps × 2 seeds would take ≈ 8 T4-hours per seed in fp16 (≈ 16 in fp32), far above our 6-GPU-hour budget. The paper reports accuracy rising monotonically with steps → our MeZO number is expected to be a **lower bound** on what full training gives. |
| Data seeds | 5 (13, 21, 42, 87, 100) | **2 for MeZO** (13, 42); 5 for FT and LP | MeZO dominates cost. Means over 2 seeds are much noisier (paper std ≈ 1.2 for MeZO). |
| Hyper-parameter grid | best of lr ∈ {1e-7, 1e-6, 1e-5} (MeZO), {1e-5, 3e-5, 5e-5} × bs {2, 4, 8} (FT) | **one** setting each: the official scripts' defaults (MeZO lr 1e-6; FT lr 1e-5, bs 8) | Grid search multiplies cost by 3–9×. Using one setting can only make our numbers ≤ the paper's best-of-grid. |
| Precision | fp32 (RoBERTa experiments) | **MeZO forward passes in fp16 autocast** (weights, perturbations and updates stay fp32); FT and all evaluation in fp32 | 2.1× faster per MeZO step on a T4 (0.28 vs 0.6 s). Justified by our gradient-quality analysis (§6.4): at ε = 1e-3 the SPSA error is the same in fp16 and fp32. |
| Memory profiling | OPT-1.3B…66B on A100-80GB, `nvidia-smi` | OPT-125M/350M/1.3B + RoBERTa-large on T4-16GB, `torch.cuda.max_memory_allocated` | Our GPU is 5× smaller; the allocator counter excludes the CUDA context (~0.3–0.5 GB), so absolute numbers are slightly lower than `nvidia-smi` would show. |
| Prompt ablation | best of the Table-4 grid at 10k forward passes | one setting (lr 1e-6, ε 1e-3), 5k steps = 10k forward passes | budget; the "with prompt" number is read from the first 5k steps of the main run (MeZO is deterministic, so this is identical to a separate 5k-step run). |

### 4.3 Hardware and software
Kaggle notebook, **2 × NVIDIA Tesla T4 (16 GB, Turing, no bf16)**, Python 3.13, PyTorch 2.x (CUDA), transformers 5.x, datasets 4.x, scikit-learn. Exact versions are written into every `metrics.json → env`. The two GPUs run two independent job queues in parallel (one MeZO seed each); every experiment is a separate process, so GPU memory measurements and random-number streams are not shared.

### 4.4 Reproducibility controls
* `set_seed(seed)` seeds Python, NumPy and PyTorch (CPU + CUDA) at the start of every run; the data seed is also the training seed.
* MeZO's perturbation seeds come from `numpy.RandomState(seed)`; every step's `(seed, projected_grad)` is saved (`trajectory.npz`) and **replaying it reproduces the trained weights bit-for-bit** (verified by a float64 checksum, notebook §7).
* All raw outputs are kept: per-step loss (`history.csv`), every evaluation (`curve.csv`), all 872 test predictions with probabilities (`test_predictions.csv`), full logs.
* Leakage check: exact-string overlap between train/dev/test is computed and stored in every `metrics.json` (all zero).
