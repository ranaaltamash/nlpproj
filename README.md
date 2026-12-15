# MeZO at small scale: fine-tuning a language model with forward passes only

A reproduction, on a 16 GB GPU, of **Malladi et al., *"Fine-Tuning Language Models with Just Forward Passes"*, NeurIPS 2023** ([arXiv:2305.17333](https://arxiv.org/abs/2305.17333), [official code](https://github.com/princeton-nlp/MeZO)). It adds two analyses that are not in the paper.

> **Claim tested.** A 355M-parameter language model (RoBERTa-large) can be fine-tuned with *zeroth-order* updates: two forward passes per step, no backpropagation, about the memory of inference. With only 16 labelled examples per class it gets close to ordinary Adam fine-tuning. Target: the paper's **Table 18, SST-2, k = 16**.

## Results at a glance

RoBERTa-large, SST-2, 16 examples per class; test = the 872 sentences of the SST-2 validation set. Full table:
`results/summary_table.csv`. Figures: `figures/`.

| Method | Ours | Paper (Table 18 / 5) |
|---|---|---|
| Zero-shot (prompt only) | 83.6 | 79.0 |
| Linear probing (5 seeds) | 84.1 ± 2.9 | 76.0 ± 2.8 |
| Fine-tuning, backprop + Adam (5 seeds) | 91.6 ± 1.7 | 91.9 ± 1.8 |
| **MeZO, forward passes only (2 seeds, 20k steps)** | **91.1 ± 0.2** | **90.5 ± 1.2** |
| MeZO without the prompt (5k steps) | 50.0 ± 1.3 | 51.9 ± 2.9 |

| Peak GPU memory (batch 1, 400 tokens) | Inference | MeZO | FT (Adam) |
|---|---|---|---|
| RoBERTa-large (355M) | 0.75 GB | 0.77 GB | 3.88 GB |
| OPT-1.3B | 2.74 GB | 2.74 GB | out of memory on a 16 GB T4 |

* **The paper's main claim reproduces.** MeZO is within the paper's error bar and 0.5–1.6 points below FT on the
  same seeds, which is not significant (exact McNemar p = 0.16 and 0.10). It is far above zero-shot and linear probing.
* **The prompt is essential.** Without it MeZO predicts one class for every sentence.
* **Memory is the same as inference.** A 1.3B model that Adam cannot fit on the GPU trains with MeZO in 2.7 GB.
* **Beyond the paper:**
  * one SPSA estimate has cosine 4.7 × 10⁻⁵ with the true gradient (theory: 4.2 × 10⁻⁵);
  * ε = 10⁻³ keeps it accurate in fp16;
  * MeZO is better calibrated than FT (ECE 0.048 vs 0.073);
  * a MeZO fine-tune is 195 KB of seeds and can be replayed bit-exactly.
* **Discrepancies, investigated:**
  * Our zero-shot equals LM-BFF's published 83.6, so our prompt is right.
  * The paper's linear-probing number is not reproduced by either design choice of the official code (`lp_variants.py`).

All numbers come from `results/`. The executed notebook is `notebooks/reproduction.ipynb`, and the explanation is
in `report/report.pdf`.

## Rubric map: where each criterion is addressed

| Criterion | Where |
|---|---|
| A1 problem & motivation | report §1, §3.1; viva §1 |
| A2 methodology & contribution | report §3.2–3.3; notebook §1.3 (`mezo.py`) |
| A3 NLP concepts & maths | report §2 (BPE, embeddings, attention, MLM, prompting, CE, backprop/Adam, SPSA + Lemma 2); viva §2 |
| A4 architecture | report §2.4–2.6; notebook §3 (tensor shapes at every stage) |
| A5 limitations | report §3.4, §7; viva §7 |
| B1 data loading & preprocessing | `data.py`; notebook §2 (live walk-through) |
| B2 model implementation | `model.py`, `mezo.py`; notebook §1.2–1.3, §3 |
| B3 code structure | `src/mezo_repro/` (10 modules); notebook generated from them by `tools/build_notebook.py` |
| B4 training pipeline | `train.py`, `run.py`; notebook §4 (2-GPU job queues, logs) |
| B5 loss & metrics | `train.py: evaluate` (accuracy, macro-F1, P/R/F1, confusion), `analysis.py` (McNemar, bootstrap CI, ECE) |
| B6 modification, debugging, ownership | `docs/progress_log.md`; `zo_analysis.py`, `lp_variants.py`, trajectory replay (notebook §7); report §5.5 |
| C live demo | `notebooks/live_demo.ipynb` (CPU with the attached run output, or GPU rebuild without it; unseen sentences); script in viva §5 |
| D1–D2 metric interpretation, comparison with paper | report §5.1–5.2, §5.5 |
| D3 visualisation | `figures/` (8 figures, labelled axes) |
| D4 error analysis | report §6.1 (slices and real misclassified sentences), §6.3 (calibration) |
| D5 reproducibility | report §4.4, §5.6; `results/run1_kaggle_v1/` (second full run) |
| E contribution & communication | viva §6; `docs/progress_log.md` |


## Workflow

```
 SST-2 (HF hub)        RoBERTa-large (HF hub)
      │                        │
 data.py: k-shot sample (seed) │
   → template "<s> … It was <mask> . </s>"
   → BPE ids, mask_pos, padding│
      │                        ▼
      └──────────► model.py: encoder → h[<mask>] → MLM head → logits(" terrible", " great")
                               │
        ┌──────────────┬───────┴───────┬───────────────┐
    zero-shot        LP (frozen      FT (backprop     MeZO (2 forward passes,
    (no training)    features +      + Adam)          seed-regenerated z)
                     log. reg.)                       ← mezo.py
        └──────────────┴───────┬───────┴───────────────┘
                     train.py / run.py → results/runs/<method>_seed<s>/
                       metrics.json · curve.csv · history.csv · test_predictions.csv · trajectory.npz
                               │
             analysis.py → results/*.csv (tables, significance, calibration, error slices)
                         → figures/fig1…fig8
             memory.py, zo_analysis.py, lp_variants.py → extra studies
             demo.py → inference on new sentences
```

## Repository layout

```
├── README.md                     ← this file
├── notebooks/reproduction.ipynb  ← executed Kaggle notebook (all outputs kept)
├── notebooks/live_demo.ipynb     ← viva demo: inference with the trained models, CPU only
├── src/mezo_repro/               ← the implementation (written from scratch)
│   ├── data.py         SST-2 loading, LM-BFF k-shot sampling, prompt template, tokenisation, padding
│   ├── model.py        PromptMLMClassifier (prompt + MLM head) and CLSHeadClassifier (ablation)
│   ├── mezo.py         MeZO optimiser (Algorithm 1) + bit-exact trajectory replay
│   ├── train.py        evaluation, FT (Adam) loop, MeZO loop, linear probing, best-dev selection
│   ├── run.py          CLI: one experiment → results/runs/<tag>/
│   ├── memory.py       peak-GPU-memory profiler (paper Fig. 3)
│   ├── zo_analysis.py  own extension: SPSA estimate vs true gradient
│   ├── analysis.py     summary tables, all figures, error analysis (CPU only)
│   ├── demo.py         inference on new sentences (zero-shot / MeZO / FT)
│   └── lp_variants.py  debugging study: why the paper's linear probe is lower than ours
├── tools/build_notebook.py       ← generates the Kaggle notebook from src/ (%%writefile cells)
├── tools/build_demo_notebook.py  ← generates the live-demo notebook
├── tools/assemble_docs.py, build_report_pdf.sh  ← report.md / viva_guide.md from drafts; report.pdf via pandoc + Chromium
├── kaggle/{smoke,main,demo}/     ← generated notebooks + kernel-metadata.json actually pushed to Kaggle
├── results/                      ← raw outputs of the final run: metrics.json, curves, per-step history, predictions, logs
│   └── run1_kaggle_v1/           ← an earlier complete run, kept for the run-to-run reproducibility check
├── figures/                      ← all plots (PNG)
├── report/report.md, report.pdf  ← written report
├── viva/viva_guide.md            ← viva preparation
└── docs/
    ├── paper_selection.md        ← 3 candidate papers compared, and why MeZO
    └── progress_log.md           ← what was done, problems hit, fixes
```

## How to run

### On Kaggle (what produced the results)
```bash
pip install kaggle nbformat
```
```bash
python tools/build_notebook.py --mezo-steps 20000 --mezo-amp
```
```bash
kaggle kernels push -p kaggle/main --accelerator NvidiaTeslaT4
```
```bash
kaggle kernels status <your-username>/mezo-reproduction-sst2
```
```bash
kaggle kernels output <your-username>/mezo-reproduction-sst2 -p kaggle_output
```
Change `KAGGLE_USER` in `tools/build_notebook.py` to your own username first. You can also upload `notebooks/reproduction.ipynb` in the Kaggle UI (Settings → Accelerator → GPU T4 ×2, Internet on) and click *Run all*. `python tools/build_notebook.py --smoke` builds a version that runs a few steps of everything, for catching bugs cheaply.

### The live demo (`notebooks/live_demo.ipynb`)
On Kaggle, attach the reproduction kernel's output (*Add Input → Your Work → Notebooks → mezo-reproduction-sst2*)
and turn Internet on: the saved weights then load on a CPU in about a minute. Without that input (Colab, a laptop,
another account) the notebook clones this repository instead. On a GPU it rebuilds MeZO exactly from
`trajectory.npz` and retrains FT (about 16 min on a T4); on a CPU it shows only the zero-shot model.

### Locally (any CUDA GPU ≥ 16 GB; CPU works for zero-shot and the demo)
```bash
pip install torch transformers datasets scikit-learn pandas matplotlib
```
```bash
export PYTHONPATH=src
```
```bash
python -m mezo_repro.run --method zeroshot --seed 13
```
```bash
python -m mezo_repro.run --method ft --seed 13 --steps 1000 --lr 1e-5 --bs 8 --eval-every 100
```
```bash
python -m mezo_repro.run --method mezo --seed 13 --steps 20000 --lr 1e-6 --eps 1e-3 --bs 64 --eval-every 1000 --amp
```
```bash
python -m mezo_repro.analysis
```
```bash
python -m mezo_repro.demo --mode zeroshot "Not the best film of the year, but I did not regret buying a ticket."
```
`python -m mezo_repro.analysis` rebuilds every table and figure from `results/` without a GPU.

## Reproducibility
- Data seeds 13 and 42 (from the paper's set {13, 21, 42, 87, 100}). Each seed fixes the k-shot sample, the batch order, the head initialisation and the MeZO perturbation seeds (`numpy.RandomState(seed)`).
- All hyper-parameters are in `metrics.json → config` for every run. Library and GPU versions are under `env`.
- MeZO trajectories (`results/runs/mezo_seed*/trajectory.npz`) rebuild the trained models exactly; see the notebook §7.
- The full notebook was run twice on Kaggle in fresh sessions (`results/run1_kaggle_v1/` and `results/`): all test predictions are byte-identical and every table matches to the last digit (report §5.6).
- No credentials, model weights or datasets are committed (see `.gitignore`).
