# MeZO at small scale: fine-tuning a language model with forward passes only

A reproduction, on a 16 GB GPU, of **Malladi et al., *"Fine-Tuning Language Models with Just Forward Passes"*, NeurIPS 2023** ([arXiv:2305.17333](https://arxiv.org/abs/2305.17333), [official code](https://github.com/princeton-nlp/MeZO)). It adds two analyses that are not in the paper.

> **Claim tested.** A 355M-parameter language model (RoBERTa-large) can be fine-tuned with *zeroth-order* updates: two forward passes per step, no backpropagation, about the memory of inference. With only 16 labelled examples per class it gets close to ordinary Adam fine-tuning. Target: the paper's **Table 18, SST-2, k = 16**.

<!-- RESULTS -->

## Repository layout

```
├── README.md                     ← this file
├── notebooks/reproduction.ipynb  ← executed Kaggle notebook (all outputs kept)
├── src/mezo_repro/               ← the implementation (written from scratch)
│   ├── data.py         SST-2 loading, LM-BFF k-shot sampling, prompt template, tokenisation, padding
│   ├── model.py        PromptMLMClassifier (prompt + MLM head) and CLSHeadClassifier (ablation)
│   ├── mezo.py         MeZO optimiser (Algorithm 1) + bit-exact trajectory replay
│   ├── train.py        evaluation, FT (Adam) loop, MeZO loop, linear probing, best-dev selection
│   ├── run.py          CLI: one experiment → results/runs/<tag>/
│   ├── memory.py       peak-GPU-memory profiler (paper Fig. 3)
│   ├── zo_analysis.py  own extension: SPSA estimate vs true gradient
│   ├── analysis.py     summary tables, all figures, error analysis (CPU only)
│   └── demo.py         inference on new sentences (zero-shot / MeZO / FT)
├── tools/build_notebook.py       ← generates the Kaggle notebook from src/ (%%writefile cells)
├── kaggle/{smoke,main}/          ← generated notebooks + kernel-metadata.json actually pushed to Kaggle
├── results/                      ← raw outputs: metrics.json, curves, per-step history, predictions, logs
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
python tools/build_notebook.py --mezo-steps 20000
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
python -m mezo_repro.run --method mezo --seed 13 --steps 20000 --lr 1e-6 --eps 1e-3 --bs 64 --eval-every 1000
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
- No credentials, model weights or datasets are committed (see `.gitignore`).
