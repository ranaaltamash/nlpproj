"""Builds the Kaggle notebook(s) from the source files in src/mezo_repro/.

    python tools/build_notebook.py            -> kaggle/main/reproduction.ipynb  (+ kernel-metadata.json)
    python tools/build_notebook.py --smoke    -> kaggle/smoke/reproduction-smoke.ipynb

The notebook embeds every module with %%writefile, so (a) it runs top-to-bottom on Kaggle with no
extra upload, and (b) the code shown in the notebook is byte-identical to the code in the repo.
"""
from __future__ import annotations

import argparse
import json
import os

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src", "mezo_repro")
KAGGLE_USER = "altamashmuhammad"


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s):
    return nbf.v4.new_code_cell(s.strip("\n"))


def writefile(module):
    src = open(os.path.join(SRC, module)).read()
    return code(f"%%writefile src/mezo_repro/{module}\n{src}")


def build(smoke: bool, mezo_steps: int, mezo_amp: bool):
    cells = []
    cells.append(md(f"""
# Reproducing **MeZO**: *Fine-Tuning Language Models with Just Forward Passes*
**Malladi, Gao, Nichani, Damian, Lee, Chen, Arora — NeurIPS 2023** · [arXiv:2305.17333](https://arxiv.org/abs/2305.17333) · official code: [princeton-nlp/MeZO](https://github.com/princeton-nlp/MeZO)

{"> ⚠️ **SMOKE-TEST VERSION**: a few steps of everything, to catch bugs cheaply. Numbers below are NOT results." if smoke else ""}

**The claim.** A language model can be fine-tuned with *only forward passes*, using the same GPU memory
as inference, and still get close to normal backprop fine-tuning. Our target is the paper's Table 18
(RoBERTa-large, SST-2, 16 examples per class): zero-shot **79.0**, linear probing **76.0**, MeZO **90.5**,
fine-tuning with Adam **91.9**.

**What this notebook does (top to bottom):**

| § | Step | Rubric link |
|---|------|-------------|
| 0 | Configuration and environment check | B6, C1 |
| 1 | The code, one module per cell (`%%writefile`), each with the NLP concept behind it | B1–B5 |
| 2 | Looking inside the data pipeline: raw text → prompt → tokens → ids → padded batch | B1, C2 |
| 3 | One forward pass with tensor shapes; what the MLM head predicts at `<mask>` | A4, B2 |
| 4 | Launch all experiments on the two T4 GPUs (zero-shot, LP, FT, MeZO, prompt ablation, memory, gradient-quality analysis) | B4, D5 |
| 5 | Results table against the paper, plus figures | D1–D3 |
| 6 | Error analysis on real misclassified sentences | D4 |
| 7 | Rebuilding the MeZO model from its 2-numbers-per-step trajectory (bit-exact check) | own extension |
| 8 | **Live inference on new, unseen sentences** | C3–C5 |

Hardware: Kaggle **2× NVIDIA T4 (16 GB)**. Every number printed here comes from this run.
"""))

    # ------------------------------------------------------------------ 0. config
    cells.append(md("""
## 0. Configuration

All hyper-parameters are in one place. MeZO and FT values are the paper's (App. E.3, Table 15, and the
official `mezo.sh` / `finetune.sh` defaults). **The one deliberate change is the number of MeZO steps**
(paper: 100k). Kaggle's weekly GPU quota and our 6 GPU-hour budget allow far fewer. The paper notes
that MeZO accuracy keeps rising with steps, so a shorter run should land *below* the paper's number,
not above it.
"""))
    cells.append(code(f"""
SMOKE = {smoke}            # True = tiny run (a few steps) to catch bugs before spending GPU hours

import os, sys, json, time, subprocess, threading
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath(".")
os.chdir(WORK)
os.makedirs("src/mezo_repro", exist_ok=True)
os.makedirs("results/logs", exist_ok=True)
os.makedirs("figures", exist_ok=True)

MODEL      = "roberta-large"          # 355M parameters, 24 layers, hidden 1024, 16 heads
K          = 16                       # examples per class (train) and per class (dev)
SEEDS_MAIN = [13, 42]                 # data seeds used for every method (paper: 13,21,42,87,100)
SEEDS_EXTRA= [21, 87, 100]            # cheap methods (FT, LP) also run on the other 3 paper seeds

# MeZO (paper Table 15 / mezo.sh): batch 64, lr 1e-6, eps 1e-3, constant LR, no weight decay
MEZO = dict(steps={mezo_steps}, lr=1e-6, eps=1e-3, bs=64, eval_every=1000, amp={mezo_amp})
# FT with Adam (Table 15 / finetune.sh): batch 8, lr 1e-5, linear decay, 1,000 steps
FT   = dict(steps=1000, lr=1e-5, bs=8, eval_every=100)
# Prompt ablation (paper App. A.1 / Table 5): 10k forward passes = 5k MeZO steps
ABL  = dict(steps=5000, eval_every=500)

if SMOKE:
    MEZO.update(steps=100, eval_every=50); FT.update(steps=20, eval_every=10); ABL.update(steps=20, eval_every=10)
    SEEDS_EXTRA = []
MAX_TEST = 128 if SMOKE else 0        # 0 = full SST-2 validation set (872) used as test set
print(json.dumps(dict(MEZO=MEZO, FT=FT, ABL=ABL, SEEDS_MAIN=SEEDS_MAIN, SEEDS_EXTRA=SEEDS_EXTRA), indent=1))
"""))
    cells.append(code("""
import torch, transformers, datasets, sklearn, numpy as np, pandas as pd
print("python", sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__,
      "| datasets", datasets.__version__)
N_GPU = torch.cuda.device_count()
for i in range(N_GPU):
    p = torch.cuda.get_device_properties(i)
    print(f"GPU {i}: {p.name}, {p.total_memory/2**30:.1f} GB")
assert N_GPU >= 1, "This notebook needs a GPU (Kaggle: Settings -> Accelerator -> GPU T4 x2)"
"""))

    cells.append(code("""
# Optional: reuse finished experiment outputs attached as a Kaggle input (see README, "re-running for presentation").
# With no input attached, REUSED is False and every experiment below is trained from scratch.
import glob, shutil
REUSED = False
_prev = sorted(glob.glob("/kaggle/input/*/results/runs/*/metrics.json"))
if _prev and not SMOKE:
    src_results = _prev[0].split("/results/runs/")[0] + "/results"
    shutil.copytree(src_results, "results", dirs_exist_ok=True)
    REUSED = True
print("reusing earlier experiment outputs:", REUSED, f"({len(_prev)} runs)" if REUSED else "")
"""))
    # ------------------------------------------------------------------ 1. code
    cells.append(md("""
## 1. The implementation, module by module

Everything is written from scratch in about 700 lines. It is **not** a copy of the official repo, which is
built on a heavily modified HuggingFace `Trainer`. I took four things from the paper and the official code:
the prompt and label words, the k-shot sampling procedure, the hyper-parameters, and the structure of
Algorithm 1. The HuggingFace libraries supply the pre-trained weights, the tokenizer, and the dataset.

### 1.1 `data.py`: few-shot data, prompts, tokenisation

* **Dataset.** SST-2 (Stanford Sentiment Treebank, binary) from GLUE. The real test labels are hidden,
  so, as in the paper, the **872-sentence validation set is our test set**.
* **k-shot sampling.** Shuffle the 67,349 training sentences with the data seed. Take the first 16 of
  each class as *train* and the next 16 of each class as *dev* (used only to choose the checkpoint).
  This is LM-BFF's procedure, which the paper reuses. Train, dev and test do not overlap; we check this.
* **Prompt (template + verbaliser).** Each sentence `x` becomes `<s> x It was <mask> . </s>`. The
  classes are mapped to the words **" terrible"** and **" great"**. Classification becomes the masked-LM
  pre-training task, *fill in the blank*, so the pre-trained prediction head is reused and zero-shot
  prediction is possible.
* **Tokenisation.** RoBERTa uses **byte-level BPE** (50,265 sub-word types). `Ġ` marks "preceded by a
  space": `" great"` is the single token `Ġgreat` (id 372). The sentence is truncated, never the template.
* **Padding.** Each batch is padded to its longest sequence, and the `attention_mask` (1 = real token,
  0 = padding) stops attention from looking at pads.
"""))
    cells.append(writefile("__init__.py"))
    cells.append(writefile("data.py"))
    cells.append(md("""
### 1.2 `model.py`: a classifier that is really a language model

`PromptMLMClassifier` runs RoBERTa-large's 24 Transformer encoder layers (multi-head self-attention plus
feed-forward, each wrapped in a residual connection and LayerNorm). It takes the final hidden vector **at the
`<mask>` position** and passes it through the *pre-trained* MLM head to get a score for every one of the 50,265
vocabulary words. It then keeps only the two label words:

$$ p(y \\mid x) = \\operatorname{softmax}_{y}\\big( w_{v(y)}^{\\top}\\, f(h_{\\text{[mask]}}) + b_{v(y)} \\big), \\quad v(0)=\\text{" terrible"},\\ v(1)=\\text{" great"} $$

Training minimises the **cross-entropy** over these two classes, $\\mathcal L = -\\frac1B\\sum_i \\log p(y_i\\mid x_i)$.
No new parameters are added. The `CLSHeadClassifier` (used only for the "no prompt" ablation) instead
puts a **randomly initialised** linear layer on the `<s>` vector. This is the standard BERT-style set-up.
"""))
    cells.append(writefile("model.py"))
    cells.append(md("""
### 1.3 `mezo.py`: the paper's contribution (Algorithm 1)

Backpropagation computes the exact gradient but must store every layer's activations, plus Adam's two
moment tensors for each parameter. MeZO replaces this with a **zeroth-order** (function-values-only) estimate (SPSA):

$$ \\underbrace{\\frac{\\mathcal L(\\theta+\\epsilon z)-\\mathcal L(\\theta-\\epsilon z)}{2\\epsilon}}_{\\texttt{projected\\_grad (a scalar)}} \\approx z^{\\top}\\nabla\\mathcal L(\\theta),\\qquad
\\hat g = \\texttt{projected\\_grad}\\cdot z,\\qquad \\theta \\leftarrow \\theta-\\eta\\,\\hat g,\\qquad z\\sim\\mathcal N(0,I_d) $$

**The memory trick.** `z` has 355M entries, as many as the model, and is **never stored**. Each step draws
one integer `seed` and calls `torch.manual_seed(seed)` before each of the 4 passes over the parameters:
perturb +ε, perturb −2ε, restore +ε, update. This regenerates exactly the same `z` every time.
Peak memory is therefore about the memory of inference.

Two details that matter:
* **dropout is off** (`model.eval()`) during MeZO. Both losses must come from the *same* function on the
  *same* batch, otherwise their difference measures noise rather than slope.
* each step is fully described by `(seed, projected_grad)`. We save this **trajectory** and use it in §7 to
  rebuild the fine-tuned model from a file of a few hundred KB.
"""))
    cells.append(writefile("mezo.py"))
    cells.append(md("""
### 1.4 `train.py`: evaluation, FT loop, MeZO loop, linear probing

* **Metric: accuracy**, as in the paper (SST-2 is balanced: 428 negative / 444 positive). We also log macro-F1.
* **Model selection** (paper App. E.3): evaluate on the 32-example k-shot **dev** set every 1/10 of
  training (MeZO: every 1,000 steps). Report **test** accuracy at the best-dev checkpoint. The test set
  is never used to choose anything.
* **FT**: AdamW (β=(0.9, 0.999), no weight decay), lr 1e-5 with linear decay to 0, batch 8, 1,000 steps
  (= 250 epochs over 32 examples), gradient clipping at 1.0, dropout on.
* **MeZO**: constant lr 1e-6, ε = 1e-3, batch 64. Since k=16 gives only 32 examples, every step uses the full training set.
* **LP**: logistic regression on the frozen 1024-d `<mask>` vector. Paper: "linear probing".
"""))
    cells.append(writefile("train.py"))
    cells.append(md("""
### 1.5 `run.py` (one experiment → `results/runs/<tag>/`), `memory.py` (paper Fig. 3), `zo_analysis.py` (own extension), `analysis.py` (tables/figures), `demo.py` (inference), `lp_variants.py` (debugging the LP gap)
"""))
    for m in ("run.py", "memory.py", "zo_analysis.py", "analysis.py", "demo.py", "lp_variants.py"):
        cells.append(writefile(m))
    cells.append(code("""
sys.path.insert(0, os.path.join(WORK, "src"))
import importlib, mezo_repro
from mezo_repro import data as D, model as M, mezo as Z, train as T, analysis as A, demo as DEMO
print("package ok:", mezo_repro.__version__)
"""))

    # ------------------------------------------------------------------ 2. data walk-through
    cells.append(md("""
## 2. Inside the data pipeline (live demonstration of preprocessing)

The next cell downloads SST-2 and RoBERTa-large. It also caches them before the parallel jobs start, so the jobs do not race to download. It then follows one sentence through every step.
"""))
    cells.append(code("""
from transformers import AutoTokenizer
train_all, test_all = D.load_sst2()
print(f"SST-2 train: {len(train_all):,} sentences | validation (our test): {len(test_all)} sentences")
print("label balance in test:", pd.Series([e.label for e in test_all]).value_counts().rename(D.LABEL_NAMES).to_dict())

tr, dv = D.kshot_split(train_all, K, seed=42)
print(f"k-shot split (seed 42): train {len(tr)} | dev {len(dv)} | overlaps:", D.check_leakage(tr, dv, test_all))
display(pd.DataFrame([dict(split="train", idx=e.idx, label=D.LABEL_NAMES[e.label], sentence=e.sentence) for e in tr[:4]] +
                     [dict(split="dev",   idx=e.idx, label=D.LABEL_NAMES[e.label], sentence=e.sentence) for e in dv[:2]]))

tok = AutoTokenizer.from_pretrained(MODEL)
enc = D.PromptEncoder(tok, prompt=True)
ex = test_all[0]
f = enc.encode(ex.sentence)
print("\\nraw sentence :", repr(ex.sentence), "-> label", D.LABEL_NAMES[ex.label])
print("prompted text:", repr(tok.decode(f["input_ids"])))
toks = tok.convert_ids_to_tokens(f["input_ids"])
display(pd.DataFrame({"position": range(len(toks)), "token": toks, "id": f["input_ids"]}).set_index("position").T)
print("mask position:", f["mask_pos"], "| label words:", dict(zip(tok.convert_ids_to_tokens(enc.label_word_ids), enc.label_word_ids)))
print("no-prompt version:", tok.convert_ids_to_tokens(D.PromptEncoder(tok, prompt=False).encode(ex.sentence)["input_ids"]))

batch = D.collate(enc.encode_examples(test_all[:4]), tok.pad_token_id)
print("\\npadded batch of 4:", {k: tuple(v.shape) for k, v in batch.items()})
print("attention_mask:\\n", batch["attention_mask"])
lens = [len(enc.encode(e.sentence)["input_ids"]) for e in test_all]
print(f"test sequence length (tokens incl. template): mean {np.mean(lens):.1f}, max {max(lens)} (limit 128 -> no truncation)")
"""))

    # ------------------------------------------------------------------ 3. forward pass
    cells.append(md("""
## 3. One forward pass: shapes, and what the pre-trained model "thinks" at `<mask>`
"""))
    cells.append(code("""
dev0 = torch.device("cuda:0")
model = M.PromptMLMClassifier(MODEL, enc.label_word_ids).to(dev0).eval()
print(f"trainable parameters: {M.count_parameters(model)/1e6:.1f}M")
b = {k: v.to(dev0) for k, v in batch.items()}
with torch.no_grad():
    hidden = model.mlm.base_model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).last_hidden_state
    h_mask = hidden[torch.arange(4, device=dev0), b["mask_pos"]]
    vocab_logits = model.mlm.lm_head(h_mask)
    class_logits = vocab_logits[:, model.label_word_ids]
for name, t in [("input_ids", b["input_ids"]), ("hidden states", hidden), ("h at <mask>", h_mask),
                ("vocab logits", vocab_logits), ("class logits", class_logits)]:
    print(f"{name:14s} {tuple(t.shape)}")
probs = class_logits.softmax(-1).cpu()
for i in range(4):
    top = [tok.decode([t]).strip() for t in vocab_logits[i].topk(5).indices.tolist()]
    print(f"\\n{test_all[i].sentence[:70]!r}\\n  gold={D.LABEL_NAMES[test_all[i].label]:8s} P(terrible)={probs[i,0]:.3f} "
          f"P(great)={probs[i,1]:.3f} | top-5 words at <mask>: {top}")
del model, hidden, vocab_logits; torch.cuda.empty_cache()
"""))

    # ------------------------------------------------------------------ 4. experiments
    cells.append(md(f"""
## 4. Run the experiments (both GPUs in parallel)

Each experiment runs as a separate process (`python -m mezo_repro.run ...`) with its own log in `results/logs/`.
GPU 0 and GPU 1 each work through a queue:

| GPU 0 | GPU 1 |
|---|---|
| gradient-quality analysis (own extension) | memory profiling (paper Fig. 3); it runs first, while the GPU is otherwise empty |
| **MeZO, seed 13** ({mezo_steps:,} steps) | **MeZO, seed 42** ({mezo_steps:,} steps; best weights saved for the demo) |
| MeZO *without prompt*, seed 13 (5k steps) | MeZO *without prompt*, seed 42 (5k steps) |
| zero-shot, LP, FT for seed 13 and the extra seeds | zero-shot, LP, FT for seed 42 (FT weights saved for the demo) |

**Seeds.** Each data seed fixes the k-shot sample, the batch order, the classifier-head initialisation
(ablation), and the MeZO perturbation seeds. Python, NumPy and torch are all seeded.
"""))
    cells.append(code("""
PY = sys.executable
def run_cmd(method, seed, *extra):
    return [PY, "-m", "mezo_repro.run", "--method", method, "--seed", str(seed), "--model", MODEL, "--k", str(K),
            "--max-test", str(MAX_TEST), *map(str, extra)]
def mezo_cmd(seed, steps, eval_every, prompt=True, save=False):
    c = run_cmd("mezo", seed, "--steps", steps, "--lr", MEZO["lr"], "--eps", MEZO["eps"], "--bs", MEZO["bs"],
                "--eval-every", eval_every, "--log-every", 50 if SMOKE else 500)
    if MEZO["amp"]: c.append("--amp")
    if not prompt: c.append("--no-prompt")
    if save: c.append("--save-best")
    return c
def ft_cmd(seed, save=False):
    c = run_cmd("ft", seed, "--steps", FT["steps"], "--lr", FT["lr"], "--bs", FT["bs"], "--eval-every", FT["eval_every"])
    return c + (["--save-best"] if save else [])

mem_models = ["facebook/opt-125m"] if SMOKE else ["facebook/opt-125m", "facebook/opt-350m", "roberta-large", "facebook/opt-1.3b"]
mem_cmd = [PY, "-c", "from mezo_repro.memory import profile_all; profile_all(%r, ['inference','mezo','ft'])" % (mem_models,)]
zo_cmd  = [PY, "-m", "mezo_repro.zo_analysis", "--n-dirs", "3" if SMOKE else "16", "--seed", "13"]
lpv_cmd = [PY, "-m", "mezo_repro.lp_variants"] + (["--seeds", "13"] if SMOKE else [])

s0, s1 = SEEDS_MAIN
QUEUES = {
  0: [("zo_analysis", zo_cmd),
      (f"mezo_seed{s0}", mezo_cmd(s0, MEZO["steps"], MEZO["eval_every"])),
      (f"mezo-noprompt_seed{s0}", mezo_cmd(s0, ABL["steps"], ABL["eval_every"], prompt=False)),
      (f"zeroshot_seed{s0}", run_cmd("zeroshot", s0)), (f"lp_seed{s0}", run_cmd("lp", s0)), (f"ft_seed{s0}", ft_cmd(s0))]
     + [(f"lp_seed{s}", run_cmd("lp", s)) for s in SEEDS_EXTRA] + [(f"ft_seed{s}", ft_cmd(s)) for s in SEEDS_EXTRA[:2]],
  1: [("memory_profile", mem_cmd),
      (f"mezo_seed{s1}", mezo_cmd(s1, MEZO["steps"], MEZO["eval_every"], save=True)),
      (f"mezo-noprompt_seed{s1}", mezo_cmd(s1, ABL["steps"], ABL["eval_every"], prompt=False)),
      (f"zeroshot_seed{s1}", run_cmd("zeroshot", s1)), (f"lp_seed{s1}", run_cmd("lp", s1)), (f"ft_seed{s1}", ft_cmd(s1, save=True))]
     + [(f"ft_seed{s}", ft_cmd(s)) for s in SEEDS_EXTRA[2:]] + [("lp_variants", lpv_cmd)],
}
if SMOKE:       # timing probe: the same MeZO run with fp16 autocast, written outside results/runs
    QUEUES[0].append(("timing_mezo_amp", mezo_cmd(s0, MEZO["steps"], MEZO["eval_every"]) + ["--amp", "--out-dir", "results/timing"]))
if N_GPU < 2:   # fall back to one GPU: run both queues one after the other
    QUEUES = {0: QUEUES[0] + QUEUES[1]}
for g, q in QUEUES.items():
    print(f"GPU {g}: " + " -> ".join(n for n, _ in q))
"""))
    cells.append(code("""
STATUS = {}
ENV = dict(os.environ, PYTHONPATH=os.path.join(WORK, "src"), TOKENIZERS_PARALLELISM="false",
           HF_HUB_DISABLE_PROGRESS_BARS="1", TRANSFORMERS_VERBOSITY="error", PYTHONUNBUFFERED="1")

def done_marker(name):
    return {"zo_analysis": "results/zo_analysis/summary.json",
            "memory_profile": "results/memory/memory_profile.csv",
            "lp_variants": "results/lp_variants/lp_variants.csv"}.get(name, f"results/runs/{name}/metrics.json")

def worker(gpu, jobs):
    for name, cmd in jobs:
        if REUSED and os.path.exists(done_marker(name)):
            STATUS[name] = ("reused from earlier run", gpu, 0.0)
            continue
        STATUS[name] = ("running", gpu, time.time())
        with open(f"results/logs/{name}.log", "w") as fh:
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=dict(ENV, CUDA_VISIBLE_DEVICES=str(gpu)), cwd=WORK)
        STATUS[name] = ("ok" if rc == 0 else f"FAILED rc={rc}", gpu, time.time() - STATUS[name][2])

def last_line(name):
    try:
        lines = [l for l in open(f"results/logs/{name}.log").read().splitlines() if l.strip()]
        return lines[-1][:150] if lines else ""
    except FileNotFoundError:
        return ""

t_start = time.time()
threads = [threading.Thread(target=worker, args=(g, q)) for g, q in QUEUES.items()]
for t in threads: t.start()
REPORT_EVERY = 60 if SMOKE else 900
next_report = time.time() + REPORT_EVERY
while any(t.is_alive() for t in threads):
    time.sleep(5)
    if time.time() >= next_report:
        next_report += REPORT_EVERY
        print(f"--- {(time.time()-t_start)/60:.0f} min ---")
        for n, (s, g, _) in STATUS.items():
            if s == "running": print(f"  [GPU{g}] {n}: {last_line(n)}")
print(f"all jobs finished in {(time.time()-t_start)/60:.1f} min")
display(pd.DataFrame([dict(job=n, status=s, gpu=g, minutes=round(d/60, 1)) for n, (s, g, d) in STATUS.items()]))
failed = [n for n, (s, _, _) in STATUS.items() if s != "ok"]
for n in failed:
    print(f"===== {n} (tail of log) =====")
    print("\\n".join(open(f"results/logs/{n}.log").read().splitlines()[-25:]))
"""))
    cells.append(code("""
# compact view of the logs of the main runs (evaluation lines only)
for n in [f"mezo_seed{s}" for s in SEEDS_MAIN] + [f"ft_seed{SEEDS_MAIN[1]}"]:
    lines = [l for l in open(f"results/logs/{n}.log").read().splitlines() if "dev " in l or l.startswith("[done]") or l.startswith("[data]")]
    print(f"===== {n} =====\\n" + "\\n".join(lines[-14:]))
"""))

    # ------------------------------------------------------------------ 5. results
    cells.append(md("""
## 5. Results against the paper

`analysis.run_all()` reads only the raw files in `results/`. It writes `results/summary_table.csv`, the
error-analysis CSVs and every figure in `figures/`.

**Main table: methods compared on the same data seeds (13, 42).** "Paper" is the mean (std) over 5 seeds from Table 18 / Table 5.
"""))
    cells.append(code("""
importlib.reload(A)
runs, summ, err, slices = A.run_all("results", "figures", error_seed=SEEDS_MAIN[1])
main = A.summary_table(runs[runs.seed.isin(SEEDS_MAIN)])
main.to_csv("results/summary_table_main_seeds.csv", index=False)
show = lambda d: display(d.drop(columns=["key"]).round(2))
show(main)
"""))
    cells.append(md("""
**Reading the table.**
* *Zero-shot* involves no training, so it is identical for every data seed. Our 83.6 is exactly the
  number LM-BFF (Gao et al., 2021, Table 3) reports for this template and these label words. The MeZO
  paper's 79.0 comes from a different zero-shot evaluation, not from a bug on either side (see report §5).
* *MeZO, last checkpoint* is the test accuracy after the final step, with no selection. It is not a
  protocol number. It is shown because the 32-sentence dev set saturates early (30/32), so best-dev
  selection with "first maximum wins" picks an early checkpoint.
* *No prompt* stays at the majority-class rate (50.9% = 444/872 positives, or 49.1% when the head
  predicts the other class). The randomly initialised `[CLS]` head never leaves its starting point.
"""))
    cells.append(md("**All seeds that were run** (FT and LP also have the 3 extra paper seeds):"))
    cells.append(code("""
show(summ)
display(runs[["tag", "test_acc", "test_macro_f1", "best_dev_acc", "best_step", "train_time_s", "peak_gpu_mem_gb"]]
        .sort_values("tag").round(4).set_index("tag"))
"""))
    cells.append(md("### Figures"))
    cells.append(code("""
from IPython.display import Image, display as dsp
for f in sorted(os.listdir("figures")):
    print(f); dsp(Image(filename=f"figures/{f}"))
"""))
    cells.append(md("### Memory profile (paper Fig. 3 / Table 22) and gradient-estimate quality (own extension)"))
    cells.append(code("""
mem = pd.read_csv("results/memory/memory_profile.csv")
display(mem[[c for c in ["model", "method", "status", "n_params_M", "weights_gb", "peak_allocated_gb", "peak_reserved_gb"] if c in mem]].round(2))
print(json.dumps(json.load(open("results/zo_analysis/summary.json")), indent=1))
"""))
    cells.append(md("""
### Are the gaps real? Paired significance tests

All methods are scored on the **same** 872 sentences, so the right test is paired: the exact
**McNemar test** looks only at sentences where exactly one of the two methods is right, and asks
whether those split 50/50. The 95% intervals come from a bootstrap over test sentences. They
capture test-set sampling noise only, not the (larger) variation between k-shot data seeds.
"""))
    cells.append(code("""
display(pd.read_csv("results/significance_tests.csv").round(4))
"""))
    cells.append(md("""
### Debugging a discrepancy: why is our linear probe stronger than the paper's?

Our LP baseline is well above the paper's 76.0. The official code differs from ours in two places:
the **feature** (input of `lm_head.decoder`, i.e. after the LM head's dense→GELU→LayerNorm, vs our
raw `<mask>` hidden state) and the **classifier** (`LogisticRegressionCV` vs a fixed C=1).
`lp_variants.py` crosses both choices on the same 5 seeds.
"""))
    cells.append(code("""
lpv = pd.read_csv("results/lp_variants/lp_variants.csv")
display(lpv.pivot_table(index="seed", columns=["feature", "classifier"], values="test_acc").mul(100).round(1))
display(pd.read_csv("results/lp_variants/lp_variants_summary.csv"))
"""))

    # ------------------------------------------------------------------ 6. error analysis
    cells.append(md("""
## 6. Error analysis

Accuracy on slices of the test set chosen for linguistic reasons: negation, contrast words, sentence
length and true class. These are followed by real examples that MeZO gets wrong.
"""))
    cells.append(code("""
display(slices.round(1))
pd.set_option("display.max_colwidth", 140)
m = err["pred_mezo"] != err["label"]
conf = (err["ppos_mezo"] - 0.5).abs()
print(f"MeZO errors: {m.sum()} / {len(err)}")
print("\\nMost confident MeZO errors:")
display(err[m].assign(conf=conf[m]).sort_values("conf", ascending=False)
        [["sentence", "label", "pred_mezo", "ppos_mezo", "pred_ft", "pred_zeroshot"]].head(10))
print("\\nWhere MeZO and FT disagree:")
dis = err[err.pred_mezo != err.pred_ft]
print(f"{len(dis)} sentences; MeZO right on {(dis.pred_mezo == dis.label).sum()}, FT right on {(dis.pred_ft == dis.label).sum()}")
display(dis[["sentence", "label", "pred_mezo", "ppos_mezo", "pred_ft", "ppos_ft"]].head(10))
print("\\nWhat did training fix? zero-shot wrong -> MeZO right:", int(((err.pred_zeroshot != err.label) & (err.pred_mezo == err.label)).sum()),
      "| zero-shot right -> MeZO wrong:", int(((err.pred_zeroshot == err.label) & (err.pred_mezo != err.label)).sum()))
"""))

    # ------------------------------------------------------------------ 7. trajectory replay
    cells.append(md("""
## 7. Own extension: a MeZO checkpoint is just a list of (seed, scalar) pairs

Every MeZO update is `θ ← θ − η · projected_grad · z(seed)`. Starting from the public pre-trained weights,
we can therefore **re-create the fine-tuned model exactly**, given the integer seed and the scalar of each step.
We replay the first 1,000 recorded steps and compare a float64 checksum of all 355M weights with the one logged during training.
"""))
    cells.append(code("""
s1 = SEEDS_MAIN[1]
traj_path = f"results/runs/mezo_seed{s1}/trajectory.npz"
tz = np.load(traj_path)
met = json.load(open(f"results/runs/mezo_seed{s1}/metrics.json"))
n_replay = min(1000, len(tz["seed"]))
print(f"trajectory file: {os.path.getsize(traj_path)/1024:.0f} KB for {len(tz['seed']):,} steps "
      f"(the fp16 weights of the same model: {os.path.getsize(f'results/runs/mezo_seed{s1}/best_fp16.pt')/2**20:.0f} MB)")
rm = M.PromptMLMClassifier(MODEL, enc.label_word_ids).to(dev0).eval()
assert abs(T.param_checksum(rm) - met["param_checksums"]["0"]) == 0, "pre-trained weights differ"
opt = Z.MeZO(rm.named_parameters(), lr=float(tz["lr"]), eps=float(tz["eps"]))
t0 = time.time()
opt.replay(zip(tz["seed"][:n_replay], tz["projected_grad"][:n_replay]), exact=True)
got, want = T.param_checksum(rm), met["param_checksums"][str(n_replay)]
print(f"replayed {n_replay} steps in {time.time()-t0:.0f}s | checksum replay {got:.10f} vs training {want:.10f} | "
      f"identical: {got == want}")
del rm, opt; torch.cuda.empty_cache()
"""))

    # ------------------------------------------------------------------ 8. demo
    cells.append(md("""
## 8. Live demo: inference on new sentences

The sentences below were **written for this demo**. The cell checks that none of them occurs in SST-2. For each one
we show the exact token sequence the model sees, P(negative) and P(positive) for zero-shot, MeZO and FT,
and the words the MLM head ranks highest at `<mask>`.
To try your own sentence, edit `NEW_SENTENCES` and re-run this cell (needs the saved weights from §4,
or use `python -m mezo_repro.demo`).
"""))
    cells.append(code("""
NEW_SENTENCES = [
    "A quietly brilliant performance that stays with you long after the credits roll.",
    "I walked out halfway through; two hours of my life I will never get back.",
    "Not the best film of the year, but I did not regret buying a ticket.",
    "The visuals are stunning, yet the story never finds its footing.",
    "The jokes land about as often as a stopped clock is right.",
    "My new phone's battery barely survives until lunch.",
]
sst_all = {e.sentence.lower() for e in train_all} | {e.sentence.lower() for e in test_all}
print("any demo sentence in SST-2?", any(D.clean_sentence(s).lower() in sst_all for s in NEW_SENTENCES))

rows = {}
for mode, kw in [("zeroshot", {}),
                 ("mezo", dict(weights=f"results/runs/mezo_seed{s1}/best_fp16.pt")),
                 ("ft", dict(weights=f"results/runs/ft_seed{s1}/best_fp16.pt"))]:
    if kw and not os.path.exists(kw["weights"]):
        print("missing", kw["weights"]); continue
    mdl, _, _, _ = DEMO.load_model("ft" if kw else "zeroshot", MODEL, weights=kw.get("weights"), device=dev0)
    rows[mode] = DEMO.predict(mdl, tok, enc, NEW_SENTENCES, dev0)
    del mdl; torch.cuda.empty_cache()
print("model input for sentence 3:", " ".join(rows["zeroshot"][2]["model_input"]))
table = pd.DataFrame({"sentence": NEW_SENTENCES})
for mode, r in rows.items():
    table[f"{mode}: P(pos)"] = [round(x["p_positive"], 3) for x in r]
    table[f"{mode}: label"] = [x["prediction"] for x in r]
    table[f"{mode}: top <mask> words"] = [", ".join(x["top_mask_words"][:3]) for x in r]
display(table)
"""))
    cells.append(md("""
## 9. Where to go next

* Raw outputs: `results/runs/*/` (metrics.json, curve.csv, history.csv, test_predictions.csv, trajectory.npz) and `results/logs/`
* Figures: `figures/`
* Written analysis: `report/report.md` · viva preparation: `viva/viva_guide.md`
"""))
    cells.append(code("""
# Kaggle does not export the executed notebook, but papermill keeps /kaggle/working/__notebook__.ipynb
# up to date while it runs. Copy it into the outputs: it holds every cell's output except this one.
import shutil, glob
src_nb = "/kaggle/working/__notebook__.ipynb"
if os.path.exists(src_nb):
    shutil.copy(src_nb, "results/executed_notebook.ipynb")
    print("saved results/executed_notebook.ipynb", os.path.getsize("results/executed_notebook.ipynb") // 1024, "KB")
"""))
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                      "language_info": {"name": "python"}}
    return nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--mezo-steps", type=int, default=20000)
    ap.add_argument("--mezo-amp", action="store_true")
    ap.add_argument("--reuse-from", default=None, help="owner/slug of a finished run whose outputs are attached and reused")
    a = ap.parse_args()
    nb = build(a.smoke, a.mezo_steps, a.mezo_amp)
    name = "smoke" if a.smoke else ("final" if a.reuse_from else "main")
    out_dir = os.path.join(ROOT, "kaggle", name)
    os.makedirs(out_dir, exist_ok=True)
    fname = "reproduction-smoke.ipynb" if a.smoke else "reproduction.ipynb"
    nbf.write(nb, os.path.join(out_dir, fname))
    title = "MeZO Reproduction Smoke" if a.smoke else ("MeZO Reproduction SST2 Final" if a.reuse_from else "MeZO Reproduction SST2")
    slug = title.lower().replace(" ", "-")
    meta = {"id": f"{KAGGLE_USER}/{slug}", "title": title, "code_file": fname, "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [],
            "kernel_sources": [a.reuse_from] if a.reuse_from else [], "model_sources": []}
    json.dump(meta, open(os.path.join(out_dir, "kernel-metadata.json"), "w"), indent=2)
    print("wrote", os.path.join(out_dir, fname), "cells:", len(nb["cells"]))


if __name__ == "__main__":
    main()
