"""Build notebooks/live_demo.ipynb (+ kaggle/demo/kernel-metadata.json).

A short notebook for the viva's live demo (rubric C). It mounts the *outputs* of the final
reproduction kernel (code + saved best-dev weights of MeZO and FT, seed 42), so nothing is trained.
It runs on a CPU-only Kaggle session in a few minutes, so it does not depend on getting a GPU during
the viva. Usage:
    python tools/build_demo_notebook.py
    kaggle kernels push -p kaggle/demo
"""
import json
import os
import shutil

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USER = "altamashmuhammad"
SOURCE_KERNEL = f"{USER}/mezo-reproduction-sst2"


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s):
    return nbf.v4.new_code_cell(s.strip("\n"))


cells = [
    md("""
# Live demo: a model fine-tuned with *only forward passes* (MeZO), on sentences it has never seen

This notebook **trains nothing**. It loads three versions of RoBERTa-large produced by the main reproduction notebook
(`mezo-reproduction-sst2`, attached as input):

| model | how it was obtained | test acc. (SST-2, 872) |
|---|---|---|
| **zero-shot** | pre-trained RoBERTa-large + the prompt `<sentence> It was <mask> .` | 83.6 % |
| **MeZO** | 20k MeZO steps (2 forward passes each, no backprop), best-dev checkpoint, data seed 42 | ≈ 91 % |
| **FT** | 1k steps of ordinary fine-tuning with backprop + Adam, best-dev checkpoint, data seed 42 | ≈ 92.5 % |

It runs on CPU in about 2–3 minutes. **To try your own sentence: edit `MY_SENTENCES` in §3 and run that cell.**
"""),
    md("""
**Where the code and models come from.** The first cell looks for the outputs of the reproduction run in this
order, so the notebook works on Kaggle, on Colab and locally:

1. the attached Kaggle input `mezo-reproduction-sst2` (*Add Input → Your Work → Notebooks*): code **and** the saved
   fine-tuned weights, so everything loads in about a minute on a CPU;
2. a local checkout of the project (`src/` next to the notebook or one level up);
3. otherwise it clones the public GitHub repository. The repository has the code, the metrics and MeZO's
   195 KB `trajectory.npz`, but **no weights** (776 MB each, kept out of git). §2 then rebuilds the two
   fine-tuned models on a GPU, or uses only the zero-shot model on a CPU.
"""),
    code("""
import glob, os, sys, time, json, subprocess
import numpy as np, pandas as pd, torch
pd.set_option("display.max_colwidth", 120); pd.set_option("display.width", 200)

REPO_URL, BRANCH = "https://github.com/ranaaltamash/nlpproj.git", "claude/loving-gauss-qf45la"
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()

def find_code():
    for pat in ["/kaggle/input/**/src/mezo_repro/demo.py", "src/mezo_repro/demo.py",
                "../src/mezo_repro/demo.py", f"{WORK}/nlpproj/src/mezo_repro/demo.py"]:
        hits = glob.glob(pat, recursive=True)
        if hits:
            return os.path.abspath(os.path.dirname(os.path.dirname(os.path.dirname(hits[0]))))
    print("reproduction outputs are not attached and no local checkout was found")
    if os.path.isdir("/kaggle/input"):
        print("  /kaggle/input contains:", os.listdir("/kaggle/input") or "nothing")
    print("  -> cloning", REPO_URL, "(needs internet: on Kaggle, Settings -> Internet on)")
    subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", BRANCH, REPO_URL, f"{WORK}/nlpproj"], check=True)
    return f"{WORK}/nlpproj"

RUN = find_code()
sys.path.insert(0, os.path.join(RUN, "src"))
from mezo_repro import data as D, demo as DEMO

def find_checkpoint(tag):
    for root in [RUN, "/kaggle/input", WORK]:
        hits = glob.glob(f"{root}/**/{tag}/best_fp16.pt", recursive=True)
        if hits:
            return hits[0]
    return None

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(os.cpu_count())
print("code and logged results from:", RUN)
print("saved checkpoints:", {t: find_checkpoint(t) for t in ["mezo_seed42", "ft_seed42"]})
print("device:", dev, "| torch", torch.__version__)
"""),
    md("""
## 1. Preprocessing, live: what the model actually receives

A review becomes a **cloze question**. We append the template ` It was <mask> .`, tokenise with RoBERTa's byte-level BPE
(`Ġ` marks a leading space), and record where `<mask>` sits. Classification = asking the masked-LM head which word
it would put there, restricted to the two label words ` terrible` (id 6587) and ` great` (id 372).
"""),
    code("""
from transformers import AutoTokenizer
MODEL = "roberta-large"
tok = AutoTokenizer.from_pretrained(MODEL)
enc = D.PromptEncoder(tok, prompt=True)
s = "Not the best film of the year, but I did not regret buying a ticket."
f = enc.encode(s)
toks = tok.convert_ids_to_tokens(f["input_ids"])
print("raw text      :", s)
print("prompted text :", tok.decode(f["input_ids"]))
display(pd.DataFrame({"token": toks, "id": f["input_ids"]}).T)
print("mask position :", f["mask_pos"], "->", toks[f["mask_pos"]])
print("label words   :", dict(zip(tok.convert_ids_to_tokens(enc.label_word_ids), enc.label_word_ids)))
b = D.collate([dict(enc.encode(x), label=0, idx=i) for i, x in enumerate([s, "Dull."])], tok.pad_token_id)
print("\\nbatch of 2 (right-padded):", {k: tuple(v.shape) for k, v in b.items()})
print("attention_mask:\\n", b["attention_mask"])
"""),
    md("""
## 2. Load the three models

The fine-tuned weights were saved in fp16 (776 MB each) and are converted back to fp32 for inference.
If they are not available (no attached input), the cell rebuilds them, which needs a **GPU**:

* **MeZO** is rebuilt *exactly* from its 195 KB `trajectory.npz`: start from pre-trained RoBERTa-large and replay the
  5,000 recorded (seed, projected-gradient) pairs up to the best-dev step. This is the paper's storage trick
  (about 9 min on a T4). It must run on CUDA, because CPU and CUDA random generators give different z.
* **FT** is retrained with the same seed and settings (`run.py --method ft --seed 42`, about 7 min on a T4).
  On the same GPU type our two full runs gave byte-identical results.

On a CPU with no attached weights, only the zero-shot model is used, and the cell says so.
"""),
    code("""
t0 = time.time()
MODELS = {}
MODELS["zero-shot"] = DEMO.load_model("zeroshot", MODEL, device=dev)[0]
for name, tag in [("MeZO", "mezo_seed42"), ("FT", "ft_seed42")]:
    m = json.load(open(f"{RUN}/results/runs/{tag}/metrics.json"))
    w = find_checkpoint(tag)
    if w is None and dev.type == "cuda" and name == "MeZO":
        print("no saved MeZO weights -> rebuilding them from trajectory.npz (exact replay, ~9 min on a T4)")
        MODELS[name] = DEMO.load_model("mezo", MODEL, trajectory=f"{RUN}/results/runs/{tag}/trajectory.npz",
                                       device=dev)[0]
    elif w is None and dev.type == "cuda" and name == "FT":
        print("no saved FT weights -> retraining with seed 42 (~7 min on a T4)")
        out = f"{WORK}/rebuilt"
        subprocess.run([sys.executable, "-m", "mezo_repro.run", "--method", "ft", "--seed", "42", "--steps", "1000",
                        "--save-best", "--max-test", "64", "--out-dir", out],
                       check=True, cwd=WORK, env={**os.environ, "PYTHONPATH": os.path.join(RUN, "src")})
        w = f"{out}/{tag}/best_fp16.pt"
    elif w is None:
        print(f"{name}: no saved weights and no GPU -> skipped. To include it, attach the "
              "'mezo-reproduction-sst2' output as input, or switch the accelerator to a GPU.")
        continue
    if name not in MODELS:
        MODELS[name] = DEMO.load_model("ft", MODEL, weights=w, device=dev)[0]   # "ft" mode = load a state_dict
    print(f"{name:5s}: best-dev step {m['best_step']}, test acc {100*m['test_acc']:.1f}% (logged in the reproduction run)")
print(f"models ready: {list(MODELS)} in {time.time()-t0:.0f}s")

def classify(sentences):
    sst = {e.sentence.lower() for e in TEST}
    rows = []
    for name, mdl in MODELS.items():
        for r in DEMO.predict(mdl, tok, enc, sentences, dev):
            rows.append({"sentence": r["sentence"], "model": name, "P(neg)": round(r["p_negative"], 3),
                         "P(pos)": round(r["p_positive"], 3), "prediction": r["prediction"],
                         "top-5 words at <mask>": ", ".join(r["top_mask_words"])})
    out = pd.DataFrame(rows).set_index(["sentence", "model"])
    print("in SST-2 validation set?", [D.clean_sentence(x).lower() in sst for x in sentences])
    return out

_, TEST = D.load_sst2()
"""),
    md("""
## 3. Inference on new sentences

These sentences were written for the demo and are not in SST-2 (the cell checks this). They test things the
error analysis found hard: negation, contrast ("but", "yet"), sarcasm, and a different domain (a product review).
"""),
    code("""
MY_SENTENCES = [
    "A quietly brilliant performance that stays with you long after the credits roll.",
    "Not the best film of the year, but I did not regret buying a ticket.",
    "The visuals are stunning, yet the story never finds its footing.",
    "The jokes land about as often as a stopped clock is right.",
    "My new phone's battery barely survives until lunch.",
]
classify(MY_SENTENCES)
"""),
    md("""
## 4. How to read the output

* **P(neg), P(pos)**: softmax over the MLM head's scores for ` terrible` and ` great` at `<mask>`. The prediction is
  the larger one. Values near 0.5 mean the model is unsure.
* **top-5 words at `<mask>`**: what the language model would *write* in the blank, over all 50,265 tokens.
  Fine-tuning did **not** collapse the vocabulary onto ` great`/` terrible`. The top words after MeZO and FT are still
  ordinary English, but they become *more polarised and more on-topic*: for the contrast sentence ("stunning, yet the
  story never finds its footing") zero-shot already says *disappointing, frustrating*, and FT adds *lackluster,
  unfocused*; for the mixed "Not the best film ..." FT writes *okay, OK, fine, decent*, a *neutral* region that
  the two-word verbaliser still maps to positive. The training loss only looks at two logits, so the rest of the
  LM head moves only through the shared encoder; that the neighbours keep making sense is a sign that the
  pre-trained knowledge was not destroyed by 16-shot training.
* **Typical pattern.** Zero-shot leans towards *great*: in the test set it calls 118 of 428 negative reviews positive.
  MeZO and FT correct most of that. FT is usually more extreme (probabilities like 0.0001 or 0.9999), while MeZO is
  less confident. On the test set, MeZO's calibration error is a third lower than FT's.
* **Domain shift.** SST-2 sentences are lower-cased and pre-tokenised (`it 's a charming ...`), while these demo
  sentences are ordinary English with capitals. The models were never fine-tuned on that format, so this demo
  checks robustness as well as accuracy.
* **Sarcasm** ("as often as a stopped clock is right") needs world knowledge. In our run zero-shot gets it wrong
  (P(pos) = 0.55, and its top word is *funny*), while MeZO and FT call it negative. That does not mean sarcasm is
  solved: in the test set *"it has all the excitement of eating oatmeal"* fools all three methods.
"""),
    code("""
# a sentence the examiner types live:
classify(["Type any sentence here and re-run this cell."])
"""),
    code("""
# keep a copy of the executed notebook in the outputs (Kaggle does not export it otherwise)
import shutil, os
if os.path.exists("/kaggle/working/__notebook__.ipynb"):
    shutil.copy("/kaggle/working/__notebook__.ipynb", "/kaggle/working/executed_live_demo.ipynb")
"""),
]

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
os.makedirs(os.path.join(ROOT, "notebooks"), exist_ok=True)
os.makedirs(os.path.join(ROOT, "kaggle", "demo"), exist_ok=True)
nbf.write(nb, os.path.join(ROOT, "kaggle", "demo", "live_demo.ipynb"))
meta = {"id": f"{USER}/mezo-live-demo", "title": "MeZO Live Demo", "code_file": "live_demo.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": False,      # CPU on purpose: inference only, and no GPU queue during the viva
        "enable_internet": True, "dataset_sources": [], "competition_sources": [],
        "kernel_sources": [SOURCE_KERNEL], "model_sources": []}
json.dump(meta, open(os.path.join(ROOT, "kaggle", "demo", "kernel-metadata.json"), "w"), indent=1)
print("wrote kaggle/demo/live_demo.ipynb and kernel-metadata.json")
