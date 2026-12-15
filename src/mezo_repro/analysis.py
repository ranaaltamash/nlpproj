"""Aggregation, figures and error analysis. Works on the raw files in results/ only, so every
figure can be regenerated on a laptop without a GPU:   python -m mezo_repro.analysis
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np
import pandas as pd

# Paper numbers (MeZO, Malladi et al. 2023). Table 18: RoBERTa-large, SST-2, k=16, mean (std) over
# 5 data seeds. Table 5 (App. A.1): MeZO with/without prompt at a 10k forward-pass budget.
PAPER = {
    "zeroshot": (79.0, None),
    "lp": (76.0, 2.8),
    "ft": (91.9, 1.8),
    "mezo": (90.5, 1.2),
    "mezo@5k (prompt)": (89.6, 1.2),
    "mezo-noprompt@5k": (51.9, 2.9),
    "mezo-last": (90.5, 1.2),   # the paper reports best-dev only; same reference number
}
METHOD_LABEL = {"zeroshot": "Zero-shot (prompt)", "lp": "Linear probing", "ft": "FT (backprop + Adam)",
                "mezo": "MeZO (forward only)", "mezo@5k (prompt)": "MeZO, prompt, 5k steps",
                "mezo-noprompt@5k": "MeZO, no prompt, 5k steps",
                "mezo-last": "MeZO, last checkpoint (no selection)"}
COLORS = {"paper": "#9aa5b1", "zeroshot": "#6c757d", "lp": "#b07aa1", "ft": "#4e79a7", "mezo": "#e15759",
          "mezo-noprompt": "#f28e2b"}

NEGATION = re.compile(r"\b(?:not|no|never|nothing|none|nobody|neither|nor|without|n't|hardly|barely)\b")
CONTRAST = re.compile(r"\b(?:but|yet|although|though|however|despite|while|even if)\b")


def _pct(x):
    return 100.0 * x


def load_runs(results_dir="results"):
    rows = []
    for f in sorted(glob.glob(os.path.join(results_dir, "runs", "*", "metrics.json"))):
        m = json.load(open(f))
        m["dir"] = os.path.dirname(f)
        rows.append(m)
    return pd.DataFrame(rows)


def prompt_at_budget(run_dir, budget=5000):
    """Test accuracy of the best-dev checkpoint among evaluations at steps <= budget (the paper's
    model-selection rule applied to the first `budget` steps of a longer run; MeZO steps are
    deterministic, so the first 5k steps of a 20k run are identical to a 5k run)."""
    c = pd.read_csv(os.path.join(run_dir, "curve.csv"))
    c = c[c.step <= budget]
    best = c.loc[c.dev_acc.idxmax()]  # idxmax returns the first maximum, as BestTracker does
    return float(best.test_acc), int(best.step)


def summary_table(runs: pd.DataFrame, budget=5000) -> pd.DataFrame:
    rows = []
    def add(key, accs, seeds, note=""):
        p_mean, p_std = PAPER[key]
        rows.append({"method": METHOD_LABEL[key], "key": key, "n_seeds": len(accs), "seeds": ",".join(map(str, seeds)),
                     "ours_mean": np.mean(accs), "ours_std": np.std(accs, ddof=1) if len(accs) > 1 else np.nan,
                     "ours_per_seed": ", ".join(f"{a:.1f}" for a in accs),
                     "paper_mean": p_mean, "paper_std": p_std, "delta": np.mean(accs) - p_mean, "note": note})
    for key in ("zeroshot", "lp", "ft", "mezo"):
        sub = runs[(runs.method == key) & (runs.prompt)].sort_values("seed")
        if len(sub):
            add(key, list(_pct(sub.test_acc)), list(sub.seed))
    sub = runs[(runs.method == "mezo") & (runs.prompt)].sort_values("seed")
    if len(sub):
        vals = [prompt_at_budget(d, budget)[0] for d in sub.dir]
        add("mezo@5k (prompt)", list(_pct(np.array(vals))), list(sub.seed), "first 5k steps of the main run")
        last = [float(pd.read_csv(os.path.join(d, "curve.csv")).test_acc.iloc[-1]) for d in sub.dir]
        steps = int(pd.read_csv(os.path.join(sub.dir.iloc[0], "curve.csv")).step.iloc[-1])
        add("mezo-last", list(_pct(np.array(last))), list(sub.seed),
            f"test acc at step {steps}; not a protocol number (no dev selection)")
    sub = runs[(runs.method == "mezo") & (~runs.prompt)].sort_values("seed")
    if len(sub):
        add("mezo-noprompt@5k", list(_pct(sub.test_acc)), list(sub.seed))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 160, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})
    return plt


def _kfmt():
    from matplotlib.ticker import FuncFormatter

    return FuncFormatter(lambda v, _: f"{v / 1000:g}k" if abs(v) >= 1000 else f"{v:g}")


def fig_main_comparison(summary: pd.DataFrame, runs: pd.DataFrame, path):
    plt = _plt()
    keys = [k for k in ("zeroshot", "lp", "ft", "mezo") if k in set(summary.key)]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(keys))
    w = 0.38
    s = summary.set_index("key")
    ax.bar(x - w / 2, [PAPER[k][0] for k in keys], w, yerr=[PAPER[k][1] or 0 for k in keys], capsize=3,
           color=COLORS["paper"], label="Paper (5 seeds, Table 18)")
    ax.bar(x + w / 2, [s.loc[k, "ours_mean"] for k in keys], w, color=[COLORS[k] for k in keys],
           label="Ours (mean over seeds)")
    for i, k in enumerate(keys):  # individual seeds as dots
        sub = runs[(runs.method == k) & (runs.prompt)]
        ax.scatter(np.full(len(sub), x[i] + w / 2), _pct(sub.test_acc), color="black", s=12, zorder=3)
        top_ours = max(s.loc[k, "ours_mean"], float(_pct(sub.test_acc).max()) if len(sub) else 0)
        ax.text(x[i] + w / 2, top_ours + 1.0, f"{s.loc[k, 'ours_mean']:.1f}", ha="center", fontsize=9, fontweight="bold")
        ax.text(x[i] - w / 2, PAPER[k][0] + (PAPER[k][1] or 0) + 1.0, f"{PAPER[k][0]:.1f}", ha="center", fontsize=9, color="#555")
    ax.set_xticks(x, [METHOD_LABEL[k] for k in keys], rotation=0, fontsize=9)
    ax.set_ylabel("Test accuracy (%)  [SST-2 validation, 872 sentences]")
    ax.set_ylim(40, 104)
    ax.axhline(50, color="k", lw=0.8, ls=":", label="chance (50%)")
    ax.set_title("SST-2, k=16, RoBERTa-large: paper vs our reproduction")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_learning_curves(runs: pd.DataFrame, path):
    plt = _plt()
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, method in zip(axes, ("mezo", "ft")):
        sub = runs[(runs.method == method) & (runs.prompt)].sort_values("seed")
        seed_handles = []
        for j, (_, r) in enumerate(sub.iterrows()):
            c = pd.read_csv(os.path.join(r["dir"], "curve.csv"))
            col = ("#4e79a7", "#e15759", "#59a14f", "#f28e2b", "#b07aa1")[j % 5]
            ax.plot(c.step, _pct(c.test_acc), "-o", ms=3, color=col)
            ax.plot(c.step, _pct(c.dev_acc), "--", color=col, alpha=0.55)
            ax.axvline(r["best_step"], color=col, lw=0.8, ls=":")
            seed_handles.append(Line2D([], [], color=col, lw=2, label=f"seed {r['seed']}"))
        ax.axhline(PAPER[method][0], color="k", lw=1, ls="-.")
        ax.axhline(PAPER["zeroshot"][0], color="gray", lw=1, ls=":")
        style_handles = [Line2D([], [], color="k", marker="o", ms=3, label="test (872 sentences)"),
                         Line2D([], [], color="k", ls="--", alpha=0.6, label="dev (32 k-shot sentences)"),
                         Line2D([], [], color="k", ls="-.", lw=1, label=f"paper {PAPER[method][0]}"),
                         Line2D([], [], color="gray", ls=":", lw=1, label="paper zero-shot 79.0")]
        ax.set_xlabel("training step" + ("  (1 step = 2 forward passes)" if method == "mezo" else "  (1 step = fwd + bwd)"))
        ax.set_ylabel("accuracy (%)")
        ax.set_ylim(60, 100)
        ax.set_title(METHOD_LABEL[method])
        ax.legend(handles=seed_handles + style_handles, fontsize=7, loc="lower right", ncol=2)
    fig.suptitle("Learning curves: accuracy vs training steps (dotted verticals = best-dev checkpoint)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_loss_curves(runs: pd.DataFrame, path, window=200):
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for method, ax in (("mezo", axes[0]), ("ft", axes[1])):
        sub = runs[(runs.method == method) & (runs.prompt)].sort_values("seed")
        for _, r in sub.iterrows():
            h = pd.read_csv(os.path.join(r["dir"], "history.csv"))
            w = window if method == "mezo" else 20
            ax.plot(h.step, h.loss.rolling(w, min_periods=1).mean(), label=f"seed {r['seed']}")
        ax.set_xlabel("step")
        ax.xaxis.set_major_formatter(_kfmt())
        ax.set_ylabel(f"training CE loss (rolling mean, {window if method == 'mezo' else 20} steps)")
        ax.set_title(f"{METHOD_LABEL[method]}: training loss")
        ax.legend(fontsize=8)
    ax = axes[2]
    sub = runs[(runs.method == "mezo") & (runs.prompt)].sort_values("seed")
    for _, r in sub.iterrows():
        h = pd.read_csv(os.path.join(r["dir"], "history.csv"))
        ax.plot(h.step, h.projected_grad.abs().rolling(window, min_periods=1).mean(), label=f"seed {r['seed']}")
    ax.set_xlabel("step")
    ax.xaxis.set_major_formatter(_kfmt())
    ax.set_ylabel(f"|projected_grad| (rolling mean, {window})")
    ax.set_title("MeZO: size of the SPSA scalar per step")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_confusions(runs: pd.DataFrame, path, seed):
    plt = _plt()
    keys = [k for k in ("zeroshot", "lp", "ft", "mezo") if len(runs[(runs.method == k) & runs.prompt & (runs.seed == seed)])]
    fig, axes = plt.subplots(1, len(keys), figsize=(3.3 * len(keys), 3.2))
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, keys):
        r = runs[(runs.method == k) & runs.prompt & (runs.seed == seed)].iloc[0]
        cm = np.array(r["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["neg", "pos"])
        ax.set_yticks([0, 1], ["neg", "pos"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.grid(False)
        ax.set_title(f"{METHOD_LABEL[k]}\nacc {100 * r['test_acc']:.1f}%", fontsize=9)
    fig.suptitle(f"Confusion matrices on the 872 test sentences (data seed {seed})")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_prompt_ablation(runs: pd.DataFrame, path, budget=5000):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for prompt, color, name in ((True, COLORS["mezo"], "with prompt"), (False, COLORS["mezo-noprompt"], "no prompt ([CLS] head)")):
        sub = runs[(runs.method == "mezo") & (runs.prompt == prompt)].sort_values("seed")
        for j, (_, r) in enumerate(sub.iterrows()):
            c = pd.read_csv(os.path.join(r["dir"], "curve.csv"))
            c = c[c.step <= budget]
            ax.plot(c.step, _pct(c.test_acc), "-o", ms=3, color=color, alpha=1 - 0.35 * j,
                    label=f"MeZO {name}, seed {r['seed']}")
    ax.axhline(PAPER["mezo@5k (prompt)"][0], color=COLORS["mezo"], ls="-.", lw=1, label="paper, prompt: 89.6")
    ax.axhline(PAPER["mezo-noprompt@5k"][0], color=COLORS["mezo-noprompt"], ls="-.", lw=1, label="paper, no prompt: 51.9")
    ax.set_xlabel("MeZO step (5k steps = 10k forward passes)")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("Ablation (paper App. A.1): does MeZO need the prompt?")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_memory(mem: pd.DataFrame, path, gpu_gb=15.0):
    plt = _plt()
    models = list(dict.fromkeys(mem.model))
    methods = ["inference", "mezo", "ft"]
    names = {"inference": "Inference (zero-shot)", "mezo": "MeZO", "ft": "FT (Adam, mixed precision)"}
    cols = {"inference": COLORS["zeroshot"], "mezo": COLORS["mezo"], "ft": COLORS["ft"]}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(models))
    w = 0.26
    for i, meth in enumerate(methods):
        for j, m in enumerate(models):
            r = mem[(mem.model == m) & (mem.method == meth)]
            if not len(r):
                continue
            r = r.iloc[0]
            xpos = x[j] + (i - 1) * w
            if r["status"] == "ok":
                ax.bar(xpos, r["peak_allocated_gb"], w, color=cols[meth], label=names[meth] if j == 0 else None)
                ax.text(xpos, r["peak_allocated_gb"] + 0.2, f"{r['peak_allocated_gb']:.1f}", ha="center", fontsize=7)
            else:
                ax.bar(xpos, gpu_gb, w, color="none", edgecolor=cols[meth], hatch="//", label=(names[meth] if j == 0 else None))
                ax.text(xpos, gpu_gb + 0.2, "OOM", ha="center", fontsize=8, color="red")
    ax.axhline(gpu_gb, color="red", ls="--", lw=1, label="T4 usable memory (~15 GB)")
    ax.set_xticks(x, [m.split("/")[-1] for m in models])
    ax.set_ylabel("peak GPU memory (GB, torch allocator)")
    ax.set_xlabel("model")
    ax.set_title("Peak memory, batch size 1, 400 tokens (cf. paper Fig. 3)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_zo_analysis(zo_dir, path):
    plt = _plt()
    df = pd.read_csv(os.path.join(zo_dir, "zo_estimates.csv"))
    ns = pd.read_csv(os.path.join(zo_dir, "nspsa_cosine.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    for prec, c in (("fp32", "#4e79a7"), ("fp16", "#e15759")):
        g = df[df.precision == prec].groupby("eps").rel_err
        med, q1, q3 = g.median(), g.quantile(0.25), g.quantile(0.75)
        ax.plot(med.index, med.values, "-o", color=c, label=f"{prec}: median")
        ax.fill_between(med.index, q1.values, q3.values, color=c, alpha=0.2, label=f"{prec}: IQR")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axvline(1e-3, color="k", ls=":", lw=1, label="paper's eps = 1e-3")
    ax.set_xlabel("perturbation scale eps")
    ax.set_ylabel("relative error |SPSA - z.g| / |z.g|")
    ax.set_title("Finite-difference accuracy of the SPSA scalar")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(ns.n, ns.cos.abs(), "-o", label="measured |cos(g_hat, g)| (fp32, eps=1e-3)")
    ax.plot(ns.n, ns.theory_sqrt_n_over_d, "--", label="theory sqrt(n/d)")
    ax.set_xlabel("number of random directions n (n-SPSA)")
    ax.xaxis.set_major_locator(__import__("matplotlib").ticker.MaxNLocator(integer=True))
    ax.set_ylabel("cosine similarity with true gradient")
    ax.set_title("How well does the estimate point along the gradient?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# Error analysis
# ----------------------------------------------------------------------------------------------
def load_predictions(runs: pd.DataFrame, seed: int):
    preds = {}
    for k in ("zeroshot", "lp", "ft", "mezo"):
        sub = runs[(runs.method == k) & runs.prompt & (runs.seed == seed)]
        if len(sub):
            preds[k] = pd.read_csv(os.path.join(sub.iloc[0]["dir"], "test_predictions.csv")).set_index("idx")
    base = next(iter(preds.values()))[["sentence", "label"]].copy()
    for k, p in preds.items():
        base[f"pred_{k}"] = p["pred"]
        base[f"ppos_{k}"] = p["p_positive"]
    base["n_words"] = base.sentence.str.split().str.len()
    base["negation"] = base.sentence.str.contains(NEGATION)
    base["contrast"] = base.sentence.str.contains(CONTRAST)
    return base


def slice_accuracy(df: pd.DataFrame) -> pd.DataFrame:
    methods = [c[5:] for c in df.columns if c.startswith("pred_")]
    slices = {
        "all": df.index == df.index,
        "has negation": df.negation,
        "has contrast (but/although/...)": df.contrast,
        "short (<= 10 words)": df.n_words <= 10,
        "medium (11-25 words)": (df.n_words > 10) & (df.n_words <= 25),
        "long (> 25 words)": df.n_words > 25,
        "true label: negative": df.label == 0,
        "true label: positive": df.label == 1,
    }
    rows = []
    for name, m in slices.items():
        row = {"slice": name, "n": int(m.sum())}
        for k in methods:
            row[METHOD_LABEL[k]] = 100 * float((df.loc[m, f"pred_{k}"] == df.loc[m, "label"]).mean())
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# Is a gap real? Paired tests on the same 872 test sentences
# ----------------------------------------------------------------------------------------------
def _bootstrap_ci(correct: np.ndarray, n_boot=10_000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(correct), size=(n_boot, len(correct)))
    accs = correct[idx].mean(1)
    return 100 * np.quantile(accs, 0.025), 100 * np.quantile(accs, 0.975)


def significance_tests(runs: pd.DataFrame, pairs=(("mezo", "ft"), ("mezo", "zeroshot"), ("mezo", "lp"))):
    """For every data seed where both methods were run: accuracy with a 95% bootstrap CI, and an
    exact McNemar test on the discordant sentences (one method right, the other wrong). McNemar is
    the right test here because both methods are scored on the *same* sentences (paired data)."""
    from scipy.stats import binomtest

    rows = []
    for a, b in pairs:
        seeds = sorted(set(runs[(runs.method == a) & runs.prompt].seed) & set(runs[(runs.method == b) & runs.prompt].seed))
        for seed in seeds:
            P = {}
            for k in (a, b):
                d = runs[(runs.method == k) & runs.prompt & (runs.seed == seed)].iloc[0]["dir"]
                p = pd.read_csv(os.path.join(d, "test_predictions.csv")).set_index("idx").sort_index()
                P[k] = (p["pred"] == p["label"]).to_numpy()
            ca, cb = P[a], P[b]
            only_a, only_b = int((ca & ~cb).sum()), int((~ca & cb).sum())
            pval = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
            lo_a, hi_a = _bootstrap_ci(ca.astype(float))
            lo_b, hi_b = _bootstrap_ci(cb.astype(float))
            rows.append({"A": METHOD_LABEL[a], "B": METHOD_LABEL[b], "seed": seed,
                         "acc_A": 100 * ca.mean(), "ci95_A": f"[{lo_a:.1f}, {hi_a:.1f}]",
                         "acc_B": 100 * cb.mean(), "ci95_B": f"[{lo_b:.1f}, {hi_b:.1f}]",
                         "A_right_B_wrong": only_a, "B_right_A_wrong": only_b, "mcnemar_exact_p": pval})
    return pd.DataFrame(rows)


def calibration_table(df: pd.DataFrame, n_bins=10) -> pd.DataFrame:
    """How confident is each method, and how confident is it when it is wrong? ECE = expected
    calibration error: |accuracy - mean confidence| averaged over 10 equal-width confidence bins
    in [0.5, 1], weighted by the share of sentences in each bin."""
    rows = []
    methods = [c[5:] for c in df.columns if c.startswith("pred_")]
    for k in methods:
        p = df[f"ppos_{k}"].to_numpy()
        conf = np.maximum(p, 1 - p)
        corr = (df[f"pred_{k}"] == df["label"]).to_numpy()
        b = np.clip(np.digitize(conf, np.linspace(0.5, 1, n_bins + 1)) - 1, 0, n_bins - 1)
        ece = sum(abs(corr[b == i].mean() - conf[b == i].mean()) * (b == i).mean() for i in range(n_bins) if (b == i).any())
        rows.append({"method": METHOD_LABEL[k], "accuracy": 100 * corr.mean(), "mean_confidence": conf.mean(),
                     "median_confidence_of_errors": float(np.median(conf[~corr])) if (~corr).any() else np.nan,
                     "errors": int((~corr).sum()), "errors_with_conf_gt_0.95": int(((conf > 0.95) & ~corr).sum()),
                     "ECE": ece})
    return pd.DataFrame(rows)


def fig_lp_variants(lp_csv, path):
    plt = _plt()
    df = pd.read_csv(lp_csv)
    g = df.groupby(["feature", "classifier"]).test_acc
    m, s = _pct(g.mean()), _pct(g.std())
    labels = [f"{f}\n+ {c}" for f, c in m.index]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(m))
    ax.barh(y, m.values, xerr=s.values, color=COLORS["lp"], capsize=3)
    for yi, v, sd in zip(y, m.values, s.values):
        ax.text(v + sd + 1.0, yi, f"{v:.1f} ± {sd:.1f}", va="center", fontsize=9)
    ax.axvline(PAPER["lp"][0], color="k", ls="-.", lw=1, label=f"paper LP {PAPER['lp'][0]}")
    ax.axvline(50, color="gray", ls=":", lw=1, label="chance")
    ax.set_yticks(y, labels, fontsize=8)
    ax.set_xlim(40, 100)
    ax.set_xlabel("test accuracy (%), mean +- std over 5 data seeds")
    ax.set_title("Linear probing: do implementation choices explain the gap to the paper?")
    ax.legend(fontsize=8, loc="lower left", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run_all(results_dir="results", fig_dir="figures", error_seed=42):
    os.makedirs(fig_dir, exist_ok=True)
    runs = load_runs(results_dir)
    summ = summary_table(runs)
    summ.to_csv(os.path.join(results_dir, "summary_table.csv"), index=False)
    fig_main_comparison(summ, runs, os.path.join(fig_dir, "fig1_main_comparison.png"))
    fig_learning_curves(runs, os.path.join(fig_dir, "fig2_learning_curves.png"))
    fig_loss_curves(runs, os.path.join(fig_dir, "fig3_loss_curves.png"))
    seeds = sorted(runs[(runs.method == "mezo") & runs.prompt].seed)
    es = error_seed if error_seed in seeds else seeds[0]
    fig_confusions(runs, os.path.join(fig_dir, "fig4_confusion_matrices.png"), es)
    if len(runs[(runs.method == "mezo") & (~runs.prompt)]):
        fig_prompt_ablation(runs, os.path.join(fig_dir, "fig5_prompt_ablation.png"))
    mem_csv = os.path.join(results_dir, "memory", "memory_profile.csv")
    if os.path.exists(mem_csv):
        fig_memory(pd.read_csv(mem_csv), os.path.join(fig_dir, "fig6_memory.png"))
    zo_dir = os.path.join(results_dir, "zo_analysis")
    if os.path.exists(os.path.join(zo_dir, "zo_estimates.csv")):
        fig_zo_analysis(zo_dir, os.path.join(fig_dir, "fig7_zo_gradient_quality.png"))
    err = load_predictions(runs, es)
    err.to_csv(os.path.join(results_dir, f"error_analysis_predictions_seed{es}.csv"))
    sl = slice_accuracy(err)
    sl.to_csv(os.path.join(results_dir, f"error_analysis_slices_seed{es}.csv"), index=False)
    calibration_table(err).to_csv(os.path.join(results_dir, f"calibration_seed{es}.csv"), index=False)
    significance_tests(runs).to_csv(os.path.join(results_dir, "significance_tests.csv"), index=False)
    lp_csv = os.path.join(results_dir, "lp_variants", "lp_variants.csv")
    if os.path.exists(lp_csv):
        fig_lp_variants(lp_csv, os.path.join(fig_dir, "fig8_lp_variants.png"))
    return runs, summ, err, sl


if __name__ == "__main__":
    _, summ, _, sl = run_all()
    pd.set_option("display.width", 200)
    print(summ.drop(columns=["key"]).round(2).to_string(index=False))
    print(sl.round(1).to_string(index=False))
