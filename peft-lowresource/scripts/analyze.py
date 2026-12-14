"""Aggregate results/*.json -> results/summary.csv, report/tables.md, figures/*.png

    python scripts/analyze.py                 # main study (PhraseBank, Dolly-IE, DialogSum)
    python scripts/analyze.py --appendix      # AG News / CNN-DM appendix runs
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"

# Reference categorical palette (fixed order, CVD-validated). Colour = method FAMILY;
# marker + direct label = individual method, so identity never relies on colour alone.
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
FAMILY = {"zeroshot": ("Baseline", "#8a8984"), "full": ("Full FT", C[7]),
          "lora": ("LoRA family", C[0]), "dora": ("LoRA family", C[0]),
          "lora_custom": ("LoRA family", C[0]), "simplex": ("LoRA family", C[0]),
          "qlora_small": ("LoRA family", C[0]),
          "prefix": ("Soft prompts", C[1]), "prompt": ("Soft prompts", C[1]),
          "ptuning": ("Soft prompts", C[1]),
          "ia3": ("Adapters", C[2]), "adapter": ("Adapters", C[2]),
          "lora+prefix": ("Combined", C[6]), "lora+adapter": ("Combined", C[6])}
LABEL = {"zeroshot": "Zero-shot", "full": "Full FT", "lora": "LoRA", "dora": "DoRA",
         "lora_custom": "LoRA (ours)", "simplex": "SimplexLoRA", "qlora_small": "QLoRA-4bit",
         "prefix": "Prefix", "prompt": "Prompt", "ptuning": "P-Tuning", "ia3": "(IA)³",
         "adapter": "Adapter", "lora+prefix": "LoRA+Prefix", "lora+adapter": "LoRA+Adapter"}
MARK = {"zeroshot": "X", "full": "s", "lora": "o", "dora": "D", "lora_custom": "h",
        "simplex": "*", "qlora_small": "v", "prefix": "o", "prompt": "^", "ptuning": "D",
        "ia3": "o", "adapter": "s", "lora+prefix": "o", "lora+adapter": "s"}
# primary metric: (json key, axis label, scale to 0-100)
METRIC = {"facts": ("exact_match", "Exact-match recall (%)", 1),
          "phrasebank": ("macro_f1", "Macro-F1 (%)", 100), "dolly": ("token_f1", "Token F1 (%)", 1),
          "dialogsum": ("rougeL", "ROUGE-L", 1), "agnews": ("accuracy", "Accuracy (%)", 100),
          "cnndm": ("rougeL", "ROUGE-L", 1), "tfns": ("macro_f1", "Macro-F1 (%)", 100),
          "bbc": ("accuracy", "Accuracy (%)", 100)}
TASKNAME = {"facts": "Knowledge injection", "phrasebank": "Financial PhraseBank", "dolly": "Dolly-15K IE",
            "dialogsum": "DialogSum", "agnews": "AG News", "cnndm": "CNN/DailyMail"}
FULL_TRAIN = {"facts": 2000, "phrasebank": 3100, "dolly": 1206, "dialogsum": 12460, "agnews": 10000,
              "cnndm": 10000}

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlesize": 11, "legend.frameon": False, "figure.dpi": 150,
                     "lines.linewidth": 2})


def m_of(d, task):
    """primary metric of a metrics dict, on a 0-100 scale"""
    k, _, s = METRIC[task]
    return d[k] * s if d and k in d else np.nan


def load(res_dir):
    rows = []
    for f in sorted(res_dir.glob("*.json")):
        if f.name.startswith("chebi_"):
            continue  # ChEBI-20 failure case has its own table (chebi_section)
        d = json.loads(f.read_text())
        c = d["config"]
        t = c["task"]
        r = {"name": d["name"], "method": c["method"], "task": t, "seed": c["seed"],
             "model": c["model"].split("/")[-1], "r": c["r"],
             "train_size": c.get("train_size") or FULL_TRAIN[t],
             "targets": ",".join(c["target_modules"]), "nvt": c["num_virtual_tokens"],
             "quant": c["quant"], "double_quant": c["double_quant"],
             "bottleneck": c["bottleneck"], "placement": c["adapter_placement"],
             "lr": c["lr"], "trainable": d["trainable_params"], "pct": d["trainable_pct"],
             "metric": m_of(d["test"], t), "val_metric": m_of(d.get("val"), t)}
        for k, v in d["test"].items():
            r[k] = v
        tr = d.get("train", {})
        r.update(train_time_s=tr.get("train_time_s"), mem_mb=tr.get("peak_train_mem_mb"),
                 steps=tr.get("train_steps"), latency_ms=d.get("latency_ms"),
                 latency_ms_merged=d.get("latency_ms_merged"))
        ood = d.get("ood") or d.get("ood_bbc")
        if ood:
            r["ood_metric"] = m_of(ood, ood.get("task", "bbc"))
        if "cross_task" in d:
            ct = d["cross_task"]
            r["cross_task"] = ct["task"]
            r["cross_metric"] = m_of(ct, ct["task"])
        if "merged_check" in d:
            r["merged_metric"] = m_of(d["merged_check"], t)
            r["unmerged_metric"] = m_of(d.get("unmerged_check") or d["test"], t)
        r["_raw"] = d
        rows.append(r)
    df = pd.DataFrame(rows)
    for col in ["accuracy", "macro_f1", "exact_match", "token_f1", "rouge1", "rouge2", "rougeL",
                "ood_metric", "cross_metric", "merged_metric", "unmerged_metric"]:
        if col not in df:
            df[col] = np.nan
    return df


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", (FIG / name).relative_to(ROOT))


def mkey(name):
    m = re.match(r"main_[a-z]+_(.+)_s\d+$", name)
    return m.group(1) if m else None


# ------------------------------------------------------------------ main table
def main_table(df):
    m = df[df.name.str.startswith("main_")].copy()
    if m.empty:
        return pd.DataFrame()
    m["mkey"] = m.name.map(mkey)
    g = m.groupby(["task", "mkey"])
    agg = pd.DataFrame({
        "trainable": g.trainable.first(), "pct": g.pct.first(),
        "metric_mean": g.metric.mean(), "metric_std": g.metric.std().fillna(0),
        "n_seeds": g.metric.count(), "ood": g.ood_metric.mean(), "cross": g.cross_metric.mean(),
        "time": g.train_time_s.mean(), "mem": g.mem_mb.mean(), "acc": g.accuracy.mean() * 100,
        "mf1": g.macro_f1.mean() * 100,
        "em": g.exact_match.mean(), "r1": g.rouge1.mean(), "r2": g.rouge2.mean()})
    return agg.reset_index()


CROSS_NAME = {"phrasebank": "DialogSum ROUGE-L", "dolly": "DialogSum ROUGE-L",
              "dialogsum": "PhraseBank Macro-F1", "agnews": "CNN/DM ROUGE-L",
              "cnndm": "AG News acc"}


def fmt_main_md(mt, tasks):
    out = []
    for task in tasks:
        t = mt[mt.task == task].set_index("mkey")
        if t.empty:
            continue
        t = t.loc[[k for k in LABEL if k in t.index]]
        seeds = int(t.n_seeds.max())
        cross_name = CROSS_NAME[task]
        if task in ("phrasebank", "agnews"):
            ood_name = "Twitter-FinNews Macro-F1 (OOD)" if task == "phrasebank" else "BBC acc (OOD)"
            second = "Accuracy" if task == "phrasebank" else "Macro-F1"
            head = (f"| Method | Trainable | % | {METRIC[task][1]} | {second} | {ood_name} | "
                    f"Forgetting: {cross_name} | Train s | Peak MB |")
            cols = 9
        elif task == "dolly":
            head = (f"| Method | Trainable | % | Token F1 | Exact match | Forgetting: {cross_name} | "
                    "Train s | Peak MB |")
            cols = 8
        else:
            head = (f"| Method | Trainable | % | ROUGE-1 | ROUGE-2 | ROUGE-L | "
                    f"Forgetting: {cross_name} | Train s | Peak MB |")
            cols = 9
        out += [f"\n### {TASKNAME[task]} (Flan-T5-small, "
                f"{'mean ± std over ' + str(seeds) + ' seeds' if seeds > 1 else '1 seed'})\n",
                head, "|" + "---|" * cols]
        for k, r in t.iterrows():
            ms = (f"{r.metric_mean:.2f} ± {r.metric_std:.2f}" if r.n_seeds > 1
                  else f"{r.metric_mean:.2f}")
            tm = "-" if pd.isna(r.time) else f"{r.time:.0f}"
            mem = "-" if pd.isna(r.mem) else f"{r.mem:.0f}"
            cr = "-" if pd.isna(r.cross) else f"{r.cross:.2f}"
            pre = f"| {LABEL[k]} | {int(r.trainable):,} | {r.pct:.3f} | "
            if task in ("phrasebank", "agnews"):
                sec = r.acc if task == "phrasebank" else r.mf1
                out.append(pre + f"{ms} | {sec:.2f} | {r.ood:.2f} | {cr} | {tm} | {mem} |")
            elif task == "dolly":
                out.append(pre + f"{ms} | {r.em:.2f} | {cr} | {tm} | {mem} |")
            else:
                out.append(pre + f"{r.r1:.2f} | {r.r2:.2f} | {ms} | {cr} | {tm} | {mem} |")
    return "\n".join(out)


def fig_pareto(mt, tasks):
    from adjustText import adjust_text
    fig, axes = plt.subplots(1, len(tasks), figsize=(6.2 * len(tasks), 6), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        t = mt[mt.task == task]
        texts, xs, ys = [], [], []
        for _, r in t.iterrows():
            if r.mkey == "zeroshot":
                ax.axhline(r.metric_mean, color="#8a8984", ls="--", lw=1.2)
                ax.text(0.01, r.metric_mean, " zero-shot", color=INK2, va="bottom", fontsize=8,
                        transform=ax.get_yaxis_transform())
                continue
            fam, col = FAMILY[r.mkey]
            x = max(r.pct, 1e-3)
            ax.errorbar(x, r.metric_mean, yerr=r.metric_std, fmt=MARK[r.mkey], color=col,
                        ms=9 if MARK[r.mkey] != "*" else 14, mec="white", mew=1.2, capsize=3,
                        elinewidth=1)
            texts.append(ax.text(x, r.metric_mean, LABEL[r.mkey], fontsize=7.5, color=INK))
            xs.append(x)
            ys.append(r.metric_mean)
        ax.set_xscale("log")
        adjust_text(texts, x=xs, y=ys, ax=ax, expand=(1.3, 1.6),
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
        ax.set_xlabel("Trainable parameters (% of model, log)")
        ax.set_ylabel(METRIC[task][1])
        ax.set_title(TASKNAME[task])
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, ms=8, label=f)
               for f, c in dict(FAMILY.values()).items()]
    fig.legend(handles=handles, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.07))
    save(fig, "pareto_params_vs_performance.png")


def fig_forgetting(mt, tasks):
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.3 * len(tasks), 4.8), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        t = mt[mt.task == task].set_index("mkey")
        if t.empty or "zeroshot" not in t.index or t.cross.isna().all():
            continue
        base = t.loc["zeroshot", "cross"]
        keys = [k for k in LABEL if k in t.index and k != "zeroshot" and pd.notna(t.loc[k, "cross"])]
        delta = [t.loc[k, "cross"] - base for k in keys]
        ax.barh([LABEL[k] for k in keys], delta, color=[FAMILY[k][1] for k in keys], height=0.7)
        ax.axvline(0, color=INK, lw=1)
        for i, v in enumerate(delta):
            ax.text(v, i, f" {v:+.1f} ", va="center", ha="left" if v >= 0 else "right",
                    fontsize=8, color=INK2)
        ax.invert_yaxis()
        ax.set_xlabel(f"Change in {CROSS_NAME[task]} vs. zero-shot")
        ax.set_title(f"After training on {TASKNAME[task]}")
        ax.grid(axis="y", visible=False)
    save(fig, "forgetting.png")


def fig_ood(mt, task):
    t = mt[(mt.task == task)].set_index("mkey")
    if t.empty or t.ood.isna().all():
        return
    # dumbbell: one row per method, in-domain vs out-of-domain score on one shared axis
    keys = [k for k in LABEL if k in t.index]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(keys) + 1.2))
    for i, k in enumerate(keys):
        r = t.loc[k]
        ax.plot([r.ood, r.metric_mean], [i, i], color=GRID, lw=3, zorder=1)
        ax.scatter(r.metric_mean, i, color=C[0], s=60, zorder=3, edgecolor="white")
        ax.scatter(r.ood, i, color=C[1], s=60, zorder=3, marker="s", edgecolor="white")
        ax.text(max(r.metric_mean, r.ood) + 1, i, f"{r.metric_mean:.1f} / {r.ood:.1f}",
                va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([LABEL[k] for k in keys])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    if task == "phrasebank":
        lab_in, lab_out = "In-domain: PhraseBank news", "Out-of-domain: Twitter financial tweets"
        ax.set_xlabel("Macro-F1 (%)")
        ax.set_title("Domain generalization: news → tweets")
    else:
        lab_in, lab_out = "In-domain: AG News", "Out-of-domain: BBC News"
        ax.set_xlabel("Accuracy (%)")
        ax.set_title("Domain generalization")
    ax.set_xlim(right=ax.get_xlim()[1] + 8)
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=C[0], label=lab_in),
                       plt.Line2D([], [], marker="s", ls="", color=C[1], label=lab_out)],
              loc="lower left", fontsize=8)
    save(fig, "ood_generalization.png")


def fig_loss(df, tasks):
    keys = ["full", "lora", "simplex", "prefix", "prompt", "ia3", "adapter"]
    cols = dict(zip(keys, [C[7], C[0], C[2], C[1], C[3], C[5], C[6]]))
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.5 * len(tasks), 4.2), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        for k in keys:
            s = df[df.name == f"main_{task}_{k}_s42"]
            if s.empty:
                continue
            curve = np.array(s.iloc[0]._raw["train"]["loss_curve"])
            ax.plot(curve[:, 0], curve[:, 1], color=cols[k], label=LABEL[k], lw=1.5)
        ax.set_yscale("log")
        ax.set_xlabel("optimizer step")
        ax.set_ylabel("training loss (log)")
        ax.set_title(TASKNAME[task])
        ax.legend(fontsize=7.5, ncol=2)
    save(fig, "training_loss_curves.png")


# ------------------------------------------------------------------ M1: rank sweep
def rank_rows(df, task, method):
    s = df[(df.task == task) & (df.method == method) & (df.targets == "q,v") &
           (df.model == "flan-t5-small") &
           (df.name.str.startswith(f"rank_{task}_") | (df.name == f"main_{task}_{method}_s42"))]
    return s.sort_values("r")


def fig_rank(df, tasks):
    styles = [("lora", "LoRA (peft)", C[0], "o"), ("lora_custom", "LoRA (ours)", C[1], "s"),
              ("simplex", "SimplexLoRA", C[2], "*")]
    fig, axes = plt.subplots(2, len(tasks), figsize=(5.5 * len(tasks), 7.5), squeeze=False)
    for j, task in enumerate(tasks):
        for m, lab, col, mk in styles:
            s = rank_rows(df, task, m)
            if s.empty:
                continue
            kw = dict(marker=mk, color=col, label=lab, ms=8 if mk != "*" else 13, mec="white")
            axes[0, j].plot(s.r, s.metric, **kw)
            axes[1, j].plot(s.r, s.trainable / 1e3, **kw)
        for i in range(2):
            axes[i, j].set_xscale("log", base=2)
            axes[i, j].set_xticks([1, 2, 4, 8, 16, 32, 64])
            axes[i, j].set_xticklabels([1, 2, 4, 8, 16, 32, 64])
            axes[i, j].set_xlabel("rank r (SimplexLoRA: initial r₀)")
        axes[0, j].set_ylabel(METRIC[task][1])
        axes[0, j].set_title(f"{TASKNAME[task]}: quality vs rank")
        axes[1, j].set_ylabel("trainable params (thousands)")
        axes[1, j].set_title(f"{TASKNAME[task]}: cost vs rank")
        axes[0, j].legend(fontsize=8)
    save(fig, "lora_rank_sweep.png")


def fig_simplex_profile(df, tasks):
    sims = [df[df.name == f"main_{t}_simplex_s42"] for t in tasks]
    sims = [s.iloc[0] for s in sims if len(s)]
    if not sims:
        return
    fig, axes = plt.subplots(len(sims), 1, figsize=(12, 3.2 * len(sims)), squeeze=False)

    def short(n):
        b = re.search(r"block\.(\d+)", n).group(1)
        side = "E" if "encoder" in n else "D"
        att = "x" if "EncDec" in n else ""
        return f"{side}{b}{att}.{n.split('.')[-1]}"

    for ax, r in zip(axes[:, 0], sims):
        prof = r._raw["train"]["simplex_rank_profile"]
        names = list(prof)
        ranks = [prof[n] for n in names]
        cols = [C[0] if "encoder" in n else (C[6] if "EncDec" in n else C[1]) for n in names]
        ax.bar(range(len(ranks)), ranks, color=cols, width=0.8)
        ax.axhline(r.r, color=INK2, ls="--", lw=1)
        ax.text(len(ranks) - 0.5, r.r, f"uniform LoRA r={r.r} ", va="bottom", ha="right",
                fontsize=8, color=INK2)
        ax.set_xticks(range(len(ranks)))
        ax.set_xticklabels([short(n) for n in names], rotation=90, fontsize=6)
        ax.set_ylabel("learned rank")
        ax.set_title(f"SimplexLoRA learned ranks: {TASKNAME[r.task]} "
                     f"(total {sum(ranks)} vs uniform {r.r * len(ranks)})")
        ax.grid(axis="x", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=C[0], label="encoder self-attn"),
               plt.Rectangle((0, 0), 1, 1, color=C[1], label="decoder self-attn"),
               plt.Rectangle((0, 0), 1, 1, color=C[6], label="decoder cross-attn")]
    axes[0, 0].legend(handles=handles, loc="upper left", ncol=3, fontsize=8)
    save(fig, "simplex_rank_profile.png")


def selection_table(df, tasks):
    """Presentation protocol: choose rank / prefix length on VALIDATION, report TEST."""
    out = ["\n### Configuration selection on validation (reported on test)\n",
           "| Task | Method | Candidates (val → test) | Selected | Test of selected |",
           "|---|---|---|---|---|"]
    for task in tasks:
        for method, key, pref in [("lora", "r", "rank_"), ("simplex", "r", "rank_"),
                                  ("prefix", "nvt", "vtok_"), ("prompt", "nvt", "vtok_")]:
            s = df[(df.task == task) & (df.method == method) & df.val_metric.notna() &
                   (df.targets == "q,v") & (df.model == "flan-t5-small") &
                   (df.name.str.startswith(f"{pref}{task}_") |
                    (df.name == f"main_{task}_{method}_s42")) & ~df.name.str.contains("proj")]
            if len(s) < 2:
                continue
            s = s.sort_values(key)
            best = s.loc[s.val_metric.idxmax()]
            cand = ", ".join(f"{key}={int(r[key])}: {r.val_metric:.1f} → {r.metric:.1f}"
                             for _, r in s.iterrows())
            out.append(f"| {TASKNAME[task]} | {LABEL[method]} | {cand} | {key}={int(best[key])} | "
                       f"{best.metric:.2f} |")
    return "\n".join(out) if len(out) > 3 else ""


def fig_efficiency_curves(df, tasks):
    """Project-sheet deliverable: parameter-efficiency vs performance CURVES.
    Each method traces a curve as its capacity knob grows (LoRA rank, #virtual tokens)."""
    curves = [("lora", "r", "rank_", "LoRA (r = 1…64)", C[0], "o"),
              ("simplex", "r", "rank_", "SimplexLoRA (r₀ = 1…16)", C[2], "*"),
              ("prefix", "nvt", "vtok_", "Prefix-Tuning (5…100 tokens)", C[1], "s"),
              ("prompt", "nvt", "vtok_", "Prompt-Tuning (5…100 tokens)", C[3], "^"),
              ("ptuning", "nvt", "vtok_", "P-Tuning (5…100 tokens)", C[4], "D")]
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.8 * len(tasks), 4.8), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        for m, key, pref, lab, col, mk in curves:
            s = df[(df.task == task) & (df.method == m) & (df.targets == "q,v") &
                   (df.model == "flan-t5-small") & ~df.name.str.contains("proj") &
                   (df.name.str.startswith(f"{pref}{task}_") | (df.name == f"main_{task}_{m}_s42"))]
            if len(s) < 2:
                continue
            s = s.sort_values("trainable")
            ax.plot(s.trainable, s.metric, marker=mk, color=col, label=lab,
                    ms=8 if mk != "*" else 13, mec="white")
        for k, ls, lab in [("full", "-", "Full FT (77M params)"), ("zeroshot", "--", "Zero-shot")]:
            ref = df[df.name == f"main_{task}_{k}_s42"]
            if len(ref):
                ax.axhline(ref.metric.iloc[0], color=INK2, ls=ls, lw=1)
                ax.text(0.01, ref.metric.iloc[0], f" {lab}", va="bottom", fontsize=8, color=INK2,
                        transform=ax.get_yaxis_transform())
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("Trainable parameters (log scale)")
        ax.set_ylabel(METRIC[task][1])
        ax.set_title(TASKNAME[task])
        ax.legend(fontsize=7.5, loc="center right")
    fig.suptitle("Parameter-efficiency vs performance curves (Flan-T5-small)", fontweight="bold")
    save(fig, "param_efficiency_curves.png")


# ------------------------------------------------------------------ M2: quantization
QLAB = {"full": "Full FT (fp32 + bf16 compute)", "lora_bf16": "LoRA (fp32 base)", "qlora_int8": "LoRA + INT8 base",
        "qlora_nf4": "QLoRA NF4 + DQ", "qlora_nf4_nodq": "QLoRA NF4 (no DQ)",
        "qlora_fp4": "QLoRA FP4 + DQ", "zeroshot": "Zero-shot"}


def fig_quant(df, tasks):
    q = df[df.name.str.startswith("quant_")].copy()
    if q.empty:
        return ""
    q["variant"] = q.name.str.replace(r"quant_[a-z]+_base_", "", regex=True)
    order = [o for o in QLAB if o != "zeroshot"]
    ts = [t for t in tasks if (q.task == t).any()]
    fig, axes = plt.subplots(1, len(ts) + 1, figsize=(4.8 * (len(ts) + 1), 4.2), squeeze=False)
    axes = axes[0]
    for ax, task in zip(axes[:-1], ts):
        t = q[q.task == task].set_index("variant")
        v = [o for o in order if o in t.index]
        ax.barh([QLAB[o] for o in v], t.loc[v, "metric"], color=C[0], height=0.65)
        if "zeroshot" in t.index:
            ax.axvline(t.loc["zeroshot", "metric"], color=INK2, ls="--", lw=1)
        for i, val in enumerate(t.loc[v, "metric"]):
            ax.text(val, i, f" {val:.1f}", va="center", fontsize=8, color=INK2)
        ax.invert_yaxis()
        ax.set_xlabel(METRIC[task][1] + " (dashed: zero-shot)")
        ax.set_title(f"Flan-T5-base: {TASKNAME[task]}")
        ax.grid(axis="y", visible=False)
    t = q[q.task == ts[0]].set_index("variant")
    v = [o for o in order if o in t.index]
    ax = axes[-1]
    ax.barh([QLAB[o] for o in v], t.loc[v, "mem_mb"], color=C[1], height=0.65)
    for i, val in enumerate(t.loc[v, "mem_mb"]):
        ax.text(val, i, f" {val:.0f}", va="center", fontsize=8, color=INK2)
    ax.invert_yaxis()
    ax.set_xlabel(f"Peak training memory (MB), {TASKNAME[ts[0]]}")
    ax.set_title("Memory footprint")
    ax.grid(axis="y", visible=False)
    save(fig, "quantization_qlora.png")
    lines = ["\n### Quantization on Flan-T5-base\n",
             "| Task | Variant | Score | Trainable | Peak train MB | Train s † |",
             "|---|---|---|---|---|---|"]
    for _, r in q.sort_values(["task", "variant"]).iterrows():
        mem = "-" if pd.isna(r.mem_mb) else f"{r.mem_mb:.0f}"
        tt = "-" if pd.isna(r.train_time_s) else f"{r.train_time_s:.0f}"
        lines.append(f"| {TASKNAME[r.task]} | {QLAB.get(r.variant, r.variant)} | {r.metric:.2f} | "
                     f"{int(r.trainable):,} | {mem} | {tt} |")
    lines.append("\nScore = Macro-F1 (PhraseBank), token-F1 (Dolly-IE), ROUGE-L (DialogSum). "
                 "† Wall-clock times were measured with other experiments sharing the GPU (the Full FT "
                 "run overflowed GPU memory and is about 10× inflated); see the isolated benchmark "
                 "below for clean speed numbers.")
    return "\n".join(lines)


# ------------------------------------------------------------------ M3: virtual tokens
def fig_vtokens(df, tasks):
    styles = [("prefix", "Prefix-Tuning", C[0], "o"), ("prompt", "Prompt-Tuning", C[1], "^"),
              ("ptuning", "P-Tuning", C[2], "D")]
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.3 * len(tasks), 4.2), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        for m, lab, col, mk in styles:
            s = df[(df.task == task) & (df.method == m) & ~df.name.str.contains("proj") &
                   (df.name.str.startswith(f"vtok_{task}_") | (df.name == f"main_{task}_{m}_s42"))]
            if len(s) < 2:
                continue
            s = s.sort_values("nvt")
            ax.plot(s.nvt, s.metric, marker=mk, color=col, label=lab, ms=8, mec="white")
        zs = df[df.name == f"main_{task}_zeroshot_s42"]
        if len(zs):
            ax.axhline(zs.metric.iloc[0], color=INK2, ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_xticks([5, 10, 20, 50, 100])
        ax.set_xticklabels([5, 10, 20, 50, 100])
        ax.set_xlabel("number of virtual tokens (dashed: zero-shot)")
        ax.set_ylabel(METRIC[task][1])
        ax.set_title(TASKNAME[task])
        ax.legend(fontsize=8)
    save(fig, "virtual_tokens_sweep.png")


# ------------------------------------------------------------------ M4: low data
def fig_lowdata(df, tasks):
    meths = ["full", "lora", "simplex", "prefix", "prompt", "ia3", "adapter"]
    cols = dict(zip(meths, [C[7], C[0], C[2], C[1], C[3], C[5], C[6]]))
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.5 * len(tasks), 4.4), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        for m in meths:
            s = df[(df.task == task) & (df.method == m) &
                   (df.name.str.startswith(f"low_{task}_") | (df.name == f"main_{task}_{m}_s42"))]
            if len(s) < 2:
                continue
            s = s.sort_values("train_size")
            ax.plot(s.train_size, s.metric, marker=MARK[m], color=cols[m], label=LABEL[m],
                    ms=8 if m != "simplex" else 13, mec="white")
        zs = df[df.name == f"main_{task}_zeroshot_s42"]
        if len(zs):
            ax.axhline(zs.metric.iloc[0], color=INK2, ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_xlabel("training examples (log; dashed: zero-shot)")
        ax.set_ylabel(METRIC[task][1])
        ax.set_title(f"Low-resource regime: {TASKNAME[task]}")
        ax.legend(fontsize=7.5, ncol=2)
    save(fig, "low_data_regime.png")


def simple_table(df, prefix, cols, title):
    s = df[df.name.str.startswith(prefix)]
    if s.empty:
        return ""
    lines = [f"\n### {title}\n", "| run | " + " | ".join(cols) + " | test metric | val metric | "
             "trainable | % | peak MB | train s |", "|" + "---|" * (len(cols) + 7)]
    for _, r in s.sort_values("name").iterrows():
        vm = "-" if pd.isna(r.val_metric) else f"{r.val_metric:.2f}"
        lines.append(f"| {r['name']} | " + " | ".join(str(r[c]) for c in cols) +
                     f" | {r.metric:.2f} | {vm} | {int(r.trainable):,} | {r.pct:.3f} | "
                     f"{(r.mem_mb or 0):.0f} | {(r.train_time_s or 0):.0f} |")
    return "\n".join(lines)


# ------------------------------------------------------------------ efficiency benchmark + merging
BENCH_LABEL = {"full": "Full FT", "lora": "LoRA", "dora": "DoRA", "simplex": "SimplexLoRA",
               "qlora": "QLoRA-NF4", "qlora_int8": "LoRA + INT8 base", "prefix": "Prefix",
               "prompt": "Prompt", "ptuning": "P-Tuning", "ia3": "(IA)³", "adapter": "Adapter",
               "lora+prefix": "LoRA+Prefix", "lora+adapter": "LoRA+Adapter"}


def bench_section():
    f = ROOT / "results_bench" / "efficiency.json"
    if not f.exists():
        return ""
    b = json.loads(f.read_text())
    lines = ["\n### Isolated efficiency benchmark (batch 16 × 512 tokens, bf16, RTX 5080 Laptop)\n",
             "| Model | Method | Trainable | % | Weights MB | ms / step | Peak train MB | Adapter ckpt MB | "
             "Latency 32 tok (ms) | Merged (ms) |", "|" + "---|" * 10]
    for r in b:
        lm = f"{r['latency_ms_merged']:.1f}" if r.get("latency_ms_merged") else "-"
        lines.append(f"| {r['model']} | {BENCH_LABEL.get(r['method'], r['method'])} | "
                     f"{r['trainable_params']:,} | {r['trainable_pct']:.3f} | {r.get('weights_mb', 0):.0f} | "
                     f"{r['ms_per_step']:.1f} | "
                     f"{r['peak_train_mem_mb']:.0f} | {r['checkpoint_mb']:.2f} | "
                     f"{r['latency_ms']:.1f} | {lm} |")
    sm = [r for r in b if r["model"] == "flan-t5-small"]
    names = [BENCH_LABEL.get(r["method"], r["method"]) for r in sm]
    fam = {"Full FT": C[7], "Prefix": C[1], "Prompt": C[1], "P-Tuning": C[1], "(IA)³": C[2],
           "Adapter": C[2], "LoRA+Prefix": C[6], "LoRA+Adapter": C[6]}
    cols = [fam.get(n, C[0]) for n in names]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, key, lab in [(axes[0], "peak_train_mem_mb", "Peak training memory (MB)"),
                         (axes[1], "ms_per_step", "Training time per step (ms)"),
                         (axes[2], "latency_ms", "Latency, 32 tokens, batch 1 (ms)")]:
        vals = [r[key] for r in sm]
        ax.barh(names, vals, color=cols, height=0.7)
        for i, v in enumerate(vals):
            ax.text(v, i, f" {v:.0f}", va="center", fontsize=8, color=INK2)
        ax.invert_yaxis()
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
    axes[0].set_title("Memory (Flan-T5-small)")
    axes[1].set_title("Training speed")
    axes[2].set_title("Inference (unmerged)")
    save(fig, "efficiency_benchmark.png")
    return "\n".join(lines)


def merge_section(df):
    m = df[df.name.str.startswith("main_") & df.merged_metric.notna()]
    if m.empty:
        return ""
    lines = ["\n### Merging check: same examples, unmerged vs merged adapter\n",
             "| run | unmerged | merged | latency unmerged (ms) | latency merged (ms) |",
             "|---|---|---|---|---|"]
    for _, r in m.iterrows():
        lines.append(f"| {r['name']} | {r.unmerged_metric:.2f} | {r.merged_metric:.2f} | "
                     f"{r.latency_ms:.1f} | {r.latency_ms_merged:.1f} |")
    return "\n".join(lines)


def stress_section(df):
    """LoRA failure case: recall of N injected random facts."""
    s = df[df.name.str.startswith("stress_facts_")].copy()
    if s.empty:
        return ""
    s["em"] = s["exact_match"]
    s["variant"] = s.name.str.replace(r"stress_facts_|_n\d+$", "", regex=True)
    lab = {"full": "Full FT", "lora_r1": "LoRA r=1", "lora_r8": "LoRA r=8",
           "lora_r64": "LoRA r=64", "prefix": "Prefix-Tuning", "ia3": "(IA)³",
           "zeroshot": "Zero-shot", "lora_r64_lr1e-2": "LoRA r=64, LR ×10",
           "lora_r64_all": "LoRA r=64, all linear layers"}
    order = ["full", "lora_r64_all", "lora_r64_lr1e-2", "lora_r64", "lora_r8", "lora_r1", "ia3"]
    sizes = sorted(s.train_size.unique())
    keys = [v for v in order if (s.variant == v).any()]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    w = 0.38
    shades = {500: C[0], 2000: "#104281"}
    for j, n in enumerate(sizes):
        vals = [s[(s.variant == v) & (s.train_size == n)].em for v in keys]
        ys = [x.iloc[0] if len(x) else np.nan for x in vals]
        xs = np.arange(len(keys)) + (j - (len(sizes) - 1) / 2) * w
        ax.bar(xs, ys, width=w - 0.04, color=shades.get(int(n), C[j]), label=f"{int(n):,} facts")
        for x, y in zip(xs, ys):
            if not np.isnan(y):
                ax.text(x, y + 1.5, f"{y:.0f}" if y >= 10 else f"{y:.1f}", ha="center",
                        fontsize=7.5, color=INK2)
    ax.set_xticks(np.arange(len(keys)))
    ax.set_xticklabels([lab[v].replace(", ", ",\n") for v in keys], fontsize=8)
    ax.set_ylim(0, 110)
    ax.set_ylabel("exact-match recall (%)")
    ax.set_title("Knowledge injection: memorising random facts (100 epochs)")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8)
    save(fig, "stress_knowledge_injection.png")
    lines = ["\n### Knowledge-injection stress test\n",
             "| Method | Trainable params | " + " | ".join(f"{int(n):,} facts" for n in sizes) + " |",
             "|" + "---|" * (len(sizes) + 2)]
    for v in ["zeroshot", "full", "lora_r64_all", "lora_r64_lr1e-2", "lora_r64", "lora_r8",
              "lora_r1", "ia3", "prefix"]:
        t = s[s.variant == v]
        if t.empty:
            continue
        vals = [t[t.train_size == n].em for n in sizes]
        cells = [f"{x.iloc[0]:.1f}" if len(x) else "–" for x in vals]
        lines.append(f"| {lab[v]} | {int(t.trainable.iloc[0]):,} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def chebi_section():
    """ChEBI-20 failure case: read the raw JSONs (molecule metrics are not in the main frame)."""
    files = sorted((ROOT / "results").glob("chebi_*.json"))
    if not files:
        return ""
    lab = {"zeroshot": "Zero-shot", "full": "Full FT", "lora_r8": "LoRA r=8 (q,v)",
           "lora_r64_all": "LoRA r=64, all linear layers", "ia3": "(IA)³", "prefix": "Prefix-Tuning"}
    gen, cap = [], []
    for f in files:
        d = json.loads(f.read_text())
        key = d["name"].split("_", 2)[2]
        row = (lab.get(key, key), d["trainable_params"], d["trainable_pct"], d["test"])
        (gen if d["name"].startswith("chebi_gen") else cap).append((list(lab).index(key)
                                                                     if key in lab else 99, row))
    out = ["\n### ChEBI-20 text-to-molecule\n",
           "| Method | Trainable | % | Exact match | Validity | Morgan similarity |",
           "|---|---|---|---|---|---|"]
    for _, (n, tr, pct, t) in sorted(gen):
        out.append(f"| {n} | {tr:,} | {pct:.3f} | {t['exact_match']:.1f} | {t['validity']:.1f} | "
                   f"{t['morgan_sim']:.1f} |")
    if cap:
        out += ["\n### ChEBI-20 molecule-to-text\n",
                "| Method | Trainable | % | Token F1 | ROUGE-L |", "|---|---|---|---|---|"]
        for _, (n, tr, pct, t) in sorted(cap):
            out.append(f"| {n} | {tr:,} | {pct:.3f} | {t['token_f1']:.1f} | {t['rougeL']:.1f} |")
    return "\n".join(out)


def sota_rows(df):
    """Our DialogSum rows under the paper's protocol (ROUGE averaged over the 3 references)."""
    s = df[df.name.str.startswith("sota_dialogsum_")]
    if s.empty:
        return ""
    lab = {"zeroshot": "zero-shot", "full": "full FT", "lora": "LoRA r=8 (0.45%)",
           "simplex": "SimplexLoRA r₀=8 (0.42%)", "prefix": "Prefix-Tuning (0.16%)"}
    out = ["\n### SOTA-protocol rows\n"]
    for m in ["zeroshot", "full", "lora", "simplex", "prefix"]:
        r = s[s.name == f"sota_dialogsum_{m}"]
        if r.empty or "rouge1_avgref" not in r.columns or pd.isna(r.rouge1_avgref.iloc[0]):
            continue
        r = r.iloc[0]
        out.append(f"| **Ours: Flan-T5-small {lab[m]}** | 77M | {r.rouge1_avgref:.2f} | "
                   f"{r.rouge2_avgref:.2f} | {r.rougeL_avgref:.2f} (Lsum {r.rougeLsum_avgref:.2f}) "
                   f"| this work |")
    return "\n".join(out)


def lr_table():
    rows = []
    for f in sorted((ROOT / "results_lr").glob("*.json")):
        d = json.loads(f.read_text())
        rows.append((d["config"]["method"], d["config"]["lr"], 100 * d["test"]["accuracy"],
                     100 * d["test"]["macro_f1"]))
    if not rows:
        return ""
    t = pd.DataFrame(rows, columns=["method", "lr", "val_acc", "val_f1"])
    t["key"] = t.val_acc + 1e-3 * t.val_f1  # ties on accuracy broken by Macro-F1
    lines = ["\n### Learning-rate selection (AG News, 5k train, 1k held-out validation)\n",
             "| Method | LR → validation accuracy | chosen |", "|---|---|---|"]
    for m, g in t.groupby("method", sort=False):
        best = g.loc[g.key.idxmax()]
        lines.append(f"| {LABEL.get(m, m)} | " +
                     ", ".join(f"{r.lr:g} → {r.val_acc:.1f}" for r in g.itertuples()) +
                     f" | **{best.lr:g}** |")
    lines.append("\n*Ties on accuracy are broken by validation Macro-F1 (Full FT: 1e-4 and 3e-4 "
                 "both reach 91.5%; 3e-4 has the higher Macro-F1). LoRA's best LR is reused for "
                 "our LoRA, SimplexLoRA, QLoRA and LoRA+Adapter.*")
    return "\n".join(lines)


def main():
    global FIG
    ap = argparse.ArgumentParser()
    ap.add_argument("--appendix", action="store_true")
    a = ap.parse_args()
    res_dir = ROOT / ("results_appendix" if a.appendix else "results")
    FIG = ROOT / ("figures/appendix" if a.appendix else "figures")
    FIG.mkdir(parents=True, exist_ok=True)
    tasks = ["agnews", "cnndm"] if a.appendix else ["phrasebank", "dolly", "dialogsum"]
    df = load(res_dir)
    if df.empty:
        print("no results yet")
        return
    df.drop(columns=["_raw"]).to_csv(res_dir / "summary.csv", index=False)
    tasks = [t for t in tasks if (df.task == t).any()]
    mt = main_table(df)
    md = [f"# Result tables ({'appendix: AG News / CNN-DM' if a.appendix else 'main study'})\n",
          f"Generated by `scripts/analyze.py` from {len(df)} result files.\n"]
    if not mt.empty:
        md.append("\n## Main comparison\n" + fmt_main_md(mt, tasks))
        fig_pareto(mt, tasks)
        fig_forgetting(mt, tasks)
        fig_ood(mt, tasks[0])
    fig_loss(df, tasks)
    if not a.appendix:
        md.append(lr_table())
        md.append(sota_rows(df))
        md.append(stress_section(df))
        md.append(chebi_section())
        md.append(selection_table(df, tasks))
        fig_rank(df, tasks)
        fig_efficiency_curves(df, tasks)
        fig_simplex_profile(df, tasks)
        md.append(fig_quant(df, tasks))
        fig_vtokens(df, tasks)
        fig_lowdata(df, tasks)
        md.append(bench_section())
        md.append(merge_section(df))
        md.append("\n## Detailed sweeps")
        md.append(simple_table(df, "rank_", ["task", "method", "r"], "Rank sweep"))
        md.append(simple_table(df, "target_", ["task", "method", "targets"], "Target modules"))
        md.append(simple_table(df, "vtok_", ["task", "method", "nvt"], "Virtual tokens"))
        md.append(simple_table(df, "low_", ["task", "method", "train_size"], "Low-data"))
        md.append(simple_table(df, "adapt_", ["task", "placement", "bottleneck"],
                               "Adapter placement / bottleneck"))
    out = ROOT / "report" / ("tables_appendix.md" if a.appendix else "tables.md")
    out.write_text("\n".join(x for x in md if x), encoding="utf-8")
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
