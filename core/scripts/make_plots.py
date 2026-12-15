#!/usr/bin/env python3
"""Generate all report figures from merged results CSVs.

Usage:  python3 make_plots.py <out_dir> <csv1> [csv2 ...]

Every figure the faculty expects for a PEFT comparison, derived from the fixed
results schema (run_name,dataset,task,method,rank,prefix_length,...,trainable_
params,train_min,latency_ms,peak_gpu_gb,macro_f1,exact_match,token_f1,rougeL,
validity). Multiple CSVs are concatenated and deduped by run_name (last wins),
so the merged matrix + legacy VM rows + later harvests combine cleanly.

Figures (report/figures/):
  perf_vs_params.png  — headline PEFT plot: metric vs trainable params (log-x)
  lora_rank_sweep.png — metric vs LoRA rank, mean±std over seeds, per dataset
  prefix_len_sweep.png— metric vs prefix length, per dataset
  compute.png         — train_min / peak_gpu_gb / latency_ms per method
  chebi.png           — ChEBI-20 arms with pre-registered threshold lines

Missing data is skipped, never fatal: the script runs on partial matrices so
figures can be regenerated any time during harvesting.
"""
import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")  # headless: no display on VPS/Mac CI
import matplotlib.pyplot as plt

# Primary metric per dataset (matches core/src/eval.py and the report tables)
PRIMARY = {
    "phrasebank": ("macro_f1", "Macro-F1"),
    "dolly_ie": ("exact_match", "Exact Match"),
    "dialogsum": ("rougeL", "ROUGE-L"),
    "chebi20": ("exact_match", "Exact Match"),
    "sentfin": ("macro_f1", "Macro-F1"),
}
METHOD_ORDER = ["fullft", "lora", "qlora", "prefix", "prompt", "ptuning",
                "adapter", "simplexlora"]
COLORS = {m: c for m, c in zip(METHOD_ORDER, [
    "#d62728", "#1f77b4", "#17becf", "#2ca02c", "#9467bd", "#8c564b",
    "#ff7f0e", "#e377c2"])}
# ChEBI-20 pre-registered decision bars (see report.md RQ3)
CHEBI_FAIL_BAR = 0.0395   # below = "PEFT fails, FT needed" confirmed
CHEBI_SURVIVE_BAR = 0.063  # above = PEFT survives


def load_rows(paths):
    rows = {}
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                rows[r["run_name"]] = r  # last CSV wins on duplicate run_name
    return list(rows.values())


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def mean_std(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    m = sum(vals) / len(vals)
    sd = (sum((v - m) ** 2 for v in vals) / max(1, len(vals) - 1)) ** 0.5
    return m, sd


def fig_perf_vs_params(rows, out):
    """The canonical PEFT figure: quality vs number of trainable params."""
    datasets = sorted({r["dataset"] for r in rows if r["dataset"] in PRIMARY})
    if not datasets:
        return
    fig, axes = plt.subplots(1, len(datasets),
                             figsize=(5.2 * len(datasets), 4.2), sharey=False)
    if len(datasets) == 1:
        axes = [axes]
    for ax, ds in zip(axes, datasets):
        mcol, mlabel = PRIMARY[ds]
        pts = defaultdict(list)  # method -> [(params, metric)]
        for r in rows:
            if r["dataset"] != ds:
                continue
            v, p = fnum(r.get(mcol)), fnum(r.get("trainable_params"))
            if v is not None and p:
                pts[r["method"]].append((p, v))
        for m in METHOD_ORDER:
            if m in pts:
                xs, ys = zip(*sorted(pts[m]))
                ax.scatter(xs, ys, label=m, color=COLORS[m], s=42, alpha=0.85)
        ax.set_xscale("log")
        ax.set_xlabel("trainable params (log)")
        ax.set_ylabel(mlabel)
        ax.set_title(ds)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Quality vs trainable parameters")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _sweep(rows, out, method, key, xlabel, title):
    """Metric vs a hyperparameter (rank / prefix_length), mean±std over seeds."""
    datasets = sorted({r["dataset"] for r in rows
                       if r["method"] == method and r["dataset"] in PRIMARY})
    if not datasets:
        return
    fig, axes = plt.subplots(1, len(datasets),
                             figsize=(5.2 * len(datasets), 4.2))
    if len(datasets) == 1:
        axes = [axes]
    for ax, ds in zip(axes, datasets):
        mcol, mlabel = PRIMARY[ds]
        agg = defaultdict(list)
        for r in rows:
            if r["method"] == method and r["dataset"] == ds:
                v = fnum(r.get(mcol))
                x = fnum(r.get(key))
                if v is not None and x is not None:
                    agg[x].append(v)
        xs = sorted(agg)
        ms, sds = zip(*[mean_std(agg[x]) for x in xs]) if xs else ([], [])
        if xs:
            ax.errorbar(xs, ms, yerr=sds, marker="o", capsize=4,
                        color=COLORS[method])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(mlabel)
        ax.set_title(ds)
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_compute(rows, out):
    """Efficiency story: train_min, peak_gpu_gb, latency per method (dialogsum
    where available — the biggest dataset)."""
    per = defaultdict(lambda: defaultdict(list))  # method -> col -> vals
    for r in rows:
        if r["dataset"] not in PRIMARY:
            continue
        for col in ("train_min", "peak_gpu_gb", "latency_ms"):
            v = fnum(r.get(col))
            if v is not None:
                per[r["method"]][col].append(v)
    methods = [m for m in METHOD_ORDER if m in per]
    if not methods:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, col, label in zip(axes,
                              ("train_min", "peak_gpu_gb", "latency_ms"),
                              ("train minutes", "peak GPU GB", "latency ms")):
        vals = [mean_std(per[m][col])[0] or 0 for m in methods]
        ax.bar(range(len(methods)), vals,
               color=[COLORS[m] for m in methods], alpha=0.85)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("Compute cost per method (mean over datasets/seeds)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_chebi(rows, out):
    """ChEBI-20 case study: exact match + validity per arm, with the
    pre-registered fail/survive bars from report.md (RQ3)."""
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["dataset"] != "chebi20":
            continue
        for col in ("exact_match", "validity"):
            v = fnum(r.get(col))
            if v is not None:
                per[r["method"]][col].append(v)
    methods = [m for m in METHOD_ORDER if m in per]
    if not methods:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    for ax, col, label in zip(axes, ("exact_match", "validity"),
                              ("Exact match", "RDKit validity")):
        vals = [mean_std(per[m][col])[0] or 0 for m in methods]
        ax.bar(range(len(methods)), vals,
               color=[COLORS[m] for m in methods], alpha=0.85)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3, axis="y")
        if col == "exact_match":
            ax.axhline(CHEBI_FAIL_BAR, ls="--", c="red", lw=1,
                       label=f"fail bar {CHEBI_FAIL_BAR}")
            ax.axhline(CHEBI_SURVIVE_BAR, ls="--", c="green", lw=1,
                       label=f"survive bar {CHEBI_SURVIVE_BAR}")
            ax.legend(fontsize=8)
    fig.suptitle("ChEBI-20 text→SMILES: pre-registered decision bars")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    out_dir, csvs = sys.argv[1], sys.argv[2:]
    os.makedirs(out_dir, exist_ok=True)
    rows = load_rows(csvs)
    print(f"loaded {len(rows)} unique runs from {len(csvs)} csv(s)")
    made = []
    for fn, name in [
        (fig_perf_vs_params, "perf_vs_params.png"),
        (fig_compute, "compute.png"),
        (fig_chebi, "chebi.png"),
    ]:
        p = os.path.join(out_dir, name)
        fn(rows, p)
        if os.path.exists(p):
            made.append(name)
    for method, key, fname, title in [
        ("lora", "rank", "lora_rank_sweep.png", "LoRA rank sweep"),
        ("prefix", "prefix_length", "prefix_len_sweep.png",
         "Prefix length sweep"),
    ]:
        p = os.path.join(out_dir, fname)
        _sweep(rows, p, method, key,
               "rank" if method == "lora" else "prefix length", title)
        if os.path.exists(p):
            made.append(fname)
    print("figures:", ", ".join(made) if made else "none (insufficient data)")


if __name__ == "__main__":
    main()
