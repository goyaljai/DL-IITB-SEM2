"""Generate markdown results tables for report.md from results CSVs.
Reads core/results/results.csv plus any core/results/results-*.csv session files
(merged, deduped by run_name, last wins). Prints markdown tables to stdout.
Usage: python core/scripts/fill_report.py  (from repo root)
"""
import glob, io, os
import pandas as pd

METRIC = {"phrasebank": "macro_f1", "dolly_ie": "token_f1",
          "dialogsum": "rougeL", "chebi20": "validity",
          "sentfin": "macro_f1"}


def load_results():
    frames = []
    for path in sorted(glob.glob("core/results/results*.csv")):
        frames.append(pd.read_csv(path))
    if not frames:
        raise SystemExit("no results files found")
    df = pd.concat(frames, ignore_index=True)
    return df.drop_duplicates(subset="run_name", keep="last")


def main():
    df = load_results()
    print(f"total runs: {len(df)}\n")
    for ds, metric in METRIC.items():
        sub = df[df.dataset == ds]
        if len(sub) == 0:
            continue
        cols = ["run_name", "method", "rank", "prefix_length", "bottleneck",
                "trainable_params", metric, "peak_gpu_gb", "train_min",
                "latency_ms"]
        cols = [c for c in cols if c in sub.columns]
        sub = sub[cols].sort_values(["method", "trainable_params"])
        sub[metric] = sub[metric].astype(float).round(4)
        print(f"### {ds} ({metric})\n")
        try:
            print(sub.to_markdown(index=False), "\n")
        except ImportError:  # tabulate missing — plain print still works
            print(sub.to_string(index=False), "\n")

    # H3: stability across seeds at r in {1,2} for lora family
    stab = df[df.method.isin(["lora", "qlora", "simplexlora"]) & df["rank"].isin([1, 2])]
    if len(stab):
        print("### H3 stability (mean +/- std across seeds)\n")
        for (ds, method, rank), grp in stab.groupby(["dataset", "method", "rank"]):
            metric = METRIC.get(ds)
            vals = grp[metric].astype(float)
            if len(vals) > 1:
                print(f"| {ds} | {method} | r={rank} | {vals.mean():.4f} +/- {vals.std():.4f} | {len(vals)} seeds |")


if __name__ == "__main__":
    main()
