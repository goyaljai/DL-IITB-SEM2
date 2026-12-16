#!/usr/bin/env python3
"""One common metric on every dataset: Token F1 (the project's own token_f1, the Dolly metric) recomputed from the saved
test predictions of every main-comparison run (E1, chosen learning rate, no overrides). No retraining.
Outputs (in TABLES): common_token_f1.csv (mean, std over seeds, n seeds per dataset) and common_gain_recovered.csv
(% of full fine-tuning's Token-F1 gain over zero-shot, per dataset, plus the 4-dataset average).
usage: common_metric.py PROJECT_DIR RUNS_FILE TABLES_DIR   (run with /workspace/kaggle/.venv-sim/bin/python)"""
import json, os, sys, builtins, csv
import numpy as np
proj, runs_file, tables = sys.argv[1:4]
os.chdir(proj); builtins.display = lambda *a, **k: None
g = {}
for nb in ("1_data.ipynb", "2_methods.ipynb", "3_simplexlora.ipynb", "4_experiments.ipynb"):
    for c in json.load(open(nb))["cells"]:
        s = "".join(c["source"])
        if c["cell_type"] == "code" and s.startswith("# [shared]"):
            exec(compile(s, nb, "exec"), g)
runs = {}
for l in open(runs_file):
    if l.strip():
        r = json.loads(l); runs[r["run_id"]] = r
DS = ["sentfin", "dolly", "dialogsum", "chebi"]
METHODS = g["METHODS"]; LR = g["CHOSEN_LR"]
tests = {d: {e["id"]: e for e in g["load_dataset_splits"](d)["test"]} for d in DS}
vals = {}
for r in runs.values():
    if r.get("status") != "ok" or r.get("kind", "train") != "train" or r.get("experiment") != "E1" or r.get("overrides"):
        continue
    d, m = r.get("dataset"), r.get("method")
    if d not in DS or (m != "zero_shot" and r.get("lr") != LR.get(m)):
        continue
    pf = f"results/predictions/{r['run_id']}.jsonl"
    if not os.path.exists(pf):
        print("NO PRED", r["run_id"]); continue
    preds = [json.loads(l) for l in open(pf) if l.strip()]
    f1 = 100 * float(np.mean([g["token_f1"](p["answer"], tests[d][p["id"]]["target"]) for p in preds]))
    assert len(preds) == len(tests[d]), (r["run_id"], len(preds))
    vals.setdefault((m, d), {})[r["seed"]] = f1
order = ["zero_shot"] + [m for m in METHODS if m != "zero_shot"]
rows, gain = [], []
def ms(v):
    v = list(v.values()); return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")), len(v)
for m in order:
    row = dict(method=METHODS[m]["label"], key=m)
    for d in DS:
        mean, sd, n = ms(vals[(m, d)]) if (m, d) in vals else (float("nan"),) * 3
        row.update({f"{d}_mean": mean, f"{d}_std": sd, f"{d}_seeds": n})
    rows.append(row)
by = {r["key"]: r for r in rows}
for r in rows:
    if r["key"] == "zero_shot": continue
    gr = dict(method=r["method"], key=r["key"])
    for d in DS:
        zs, ft = by["zero_shot"][f"{d}_mean"], by["full_ft"][f"{d}_mean"]
        gr[d] = 100 * (r[f"{d}_mean"] - zs) / (ft - zs)
    gr["average"] = float(np.mean([gr[d] for d in DS]))
    gain.append(gr)
os.makedirs(tables, exist_ok=True)
for name, data in (("common_token_f1", rows), ("common_gain_recovered", gain)):
    with open(f"{tables}/{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0].keys())); w.writeheader(); w.writerows(data)
for r in rows:
    print(f"{r['method']:28s}", "  ".join(f"{r[d+'_mean']:6.2f}±{r[d+'_std']:5.2f}({r[d+'_seeds']})" for d in DS))
for r in gain:
    print(f"{r['method']:28s}", "  ".join(f"{r[d]:6.1f}" for d in DS + ['average']))
