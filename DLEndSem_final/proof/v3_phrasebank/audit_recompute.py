#!/usr/bin/env python3
"""Recompute every reported test score from its saved prediction file with the project's own compute_metrics.
usage: audit_recompute.py PROJECT_DIR RUNS_FILE OUT_CSV  (run with /workspace/kaggle/.venv-sim/bin/python)"""
import json, os, sys, csv, builtins
proj, runs_file, out = sys.argv[1:4]
os.chdir(proj)
builtins.display = lambda *a, **k: None
g = {}
for nb in ("1_data.ipynb", "2_methods.ipynb"):
    for c in json.load(open(nb))["cells"]:
        s = "".join(c["source"])
        if c["cell_type"] == "code" and s.startswith("# [shared]"):
            exec(compile(s, nb, "exec"), g)
recs = list({json.loads(l)["run_id"]: json.loads(l) for l in open(runs_file) if l.strip()}.values())
cache, rows = {}, []
for r in recs:
    if r.get("kind") != "train" or r.get("status") != "ok" or not r.get("test"):
        continue
    d = r["dataset"]; cfg = g["DATASETS"][d]; prim = cfg["primary"]
    pf = os.path.join("results/predictions", r["run_id"] + ".jsonl")
    row = dict(run_id=r["run_id"], dataset=d, metric=prim, logged=r["test"][prim], pred_file=os.path.basename(pf))
    if not os.path.exists(pf):
        row.update(recomputed="", diff="", status="NO_PRED_FILE"); rows.append(row); continue
    if d not in cache:
        cache[d] = {e["id"]: e for e in g["load_dataset_splits"](d)["test"]}
    preds = [json.loads(l) for l in open(pf) if l.strip()]
    lim = (r.get("overrides") or {}).get("limit_eval")
    try:
        ex = [cache[d][p["id"]] for p in preds]
        m, _ = g["compute_metrics"](cfg["task"], [p["answer"] for p in preds], ex, cfg.get("labels")) if cfg["task"] != "generation" else (None, None)
        if cfg["task"] == "generation":   # primary rougeL only (BLEU needs SciBERT, not the reported metric)
            per = [g["rouge_best"](p["answer"], e["refs"]) for p, e in zip(preds, ex)]
            val = 100 * sum(s["rougeL"] for s in per) / len(per)
        else:
            val = m[prim]
        diff = val - r["test"][prim]
        row.update(recomputed=val, diff=diff, n=len(preds), status="MATCH" if abs(diff) < 1e-6 else "MISMATCH")
    except KeyError as e:
        row.update(recomputed="", diff="", status=f"ID_MISSING {e}")
    rows.append(row)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["run_id", "dataset", "metric", "logged", "recomputed", "diff", "n", "pred_file", "status"])
    w.writeheader(); w.writerows(rows)
from collections import Counter
print(len(rows), Counter(x["status"].split()[0] for x in rows))
for x in rows:
    if x["status"] != "MATCH": print(x)
