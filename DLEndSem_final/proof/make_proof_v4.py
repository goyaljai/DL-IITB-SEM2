#!/usr/bin/env python3
"""Build results_v4/PROOF.md (SEntFiN). Run with /workspace/kaggle/.venv-sim/bin/python from /workspace/nb5run/project_v4."""
import json, os, csv, builtins, collections
builtins.display = lambda *a, **k: None
R = "/workspace/nb5run/results_v4"
RUNS = "/workspace/runpod/v4/runs_final_v4.jsonl"
g = {}
for nb in ("1_data.ipynb", "2_methods.ipynb", "3_simplexlora.ipynb", "4_experiments.ipynb"):
    for c in json.load(open(nb))["cells"]:
        s = "".join(c["source"])
        if c["cell_type"] == "code" and s.startswith("# [shared]"):
            exec(compile(s, nb, "exec"), g)
g["available"] = lambda ms: list(ms)   # count QLoRA slots too (this box has no GPU; the runs were on GPUs)
allrecs = [json.loads(l) for l in open(RUNS) if l.strip()]
runs = g["latest_runs"](RUNS)
by = {r["run_id"]: r for r in runs}
pred_ids = json.load(open("/workspace/nb5run/results_v3/drive_pred_ids.json"))
PRED_FOLDER = "https://drive.google.com/drive/folders/1wHhlu7Q7yHw6ngi5b0Z1gj1FRdjPhSRO"
recomp = {row["run_id"]: row for row in csv.DictReader(open(f"{R}/recompute.csv"))}
def link(name):
    i = pred_ids.get(name)
    return f"[{name}](https://drive.google.com/file/d/{i}/view)" if i else (f"results/predictions/{name}" if os.path.exists(f"results/predictions/{name}") else name)
def metric(r):
    if r.get("kind") == "train" and r.get("test"):
        p = g["DATASETS"][r["dataset"]]["primary"]; return f"{p} {r['test'][p]:.2f}"
    if r.get("kind") == "train" and (r.get("overrides") or {}).get("memory_only"):
        return f"peak {r.get('peak_mem_allocated_mb') or 0:.0f} MB" if r.get("status") == "ok" else str(r.get("status"))
    if r.get("kind") == "speed" and r.get("speed"):
        u = r["speed"]["unmerged"]["bs1"]; return f"answer {u['answer_ms']:.0f} ms (bs1, unmerged)"
    if r.get("kind") == "forgetting" and r.get("probes"):
        return "probes: " + ", ".join(f"{k} {list(v.values())[0]:.1f}" for k, v in r["probes"].items())
    return ""
L = ["# PROOF: DL end-sem PEFT project (Flan-T5-small), results v4 (sentiment = SEntFiN 1.0)", "",
     "Generated 15 Dec 2026 (Bangkok) from runs_final_v4.jsonl = runs_final_v3.jsonl without its PhraseBank and forgetting records, plus every record of the v4 RunPod pods (SEntFiN reruns, DialogSum and ChEBI-20 extra seeds, new forgetting probes). Old run files are unchanged.",
     f"Prediction files: v3 runs in Drive folder {PRED_FOLDER}; v4 runs in the repo (results/predictions/) and in predictions_v4.zip in the Drive final_outputs_v4 folder. Every score below was produced by the project notebooks' own code (the unchanged `# [shared]` cells of notebooks 1-4).", ""]
L += ["## 1. Every scheduled run, per plan", ""]
summary = []
for p in ["H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8", "H9a", "H9b", "H9c", "H9d", "H9e"]:
    specs, waiting = g["resolve_plan"](p, runs)
    ex = [s for s in specs if s["run_id"] in by and g["is_finished"](by[s["run_id"]])]
    summary.append((p, len(specs) + len(waiting), len(ex), sum(by[s["run_id"]].get("status") == "ok" for s in ex), len(waiting)))
    L += [f"### {p}: {g['PLANS'][p][1]}", "", "| run_id | lr | seed | steps | GPU | status | result | predictions |", "|---|---|---|---|---|---|---|---|"]
    for s in specs:
        r = by.get(s["run_id"])
        if not r:
            L.append(f"| {s['run_id']} | | | | | NOT RUN | | |"); continue
        pf = r["run_id"] + ".jsonl"
        mk = " (marker, see section 4)" if (r.get("v3_marker") or r.get("excluded_v2")) else ""
        L.append(f"| {r['run_id']} | {r.get('lr') if r.get('lr') is not None else ''} | {r.get('seed')} | {r.get('steps', '')} | {(r.get('env') or {}).get('gpu', '')} | "
                 f"{r.get('status')}{mk} | {metric(r)} | {link(pf)} |")
    for w in waiting: L.append(f"| (waiting) {w} | | | | | NOT RUN | | |")
    L.append("")
planned = set()
for p in g["PLANS"]:
    if p == "smoke": continue
    planned |= {s["run_id"] for s in g["resolve_plan"](p, runs)[0]}
extra = [r for r in allrecs if r.get("experiment") != "SMOKE" and r["run_id"] not in planned]
seen = set(); extra = [r for r in extra if not (r["run_id"] in seen or seen.add(r["run_id"]))]
L += ["### Follow-up, replacement and diverged runs (outside the plans' final spec lists)", "", "| run_id | plan tag | lr | seed | GPU | status | result | predictions |", "|---|---|---|---|---|---|---|---|"]
for r in sorted(extra, key=lambda r: r["run_id"]):
    pf = r["run_id"] + ".jsonl"
    L.append(f"| {r['run_id']} | {r.get('plan', '')} | {r.get('lr', '')} | {r.get('seed')} | {(r.get('env') or {}).get('gpu', '')} | {r.get('status')} | {metric(r) or (r.get('error') or '')[:80]} | {link(pf)} |")
L += ["", "### Slot counts (scheduled = executed)", "", "| plan | scheduled | executed | ok | not runnable |", "|---|---|---|---|---|"]
L += [f"| {p} | {a} | {b} | {c} | {d} |" for p, a, b, c, d in summary]
L.append("")
rows = list(recomp.values()); cnt = collections.Counter(r["status"] for r in rows)
L += ["## 2. Scores recomputed from the saved prediction files", "",
      f"Every ok training run with a test score: **{len(rows)} runs; " + ", ".join(f"{k}: {v}" for k, v in cnt.items()) + "**. Full table: `recompute.csv`.",
      "Classification: Macro-F1 from the answers with the project's label mapping. Extraction: token F1. Summaries and molecules: ROUGE-L (best over references).", "",
      "| run_id | metric | logged | recomputed | diff |", "|---|---|---|---|---|"]
for r in rows:
    rc = float(r["recomputed"]) if r["recomputed"] else float("nan")
    L.append(f"| {r['run_id']} | {r['metric']} | {float(r['logged']):.4f} | {rc:.4f} | {(r['diff'][:9]) if r['diff'] else r['status']} |")
L.append("")
L += ["## 3. Forced re-training for the forgetting probes", "",
      "The full fine-tuning models of Dolly, DialogSum and ChEBI-20 (seed 42) were not stored (294 MB each), so pod v4-fg re-trained them with the same code, config and seed before the forgetting probes. Those re-trainings share their run_id with the reported run, so they are not in runs_final_v4.jsonl; the reported scores stay the original ones.", ""]
L += ["## 4. Excluded or replaced runs, and why", "", "| run_id | what happened | how it is counted |", "|---|---|---|"]
for r in allrecs:
    if r.get("v3_marker") == "executed_diverged":
        L.append(f"| {r['run_id']} | executed; {r.get('error')} | executed and diverged at lr 0.01; the slot is reported with the lr 0.003 run |")
    if r.get("v3_marker") == "executed_ok_excluded_from_lr_selection":
        L.append(f"| {r['run_id']} | executed fine (PhraseBank test macro-F1 70.73) | excluded from learning-rate selection only: lr 0.01 diverged on the three generation datasets, so prefix uses lr 0.003 everywhere |")
L += ["| E5_sentfin_prompt_min200_n128_lr0.003_s43, E5_sentfin_prompt_min200_n512_lr0.003_s42 | executed; training loss did not go down (guard) | reported as guard_failed; the low-data mean for those Prompt-Tuning cells uses the remaining seeds |",
      "| E1_*_prefix_lr0.001_* (9 runs) | executed; the alternative learning rate in the prefix lr 0.001 vs 0.003 comparison | kept in runs.jsonl, not reported (0.003 had the better mean validation score) |",
      "| H8 speed runs whose trained model file was not on the pod | timed with an untrained model of identical architecture | speed does not depend on weight values; labelled STAND-IN in the pod log |", ""]
open(f"{R}/PROOF.md", "w").write("\n".join(L) + "\n")
print("PROOF.md lines", len(L)); print(summary)
