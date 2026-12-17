"""Seed-42 E1 runs: zero-shot plus every method on every dataset (the models notebook 6 loads).

Uses the shared code of notebooks 1-4, so run IDs, settings and saved files are the same as notebook 4's.
Finished runs in results/runs.jsonl are skipped, so the script can be restarted after an interruption.
"""
import ctypes
import sys
import time

import pandas as pd

from project import load_shared

ns = {"display": lambda df: print(df.to_string() if isinstance(df, pd.DataFrame) else df, flush=True)}
load_shared(ns, 4)

# Keep Windows awake while this process runs (released automatically when it exits).
if sys.platform == "win32":
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

_spec, available, TRAINED_METHODS, PLANS = ns["_spec"], ns["available"], ns["TRAINED_METHODS"], ns["PLANS"]


def all_methods(dataset):
    return lambda: [_spec("E1", dataset, "zero_shot")] + [_spec("E1", dataset, m) for m in available(TRAINED_METHODS)]


# SEntFiN uses notebook 4's own "sentiment" plan (zero-shot + every method, seed 42); the other datasets get the same.
for ds in ("dolly", "dialogsum", "chebi"):
    PLANS[f"{ds}_s42"] = (all_methods(ds), f"Every method on {ds}, seed 42")

t0 = time.time()
for name in ("sentiment", "dolly_s42", "dialogsum_s42", "chebi_s42"):
    print(f"\n========== {name} ({(time.time() - t0) / 3600:.2f} h elapsed) ==========", flush=True)
    try:
        ns["run_plan"](name)
    except ns["GuardFail"] as err:
        print(f"PLAN STOPPED: {err}", flush=True)

runs = [r for r in ns["latest_runs"]() if r.get("experiment") == "E1" and r.get("seed") == 42 and r.get("kind") == "train"]
ok = sum(r["status"] == "ok" for r in runs)
print(f"\nALL DONE in {(time.time() - t0) / 3600:.2f} h: {ok} of {len(runs)} seed-42 runs ok", flush=True)
for r in runs:
    if r["status"] != "ok":
        print("  not ok:", r["run_id"], r["status"], r.get("error", "")[:200], flush=True)
