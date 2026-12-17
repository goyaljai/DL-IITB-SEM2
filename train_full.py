"""Remaining runs after train_seed42.py: seeds 43 and 44 for every method on every dataset, then the side studies.

Same shared code and run IDs as notebook 4. Finished runs in results/runs.jsonl are skipped, so the script can
be stopped and restarted at any time; the seed runs come first so the main table is completed before the studies.
"""
import ctypes
import sys
import time

import pandas as pd

from project import load_shared

ns = {"display": lambda df: print(df.to_string() if isinstance(df, pd.DataFrame) else df, flush=True)}
load_shared(ns, 4)

if sys.platform == "win32":
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

_spec, available, TRAINED_METHODS, PLANS, SEEDS = ns["_spec"], ns["available"], ns["TRAINED_METHODS"], ns["PLANS"], ns["SEEDS"]


# Save the weights of every trained run (notebook 4 keeps only seed-42 E1 models); memory-only runs have nothing to save.
def save_all(spec):
    return spec["method"] != "zero_shot" and not spec["overrides"].get("memory_only")


ns["should_save"] = save_all


def backfill():
    # Training runs that finished before save_all was switched on and so have no saved weights: run them again.
    specs = []
    for r in ns["latest_runs"]():
        if (r.get("kind") == "train" and r.get("status") == "ok" and not r.get("artifact") and r.get("method") != "zero_shot"
                and not (r.get("overrides") or {}).get("memory_only")):
            spec = _spec(r["experiment"], r["dataset"], r["method"], lr=r["lr"], seed=r["seed"], overrides=r.get("overrides") or {})
            specs.append(spec)
    return specs


PLANS["backfill"] = (backfill, "Re-run finished runs that have no saved weights")

for ds in ("dialogsum", "chebi"):
    PLANS[f"{ds}_repeats"] = ((lambda d: lambda: [_spec("E1", d, m, seed=s) for m in available(TRAINED_METHODS)
                                                  for s in SEEDS[1:]])(ds), f"Every method on {ds}, seeds 43 and 44")

ORDER = [
    # runs finished before weights were saved for every run
    "backfill",
    # main table: seeds 43 and 44 (notebook 4's own plans for SEntFiN and Dolly)
    "sentiment_repeats", "extraction", "dialogsum_repeats", "chebi_repeats",
    # side studies
    "molecule_pilot", "memory", "virtual_tokens", "rank", "low_data", "latency", "forgetting",
]

if len(sys.argv) > 1:                 # optional: run only the named plans, e.g. python train_full.py rank low_data
    ORDER = sys.argv[1:]

t0 = time.time()
for name in ORDER:
    print(f"\n========== {name} ({(time.time() - t0) / 3600:.2f} h elapsed) ==========", flush=True)
    try:
        ns["run_plan"](name, force=(name == "backfill"))
    except ns["GuardFail"] as err:
        print(f"PLAN STOPPED: {err}", flush=True)
    except Exception as err:
        print(f"PLAN FAILED: {name}: {type(err).__name__}: {err}", flush=True)

runs = ns["latest_runs"]()
ok = sum(r.get("status") == "ok" for r in runs)
print(f"\nALL DONE in {(time.time() - t0) / 3600:.2f} h: {ok} of {len(runs)} logged runs ok", flush=True)
for r in runs:
    if not ns["is_finished"](r):
        print("  not ok:", r["run_id"], r.get("status"), (r.get("error") or "")[:200], flush=True)
