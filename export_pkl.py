"""Writes a .pkl copy of every saved model in artifacts/ to exports/pkl/, plus all_runs.pkl with every run record.

Each model .pkl is a plain dict (method, dataset, experiment, seed, overrides, hp, base_model, run_id, test, state) with the
weights as NumPy float32 arrays, so it opens with pickle and NumPy alone. Files already up to date are skipped.
"""
import json
import pickle
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
ART, OUT = ROOT / "artifacts", ROOT / "exports" / "pkl"
OUT.mkdir(parents=True, exist_ok=True)

runs = {}
for line in (ROOT / "results" / "runs.jsonl").read_text(encoding="utf-8").splitlines():
    if line.strip():
        r = json.loads(line)
        runs[r["run_id"]] = r

written = skipped = 0
for pt in sorted(ART.glob("*.pt")):
    out = OUT / f"{pt.stem}.pkl"
    if out.exists() and out.stat().st_mtime >= pt.stat().st_mtime:
        skipped += 1
        continue
    saved = torch.load(pt, map_location="cpu", weights_only=False)
    r = runs.get(pt.stem, {})
    with open(out, "wb") as f:
        pickle.dump(dict(method=saved["method"], dataset=r.get("dataset"), experiment=r.get("experiment"), seed=r.get("seed"),
                         overrides=r.get("overrides"), hp=saved["hp"], base_model="google/flan-t5-small", run_id=pt.stem,
                         test=r.get("test"), state={k: v.detach().float().numpy() for k, v in saved["state"].items()}),
                    f, protocol=pickle.HIGHEST_PROTOCOL)
    written += 1
    print(f"wrote {out.name} ({out.stat().st_size / 2**20:.1f} MB)", flush=True)

with open(OUT / "all_runs.pkl", "wb") as f:
    pickle.dump(list(runs.values()), f, protocol=pickle.HIGHEST_PROTOCOL)
print(f"done: {written} written, {skipped} already up to date, all_runs.pkl has {len(runs)} runs")
