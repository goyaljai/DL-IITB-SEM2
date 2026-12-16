"""Write a complete but FAKE results log (every plan, QLoRA included) to test notebook 5 locally.

Usage: python fake_results.py   -> writes .nbsrc/fake_outputs/results/...
The numbers are invented; they only need the same structure as real runs.
"""

import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "fake_outputs"
os.environ["PEFT_OUTPUT_DIR"] = str(OUT)
os.chdir(HERE.parent)

import shutil
shutil.rmtree(OUT, ignore_errors=True)

ns = {"display": print, "__name__": "fake"}
for nb in ("1_data.ipynb", "2_methods.ipynb", "3_simplexlora.ipynb", "4_experiments.ipynb"):
    for cell in json.load(open(nb))["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and source.startswith("# [shared]"):
            exec(compile(source, nb, "exec"), ns)
ns["available"] = lambda methods: list(methods)   # pretend there is a GPU so QLoRA appears

rng = random.Random(0)
ZS = dict(phrasebank=45.0, dolly=30.0, dialogsum=20.0, chebi=5.0, sst2=88.0)
FT = dict(phrasebank=85.0, dolly=60.0, dialogsum=38.0, chebi=40.0)
QUALITY = dict(zero_shot=0.0, full_ft=1.0, lora=0.93, dora=0.94, qlora=0.91, simplexlora=0.94, prefix=0.7, prompt=0.4,
               ptuning=0.6, adapter=0.92, ia3=0.85, lora_prefix=0.9, lora_adapter=0.95, lora_ah=0.93, prefix_ah=0.75)
NAMES = ([f"encoder.block.{i}.layer.0.SelfAttention.{m}" for i in range(8) for m in "qv"]
         + [f"decoder.block.{i}.layer.0.SelfAttention.{m}" for i in range(8) for m in "qv"]
         + [f"decoder.block.{i}.layer.1.EncDecAttention.{m}" for i in range(8) for m in "qv"])


def metrics(dataset, score):
    score = max(0.0, min(100.0, score))
    if dataset in ("phrasebank", "tweets"):
        return dict(macro_f1=score, accuracy=min(100, score + 3), invalid_rate=0.0)
    if dataset == "sst2":
        return dict(macro_f1=score, accuracy=score, invalid_rate=0.0)
    if dataset == "dolly":
        return dict(token_f1=score, exact_match=score / 2, rougeL=score)
    out = dict(rouge1=score + 10, rouge2=max(0, score - 10), rougeL=score, mean_answer_words=20.0)
    if dataset == "chebi":
        out.update(bleu2=score * 0.8, bleu4=score * 0.5)
    return out


def train_score(spec):
    m, d, ov = spec["method"], spec["dataset"], spec["overrides"]
    q = QUALITY[m]
    if d == "chebi" and m not in ("full_ft", "zero_shot"):
        q *= 0.6
    if spec["experiment"] == "E2":
        q = min(1.0, q * (1 + 0.05 * ov["rank"] ** 0.5)) if d == "chebi" else q * (0.9 + 0.02 * min(ov["rank"], 5))
        if ov.get("targets") == "all":
            q = min(1.0, q + 0.2)
    if "num_virtual_tokens" in ov:
        q *= {5: 0.8, 50: 1.05, 100: 1.0}[ov["num_virtual_tokens"]]
    if "train_size" in ov:
        q *= {32: 0.3, 128: 0.6, 512: 0.85}[ov["train_size"]] * (1.2 if m in ("lora", "ia3") else 1)
    if m != "zero_shot" and spec["lr"] is not None:
        grid = ns["METHODS"][m]["lr_grid"]
        q *= 1.0 if spec["lr"] == grid[1] else 0.95
    return ZS[d] + q * (FT[d] - ZS[d]) + rng.gauss(0, 1.0)


def trainable(spec):
    m, ov = spec["method"], spec["overrides"]
    if "rank" in ov:
        per = 896 if ov.get("targets", "qv") == "qv" else 1408 * 7
        return 48 * ov["rank"] * per
    return ns["EXPECTED_TRAINABLE"][m] - (rng.randint(0, 20) * 896 if m == "simplexlora" else 0)


def fake_executor(spec, log=print):
    record = {k: spec[k] for k in ("run_id", "plan", "experiment", "kind", "dataset", "method", "lr", "seed", "overrides")}
    # one rank-study run lands on another GPU, to exercise notebook 5's GPU filter
    gpu = "NVIDIA L4" if spec["experiment"] == "E2" and spec["overrides"].get("rank") == 64 else "Tesla T4"
    record.update(status="ok", wall_seconds=60.0, env=dict(gpu=gpu))
    m, d, ov = spec["method"], spec["dataset"], spec["overrides"]
    if spec["kind"] == "train":
        if ov.get("memory_only"):
            base = dict(full_ft=1500, lora=700, qlora=520)[m]
            if m == "full_ft" and ov["batch_size"] == 32:
                record.update(status="oom", error="CUDA out of memory (fake)")
                return record
            record.update(peak_mem_allocated_mb=base + 90 * ov["batch_size"], seconds_per_step=0.3, train_seconds=30.0)
            return record
        score = ZS[d] + rng.gauss(0, 0.3) if m == "zero_shot" else train_score(spec)
        n = trainable(spec)
        record.update(trainable_params=n, total_params=76_961_152 + (0 if m in ("full_ft", "zero_shot") else n),
                      best_val=score + 1, val=metrics(d, score + 1), test=metrics(d, score))
        record["pct_trainable"] = 100 * n / record["total_params"]
        if m != "zero_shot":
            record.update(peak_mem_allocated_mb=3000 if m == "full_ft" else 1500, train_seconds=600.0,
                          seconds_per_step=0.2, steps=1215, best_epoch=4)
        if m == "simplexlora":
            ranks = {name: 0 for name in NAMES}
            for _ in range(370):
                ranks[rng.choice(NAMES[:40])] += 1
            record.update(simplex_ranks=ranks, simplex_total_rank=sum(ranks.values()), simplex_search_seconds=20.0)
        if spec["ood"]:
            record["ood"] = metrics("tweets", score - 10 - rng.random() * 5)
        if ns["should_save"](spec):
            record.update(artifact=f"{spec['run_id']}.pt", artifact_mb=308.0 if m == "full_ft" else n * 4 / 2**20)
        if not ov.get("memory_only") and m != "zero_shot" and d in ("dialogsum", "chebi"):
            ns["PREDICTIONS_DIR"].mkdir(parents=True, exist_ok=True)
            with open(ns["PREDICTIONS_DIR"] / f"{spec['run_id']}.jsonl", "w") as f:
                for i in range(50):
                    f.write(json.dumps(dict(id=str(i), answer="x", refs=["x"], score=score + rng.gauss(0, 10))) + "\n")
    elif spec["kind"] == "forgetting":
        probes = {"sst2": metrics("sst2", ZS["sst2"] - (0 if m == "zero_shot" else rng.random() * 10))}
        for task in ns["DATASETS"]:
            if task != spec["source"]["dataset"]:
                probes[task] = metrics(task, ZS[task] - (0 if m == "zero_shot" else rng.random() * 8))
        record.update(source_run=spec["source"]["run_id"], probes=probes)
    else:
        slow = {"zero_shot": 1.0, "prefix": 1.2, "prompt": 1.1, "ptuning": 1.1, "adapter": 1.15}.get(m, 1.08)
        timing = lambda f: dict(bs1=dict(answer_ms=40 * f, forward_ms=10 * f, answers_per_s=25 / f, mean_tokens=4),
                                bs16=dict(answer_ms=80 * f, forward_ms=30 * f, answers_per_s=200 / f, mean_tokens=4))
        speed = {"unmerged": timing(slow)}
        if m != "zero_shot":
            speed["base"] = timing(1.02)
        if m in ns["MERGEABLE"] and m != "qlora":
            speed["merged"] = timing(1.12 if m in ("lora_prefix", "lora_adapter") else 1.01)
        if m == "qlora":
            speed["unmerged"] = timing(1.6)
            speed["merged_fp32_base"] = timing(1.0)
        record.update(source_run=spec["source"]["run_id"], speed=speed)
    return record


for name in ns["PLANS"]:
    if name != "smoke":
        ns["run_plan"](name, executor=fake_executor, quiet=True)
runs = ns["latest_runs"]()
print(f"wrote {len(runs)} fake runs to {ns['RUNS_FILE']}")
