"""Experiment grid. Each run is a subprocess (clean GPU state); finished runs are skipped,
so the script can be stopped and resumed at any time.

    python scripts/run_all.py --group smoke        # 2-minute check that every method works
    python scripts/run_all.py --group main         # main comparison table
    python scripts/run_all.py --group all          # everything in the report
    python scripts/run_all.py --group rank --dry   # just print the commands

Groups map to the individual contributions in the report:
    main      shared baseline table (all members)
    rank      M1  LoRA rank sweep, target modules, SimplexLoRA vs LoRA
    quant     M2  QLoRA / quantisation on Flan-T5-base
    vtokens   M3  soft-prompt length sweep (prefix / prompt / p-tuning)
    lowdata   M4  low-resource regime
    adapters  M4  adapter placement / bottleneck size
(forgetting + OOD numbers are collected inside every main run via --cross_task / --ood)
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKS = ["phrasebank", "dolly", "dialogsum"]
SEEDS = {"phrasebank": [42, 43, 44], "dolly": [42, 43, 44], "dialogsum": [42]}
MAIN_METHODS = ["zeroshot", "full", "lora", "dora", "lora_custom", "simplex", "qlora_small",
                "prefix", "prompt", "ptuning", "ia3", "adapter", "lora+prefix", "lora+adapter"]


def R(name, **kw):
    return name, kw


def method_kw(m):
    if m == "qlora_small":
        return {"method": "qlora"}
    return {"method": m}


def group_smoke():
    for t in TASKS:
        for m in MAIN_METHODS:
            yield R(f"smoke_{t}_{m}", task=t, train_size=64, max_steps=10, min_steps=10,
                    test_size=32, latency=0, ood=0, out_dir=str(ROOT / "results_smoke"),
                    **method_kw(m))


# LR selection was done once on the AG News validation split (appendix) and transferred
LR_GRID = {"full": [1e-4, 3e-4, 1e-3], "lora": [3e-4, 1e-3, 3e-3], "dora": [3e-4, 1e-3, 3e-3],
           "prefix": [3e-3, 1e-2, 3e-2, 1e-1], "prompt": [3e-2, 1e-1, 3e-1],
           "ptuning": [3e-4, 1e-3, 3e-3, 1e-2], "ia3": [1e-3, 3e-3, 1e-2],
           "adapter": [3e-4, 1e-3, 3e-3], "lora+prefix": [1e-3, 3e-3, 1e-2]}


def group_lr():
    for m, lrs in LR_GRID.items():
        for lr in lrs:
            yield R(f"lr_agnews_{m}_{lr:g}", task="agnews", method=m, lr=lr, train_size=5000,
                    eval_split="validation", ood=0, latency=0, out_dir=str(ROOT / "results_lr"))


def group_main():
    for t in TASKS:
        for m in MAIN_METHODS:
            for s in SEEDS[t]:
                if m == "zeroshot" and s != 42:
                    continue
                yield R(f"main_{t}_{m}_s{s}", task=t, seed=s, cross_task=int(s == 42),
                        save_adapter=int(s == 42 and t == "phrasebank"), **method_kw(m))


def group_rank():
    ranks = {"phrasebank": ([1, 2, 4, 16, 32, 64], [1, 2, 4, 16]),
             "dolly": ([1, 4, 16], [1, 4]), "dialogsum": ([1, 4, 16], [1, 4])}
    for t in TASKS:
        lora_r, simplex_r = ranks[t]
        for r in lora_r:
            yield R(f"rank_{t}_lora_r{r}", task=t, method="lora", r=r)
        for r in simplex_r:
            yield R(f"rank_{t}_simplex_r{r}", task=t, method="simplex", r=r)
            yield R(f"rank_{t}_lora_custom_r{r}", task=t, method="lora_custom", r=r)
        for tm, tag in [("q,k,v,o", "attn"), ("q,k,v,o,wi_0,wi_1,wo", "all")]:
            if t != "phrasebank" and tag == "attn":
                continue
            yield R(f"target_{t}_lora_{tag}", task=t, method="lora", target_modules=tm)
            yield R(f"target_{t}_simplex_{tag}", task=t, method="simplex", target_modules=tm)
            if t == "phrasebank":
                yield R(f"target_{t}_lora_custom_{tag}", task=t, method="lora_custom",
                        target_modules=tm)


def group_quant():
    base = "google/flan-t5-base"
    variants = {"phrasebank": ["zeroshot", "lora_bf16", "qlora_nf4", "qlora_fp4", "qlora_int8",
                               "qlora_nf4_nodq", "full"],
                "dialogsum": ["zeroshot", "lora_bf16", "qlora_nf4"],
                "dolly": ["zeroshot", "lora_bf16", "qlora_nf4"]}
    for t in TASKS:
        for v in variants[t]:
            kw = dict(task=t, model=base)
            if v == "zeroshot":
                kw["method"] = "zeroshot"
            elif v == "lora_bf16":
                kw["method"] = "lora"
            elif v == "full":
                kw.update(method="full", lr=3e-4)
            else:
                q = v.split("_")[1]
                kw.update(method="qlora", quant=q, double_quant=int(not v.endswith("nodq")))
            yield R(f"quant_{t}_base_{v}", **kw)


def group_vtokens():
    for m in ["prefix", "prompt", "ptuning"]:
        for n in ([5, 10, 50, 100] if m != "ptuning" else [5, 100]):
            yield R(f"vtok_phrasebank_{m}_{n}", task="phrasebank", method=m, num_virtual_tokens=n)
    for t in ["dolly", "dialogsum"]:
        for n in [5, 100]:
            yield R(f"vtok_{t}_prefix_{n}", task=t, method="prefix", num_virtual_tokens=n)
    yield R("vtok_phrasebank_prefix_proj", task="phrasebank", method="prefix", prefix_projection=1)
    # the MLP re-parameterisation diverges at the plain-prefix LR (0.1): also try a small LR
    yield R("vtok_phrasebank_prefix_proj_lr1e-3", task="phrasebank", method="prefix",
            prefix_projection=1, lr=1e-3)


def group_lowdata():
    for n in [50, 100, 500, 1000]:
        for m in ["full", "lora", "simplex", "prefix", "prompt", "ia3", "adapter"]:
            yield R(f"low_phrasebank_{m}_n{n}", task="phrasebank", method=m, train_size=n)
    for n in [100, 500]:
        for m in ["full", "lora", "prefix"]:
            yield R(f"low_dolly_{m}_n{n}", task="dolly", method=m, train_size=n)
    for n in [500, 2000]:
        for m in ["full", "lora", "prefix", "adapter"]:
            yield R(f"low_dialogsum_{m}_n{n}", task="dialogsum", method=m, train_size=n)


def group_adapters():
    yield R("adapt_phrasebank_attn_ffn", task="phrasebank", method="adapter",
            adapter_placement="attn_ffn")
    for b in [8, 256]:
        yield R(f"adapt_phrasebank_b{b}", task="phrasebank", method="adapter", bottleneck=b)
    yield R("adapt_dialogsum_attn_ffn", task="dialogsum", method="adapter",
            adapter_placement="attn_ffn")


def group_stress():
    """LoRA failure case: knowledge injection. Memorise N random facts (agent -> passcode);
    recall is measured on the same N facts. 100 epochs (calibrated: at 20 epochs even full
    fine-tuning recalls only 2.6% of 500 facts). Full FT vs LoRA at several ranks vs (IA)^3."""
    yield R("stress_facts_zeroshot_n2000", task="facts", method="zeroshot", train_size=2000)
    for n in [500, 2000]:
        yield R(f"stress_facts_full_n{n}", task="facts", method="full", train_size=n, epochs=100)
        for r in [1, 8, 64]:
            yield R(f"stress_facts_lora_r{r}_n{n}", task="facts", method="lora", r=r,
                    train_size=n, epochs=100)
        yield R(f"stress_facts_ia3_n{n}", task="facts", method="ia3", train_size=n, epochs=100)
    # fairness checks: is LoRA only failing because of its LR or because it skips the FFN?
    yield R("stress_facts_lora_r64_lr1e-2_n500", task="facts", method="lora", r=64,
            train_size=500, epochs=100, lr=1e-2)
    yield R("stress_facts_lora_r64_all_n500", task="facts", method="lora", r=64,
            train_size=500, epochs=100, target_modules="q,k,v,o,wi_0,wi_1,wo")


def group_chebi():
    """LoRA failure case on real data (ChEBI-20). Text -> SMILES needs a new output 'language';
    SMILES -> text (English output) is the contrast."""
    yield R("chebi_gen_zeroshot", task="chebi_gen", method="zeroshot")
    yield R("chebi_gen_full", task="chebi_gen", method="full")
    yield R("chebi_gen_lora_r8", task="chebi_gen", method="lora", r=8)
    yield R("chebi_gen_lora_r64_all", task="chebi_gen", method="lora", r=64,
            target_modules="q,k,v,o,wi_0,wi_1,wo")
    yield R("chebi_gen_ia3", task="chebi_gen", method="ia3")
    yield R("chebi_gen_prefix", task="chebi_gen", method="prefix")
    yield R("chebi_cap_zeroshot", task="chebi_cap", method="zeroshot")
    yield R("chebi_cap_full", task="chebi_cap", method="full")
    yield R("chebi_cap_lora_r8", task="chebi_cap", method="lora", r=8)


def group_sota():
    """DialogSum re-runs that also log ROUGE averaged over the 3 references
    (the protocol of Chen et al., 2021), for a like-for-like SOTA comparison."""
    for m in ["zeroshot", "full", "lora", "simplex", "prefix"]:
        yield R(f"sota_dialogsum_{m}", task="dialogsum", method=m, latency=0)


GROUPS = {"smoke": group_smoke, "lr": group_lr, "main": group_main, "rank": group_rank,
          "quant": group_quant, "vtokens": group_vtokens, "lowdata": group_lowdata,
          "adapters": group_adapters, "sota": group_sota, "stress": group_stress, "chebi": group_chebi}


def to_cli(name, kw):
    if not name.startswith(("main_", "smoke_")):
        kw = {"latency": 0, **kw}  # sweeps: latency comes from scripts/benchmark_efficiency.py
    if name.startswith(("rank_", "vtok_", "target_")) or (
            name.startswith("main_") and name.endswith("_s42") and
            any(m in name for m in ("_lora_s", "_simplex_s", "_prefix_s", "_prompt_s", "_ptuning_s"))):
        kw = {"also_val": 1, **kw}  # configurations are SELECTED on validation, reported on test
    cmd = [sys.executable, "-m", "src.run", "--name", name]
    for k, v in kw.items():
        cmd += [f"--{k}", str(v)]
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="main")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--only", default=None, help="substring filter on run names")
    ap.add_argument("--task", default=None, help="only runs of this task (run 2 streams in parallel)")
    ap.add_argument("--extra", default="", help='extra CLI args for every run, e.g. "--bf16 0"')
    a = ap.parse_args()
    groups = list(GROUPS) if a.group == "all" else a.group.split(",")
    if a.group == "all":
        groups.remove("smoke"); groups.remove("lr"); groups.remove("sota"); groups.remove("stress"); groups.remove("chebi")
    # NB: low-data runs keep min_steps=300 so tiny datasets still get enough updates
    runs = [r for g in groups for r in GROUPS[g]()]
    if a.only:
        runs = [r for r in runs if a.only in r[0]]
    if a.task:
        runs = [r for r in runs if r[1].get("task") in a.task.split(",")]
    (ROOT / "logs").mkdir(exist_ok=True)
    todo = [(n, kw) for n, kw in runs
            if not (Path(kw.get("out_dir", ROOT / "results")) / f"{n}.json").exists()]
    # slow Flan-T5-base runs last (they also take a GPU lock, see heavy_lock_acquire)
    todo.sort(key=lambda r: str(r[1].get("model", "")).endswith("flan-t5-base"))
    print(f"{len(runs)} runs in {groups}, {len(todo)} to do")
    for i, (name, kw) in enumerate(todo, 1):
        cmd = to_cli(name, kw) + a.extra.split()
        print(f"[{i}/{len(todo)}] {' '.join(cmd[2:])}", flush=True)
        if a.dry:
            continue
        heavy = str(kw.get("model", "")).endswith("flan-t5-base")
        if heavy:  # two Flan-T5-base runs at once overflow 16 GB and thrash -> one at a time
            heavy_lock_acquire()
        try:
            with open(ROOT / "logs" / f"{name}.log", "w", encoding="utf-8") as f:
                rc = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        finally:
            if heavy:
                heavy_lock_release()
        if rc != 0:
            print(f"   FAILED (rc={rc}) - see logs/{name}.log", flush=True)


LOCK = ROOT / "logs" / "heavy.lock"


def _pid_alive(pid):
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True).stdout
    return str(pid) in out


def heavy_lock_acquire():
    import os
    import time
    while True:
        try:
            LOCK.mkdir()  # atomic
            (LOCK / "pid").write_text(str(os.getpid()))
            return
        except FileExistsError:
            try:
                pid = int((LOCK / "pid").read_text())
                if not _pid_alive(pid):  # stale lock from a killed stream
                    heavy_lock_release()
                    continue
            except (FileNotFoundError, ValueError):
                pass
            time.sleep(20)


def heavy_lock_release():
    import shutil
    shutil.rmtree(LOCK, ignore_errors=True)


if __name__ == "__main__":
    main()
