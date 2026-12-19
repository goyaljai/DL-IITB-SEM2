#!/usr/bin/env python3
"""PocketWall babysitter — state machine + dispatcher.

Runs one cycle per invocation (called by babysit.sh under flock).
Everything stateful lives in STATE.json (committed to the repo).
"""
import datetime
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time

HOME = pathlib.Path("/root")
REPO = HOME / "pocketwall" / "repo"
VENV = HOME / "pocketwall-venv" / "bin"
HARVEST = HOME / "pocketwall" / "harvest"
STORES = HOME / "pocketwall" / "stores"
STATE_PATH = REPO / "STATE.json"
LOG_PATH = REPO / ".babysit.log"

ACCOUNTS = {
    "priyankabaiiiii": {"tag": "a", "token": HOME / ".kaggle" / "access_token"},
    "jaigoyalbaiiiii": {"tag": "b", "token": HOME / ".kaggle" / "access_token_b"},
    "kitanshhhh": {"tag": "c", "token": HOME / ".kaggle" / "access_token_c"},
}

GPU_NEED_HOURS = {
    "pw-qlora-*": 4.0, "pw-qlora3-*": 1.8,
    "pw-qlora4-*": 1.0,"pw-dataprep-a": 4.0, "pw-dataprep-b": 4.0, "pw-dataprep-c": 4.0,
                  "pw-toy": 0.0, "pw-lora-*": 6.0, "pw-lora-full-*": 9.0, "pw-quant-*": 3.0, "pw-tflite*": 3.0}
MAX_RETRIES = 2
MAX_TOTAL_ATTEMPTS = 4  # hard ceiling per plan item across pool re-claims (unattended burn guard)
MAX_DISPATCH_PER_ACCOUNT_PER_DAY = 20      # plausibility cap on kernel pushes
MAX_HARVEST_DIRS_PER_KERNEL = 2           # disk cap: prune old harvest dirs
DRYRUN = os.environ.get("PW_DRYRUN") == "1"


def utcnow():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg):
    line = f"[{utcnow()}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sh(cmd, env=None, timeout=1800, cwd=None):
    e = dict(os.environ)
    if env:
        e.update(env)
    p = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True,
                       text=True, timeout=timeout, env=e, cwd=str(cwd) if cwd else None)
    return p.returncode, p.stdout, p.stderr


def kaggle_env(acc):
    return {"KAGGLE_USERNAME": acc,
            "KAGGLE_API_TOKEN": ACCOUNTS[acc]["token"].read_text().strip()}


def load_state():
    try:
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        bak = STATE_PATH.with_suffix(".json.bak")
        if bak.is_file():
            log(f"STATE.json unreadable ({e}) — restoring {bak.name}")
            return json.loads(bak.read_text(encoding="utf-8"))
        raise


def save_state(st):
    st["updated_at"] = utcnow()
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.copyfile(STATE_PATH, STATE_PATH.with_suffix(".json.bak"))
    tmp.replace(STATE_PATH)


def hist(st, event, detail=""):
    st["history"].append({"ts": utcnow(), "event": event, "detail": detail[:300]})
    del st["history"][:-200]



# ---------------------------------------------------------------- kaggle ops

def quota_gpu_hours(acc):
    """Return REMAINING weekly GPU hours (float) or None if unparseable.

    `kaggle quota` table row:  GPU  <used>h  <remaining>h  <total>h ...
    We must parse the SECOND number (remaining), not the first (used).
    """
    if DRYRUN:
        return 25.0
    try:
        rc, out, err = sh([str(VENV / "kaggle"), "quota"], env=kaggle_env(acc), timeout=120)
        if rc != 0:
            return None
        for line in (out + err).splitlines():
            if not line.strip().lower().startswith("gpu"):
                continue
            nums = re.findall(r"([\d.]+)\s*h", line, re.I)
            if len(nums) >= 2:
                return float(nums[1])          # remaining column
            if len(nums) == 1:
                return float(nums[0])
    except Exception as e:
        log(f"quota({acc}) failed: {e}")
    return None


def dataset_version(acc, d, msg, can_create):
    """Version a dataset; on 409 (previous version still creating) back off and
    retry the version; on 403/404-not-found optionally create. Returns None on
    success, raises on hard failure."""
    last = ""
    for attempt in range(4):
        rc, out, err = sh([str(VENV / "kaggle"), "datasets", "version", "-p", str(d),
                           "-m", msg], env=kaggle_env(acc), timeout=14400)
        if rc == 0:
            return None
        last = out + err
        low = last.lower()
        if "409" in last or "being created" in low or "in progress" in low:
            log(f"dataset {d.name}: version conflict, backing off ({attempt})")
            time.sleep(90)
            continue
        if can_create and ("404" in last or "not found" in low
                           or "403" in last or "have access" in low):
            rc, out, err = sh([str(VENV / "kaggle"), "datasets", "create", "-p", str(d)],
                              env=kaggle_env(acc), timeout=14400)
            if rc == 0:
                return None
            last = out + err
        break
    raise RuntimeError(f"dataset {d.name} update failed: {last[:300]}")


def store_update(acc):
    """Tar the repo worktree into the per-account store dataset (create on 404)."""
    tag = ACCOUNTS[acc]["tag"]
    sd = STORES / f"store-{tag}"
    sd.mkdir(parents=True, exist_ok=True)
    tgz = sd / "repo.tgz"
    with tarfile.open(tgz, "w:gz") as t:
        for p in sorted(REPO.rglob("*")):
            rel = str(p.relative_to(REPO))
            if rel.startswith((".git", ".babysit.log")) or "__pycache__" in rel \
                    or "/.ipynb_checkpoints" in rel or rel.endswith(".pushfail"):
                continue
            if p.is_file():
                t.add(p, arcname=rel, recursive=False)
    meta = {"title": f"pocketwall-store-{tag}", "id": f"{acc}/pocketwall-store-{tag}",
            "licenses": [{"name": "CC0-1.0"}]}
    (sd / "dataset-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    dataset_version(acc, sd, f"code sync {utcnow()}", can_create=True)


def dispatch(acc, job, st):
    if DRYRUN:
        log(f"DRYRUN dispatch {acc}/{job['kernel']} (store+push skipped)")
        job["action"] = "poll"
        job["dispatched_at"] = utcnow()
        return
    store_update(acc)
    kdir = REPO / "kernels" / job["kernel"]
    if not kdir.is_dir():
        raise RuntimeError(f"missing kernel dir {kdir}")
    rc, out, err = sh([str(VENV / "kaggle"), "kernels", "push", "-p", str(kdir)],
                      env=kaggle_env(acc), timeout=900)
    if rc != 0:
        raise RuntimeError(f"kernels push failed: {(out + err)[:300]}")
    job["action"] = "poll"
    job["dispatched_at"] = utcnow()
    hist(st, "dispatch", f"{acc}/{job['kernel']}")
    log(f"dispatched {acc}/{job['kernel']}")


def kernel_status(acc, slug):
    """Return one of complete/error/cancelack/running/queued/unknown.

    Transport failures (rc != 0: 429s, network, CLI tracebacks) map to
    'unknown' — never to 'error', or a blip would re-run a 4h GPU job.
    """
    if DRYRUN:
        return "complete"
    rc, out, err = sh([str(VENV / "kaggle"), "kernels", "status", f"{acc}/{slug}"],
                      env=kaggle_env(acc), timeout=120)
    if rc != 0:
        return "unknown"
    m = re.search(r'has status "([^"]+)"', out + err)
    if not m:
        return "unknown"
    val = m.group(1).lower().split(".")[-1]
    return val if val in ("complete", "error", "cancelack", "running", "queued") \
        else "unknown"


def make_public(acc, slug_title):
    """Flip a pipeline dataset to public (probe-verified: metadata --update
    with isPrivate=false; anonymous download returns 200 after)."""
    tmpd = STORES / f"pub-{ACCOUNTS[acc]['tag']}"
    tmpd.mkdir(parents=True, exist_ok=True)
    env = kaggle_env(acc)
    for attempt in range(8):
        rc, out, err = sh([str(VENV / "kaggle"), "datasets", "metadata", "-p", str(tmpd),
                           f"{acc}/{slug_title}"], env=env, timeout=300)
        if rc != 0:
            time.sleep(60)
            continue
        mp = tmpd / "dataset-metadata.json"
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
            if m.get("info", {}).get("isPrivate") is False:
                return True
            m.setdefault("info", {})["isPrivate"] = False
            mp.write_text(json.dumps(m), encoding="utf-8")
        except Exception as e:
            log(f"make_public({slug_title}) parse: {e}")
            time.sleep(60)
            continue
        rc, out, err = sh([str(VENV / "kaggle"), "datasets", "metadata", "-p", str(tmpd),
                           f"{acc}/{slug_title}", "--update"], env=env, timeout=300)
        if rc == 0:
            log(f"dataset {slug_title} is now public")
            return True
        time.sleep(60)
    log(f"make_public({slug_title}) FAILED after retries")
    return False


def bump_dataset(acc, slug_title, src_dir):
    meta = {"title": slug_title, "id": f"{acc}/{slug_title}",
            "licenses": [{"name": "CC0-1.0"}]}
    (src_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=1),
                                                   encoding="utf-8")
    dataset_version(acc, src_dir, f"update {utcnow()}", can_create=True)
    make_public(acc, slug_title)


OUTPUT_PATTERN = "stats.json|captions_*.jsonl|thumbnail_grid*.png|artifact.json|processed/**"


def harvest(acc, job, st):
    # resumable harvest: if a previous attempt already downloaded this kernel's
    # output completely, reuse it instead of re-downloading gigabytes
    marker_checks = {"pw-toy": lambda d: (d / "artifact.json").is_file(),
                     "pw-dataprep": lambda d: next(iter(d.rglob("stats.json")), None) is not None
                         and next(iter(d.rglob("processed")), None) is not None,
                     "pw-lora": lambda d: next(iter(d.rglob("stats.json")), None) is not None}
    prefix = "pw-toy" if job["kernel"] == "pw-toy" else         ("pw-dataprep" if job["kernel"].startswith("pw-dataprep") else "pw-lora")
    check = marker_checks[prefix]
    outdir = None
    for d in sorted(HARVEST.glob(f"{job['kernel']}-*"), key=lambda p: p.stat().st_mtime,
                    reverse=True):
        if d.is_dir() and check(d):
            outdir = d
            log(f"reusing fully-downloaded harvest dir {d.name}")
            break
    if outdir is None:
        outdir = HARVEST / f"{job['kernel']}-{int(time.time())}"
    if DRYRUN:
        dest = REPO / "results" / ("toy" if job["kernel"] == "pw-toy" else "dataprep")
        dest.mkdir(parents=True, exist_ok=True)
        if job["kernel"] == "pw-toy":
            (dest / f"{acc}.json").write_text(json.dumps({"ok": True, "dryrun": True}),
                                              encoding="utf-8")
        else:
            (dest / f"stats-{acc}.json").write_text(json.dumps(
                {"account": acc, "shard": 0, "total": 3, "kept": 0,
                 "captioned": 0, "dur_s": 0, "dryrun": True}, indent=2), encoding="utf-8")
        st["artifacts"].setdefault(job["kernel"], {})[acc] = {
            "harvested_at": utcnow(), "dryrun": True}
        job["action"] = "done"
        hist(st, "harvest", f"DRYRUN {acc}/{job['kernel']}")
        return
    reused = next(iter(outdir.rglob("stats.json")), None) is not None or \
        (outdir / "artifact.json").is_file()
    if not reused:
        env = kaggle_env(acc)
        rc, out, err = 1, "", ""
        for attempt in range(3):
            shutil.rmtree(outdir, ignore_errors=True)
            outdir.mkdir(parents=True, exist_ok=True)
            rc, out, err = sh([str(VENV / "kaggle"), "kernels", "output",
                               f"{acc}/{job['kernel']}", "-p", str(outdir)],
                              env=env, timeout=10800)
            if rc == 0:
                break
            log(f"output download attempt {attempt+1}/3 failed: {(out + err)[:150]}")
            time.sleep(60)
        if rc != 0:
            shutil.rmtree(outdir, ignore_errors=True)
            raise RuntimeError(f"kernels output failed after retries: {(out + err)[:200]}")
    st["artifacts"].setdefault(job["kernel"], {})[acc] = {
        "harvested_at": utcnow(), "harvest_dir": str(outdir)}

    if job["kernel"] == "pw-toy":
        art = outdir / "artifact.json"
        ok = art.is_file()
        dest = REPO / "results" / "toy"
        dest.mkdir(parents=True, exist_ok=True)
        if ok:
            shutil.copy(art, dest / f"{acc}.json")
        hist(st, "harvest", f"toy {acc} ok={ok}")
        job["action"] = "done"
        return

    if job["kernel"].startswith("pw-dataprep"):
        stats_p = next(iter(outdir.rglob("stats.json")), None)
        if not stats_p:
            raise RuntimeError("no stats.json in dataprep output")
        stats = json.loads(stats_p.read_text(encoding="utf-8"))
        res = REPO / "results" / "dataprep"
        res.mkdir(parents=True, exist_ok=True)
        (res / f"stats-{acc}.json").write_text(json.dumps(stats, indent=2),
                                               encoding="utf-8")
        cap = next(iter(outdir.rglob("captions_*.jsonl")), None)
        if cap:
            shutil.copy(cap, res / f"captions_{ACCOUNTS[acc]['tag']}.jsonl")
        for p in outdir.rglob("thumbnail_grid*.png"):
            g = REPO / "results" / "samples"
            g.mkdir(parents=True, exist_ok=True)
            shutil.copy(p, g / f"grid-{acc}.png")
        proc = next(iter(outdir.rglob("processed")), None)
        if proc and any(proc.iterdir()):
            tag = ACCOUNTS[acc]["tag"]
            updir = STORES / f"data-{tag}"
            if updir.exists():
                shutil.rmtree(updir)
            shutil.copytree(proc, updir)
            capsrc = res / f"captions_{ACCOUNTS[acc]['tag']}.jsonl"
            if capsrc.is_file():
                shutil.copy(capsrc, updir / "captions.jsonl")
            bump_dataset(acc, f"pocketwall-data-{tag}", updir)
            st["artifacts"][job["kernel"]][acc]["dataset"] = f"{acc}/pocketwall-data-{tag}"
        hist(st, "harvest", f"dataprep {acc} kept={stats.get('kept')}")
        job["action"] = "done"
        return

    if job["kernel"].startswith("pw-qlora"):
        rnd = ("r4" if job["kernel"].startswith("pw-qlora4") else
               "r3" if job["kernel"].startswith("pw-qlora3") else "r2")
        stats_p = next(iter(outdir.rglob("stats.json")), None)
        if not stats_p:
            raise RuntimeError("no stats.json in qlora output")
        stats = json.loads(stats_p.read_text(encoding="utf-8"))
        cr = composition_ratio(outdir, stats.get("best_checkpoint"))
        if cr is not None:
            stats["composition_ratio"] = cr
            stats["visual_ok"] = cr >= 0.3  # bands: haze 0.12-0.14, soft-coherent 0.39+, base ~1.0
        stats["round"] = rnd
        res = REPO / "results" / "qlora"
        res.mkdir(parents=True, exist_ok=True)
        (res / f"stats-{rnd}-{acc}.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        for p in outdir.rglob("preview_grid*.png"):
            g = REPO / "results" / "samples"
            g.mkdir(parents=True, exist_ok=True)
            shutil.copy(p, g / f"{rnd}-{acc}.png")
        state_dir = next(iter(outdir.rglob("lora-state")), None)
        tag = ACCOUNTS[acc]["tag"]
        if state_dir and (state_dir / "lora_slim.pt").is_file():
            slim = state_dir / "lora_slim.pt"
            updir = STORES / f"{rnd}ckpt-{tag}"
            if updir.exists():
                shutil.rmtree(updir)
            updir.mkdir(parents=True, exist_ok=True)
            shutil.copy(slim, updir / "lora_state.pt")
            bump_dataset(acc, f"pocketwall-{rnd}-ckpt-{tag}", updir)
            st["artifacts"][job["kernel"]][acc]["dataset"] = f"{acc}/pocketwall-{rnd}-ckpt-{tag}"
        onnx_dir = next(iter(outdir.rglob("onnx")), None)
        if onnx_dir and any(onnx_dir.iterdir()):
            updir = STORES / f"{rnd}artifact-{tag}"
            if updir.exists():
                shutil.rmtree(updir)
            shutil.copytree(onnx_dir, updir)
            for junk in updir.glob("*.fp32.onnx"):
                junk.unlink()
            for junk in updir.glob("*.fp32.onnx.data"):
                junk.unlink()
            bump_dataset(acc, f"pocketwall-{rnd}-artifact-{tag}", updir)
            st["artifacts"][job["kernel"]][acc]["artifact"] = f"{acc}/pocketwall-{rnd}-artifact-{tag}"
        hist(st, "harvest", f"qlora {acc} steps={stats.get('steps')} clip={stats.get('clip_mean')}")
        job["action"] = "done"
        return

    if job["kernel"].startswith("pw-lora"):
        stats_p = next(iter(outdir.rglob("stats.json")), None)
        if not stats_p:
            raise RuntimeError("no stats.json in lora output")
        stats = json.loads(stats_p.read_text(encoding="utf-8"))
        res = REPO / "results" / "lora"
        res.mkdir(parents=True, exist_ok=True)
        (res / f"stats-{acc}-c{stats.get('chunk', 0)}.json").write_text(
            json.dumps(stats, indent=2), encoding="utf-8")
        for p in outdir.rglob("preview_grid*.png"):
            g = REPO / "results" / "samples"
            g.mkdir(parents=True, exist_ok=True)
            shutil.copy(p, g / f"lora-{acc}-c{stats.get('chunk', 0)}.png")
        state_dir = next(iter(outdir.rglob("lora-state")), None)
        if state_dir and any(state_dir.iterdir()):
            # local full checkpoint (weights + optimizer) on the VPS
            models = HOME / "pocketwall" / "models"
            models.mkdir(parents=True, exist_ok=True)
            shutil.copy(state_dir / "lora_state.pt",
                        models / f"{acc}-{job['kernel']}.pt")
            st["artifacts"][job["kernel"]][acc]["checkpoint"] = str(models / f"{acc}-{job['kernel']}.pt")
            # slim dataset (weights only) — the quantize kernel's input
            slim_src = state_dir / "lora_slim.pt"
            slim = models / f"{acc}-lora-slim.pt"
            if slim_src.is_file():
                shutil.copy(slim_src, slim)
            else:
                slim = None
            tag = ACCOUNTS[acc]["tag"]
            if slim is not None:
                updir = STORES / f"ckpt-{tag}"
                if updir.exists():
                    shutil.rmtree(updir)
                updir.mkdir(parents=True, exist_ok=True)
                shutil.copy(slim, updir / "lora_state.pt")
                bump_dataset(acc, f"pocketwall-ckpt-{tag}", updir)
                st["artifacts"][job["kernel"]][acc]["dataset"] = f"{acc}/pocketwall-ckpt-{tag}"
        hist(st, "harvest", f"lora {acc} chunk={stats.get('chunk')} steps={stats.get('steps')}")
        job["action"] = "done"
        return

    if job["kernel"].startswith("pw-quant"):
        stats_p = next(iter(outdir.rglob("stats.json")), None)
        if not stats_p:
            raise RuntimeError("no stats.json in quant output")
        stats = json.loads(stats_p.read_text(encoding="utf-8"))
        res = REPO / "results" / "quant"
        res.mkdir(parents=True, exist_ok=True)
        (res / f"stats-{acc}.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        for pth in outdir.rglob("preview_grid*.png"):
            g = REPO / "results" / "samples"
            g.mkdir(parents=True, exist_ok=True)
            shutil.copy(pth, g / f"quant-{acc}.png")
        onnx_dir = next(iter(outdir.rglob("onnx")), None)
        if onnx_dir and any(onnx_dir.iterdir()):
            tag = ACCOUNTS[acc]["tag"]
            updir = STORES / f"artifact-{tag}"
            if updir.exists():
                shutil.rmtree(updir)
            shutil.copytree(onnx_dir, updir)
            for pat in ("*.fp32.onnx", "*.fp32.onnx.data", "*.fp16.onnx"):
                for junk in updir.glob(pat):
                    junk.unlink()
            bump_dataset(acc, f"pocketwall-artifact-{tag}", updir)
            st["artifacts"][job["kernel"]][acc]["dataset"] = f"{acc}/pocketwall-artifact-{tag}"
        hist(st, "harvest", f"quant {acc} clip={stats.get('clip_mean')} artifact={stats.get('artifact_mb')}MB")
        job["action"] = "done"
        return

    if job["kernel"].startswith("pw-tflite"):
        stats_p = next(iter(outdir.rglob("stats.json")), None)
        if not stats_p:
            raise RuntimeError("no stats.json in tflite output")
        stats = json.loads(stats_p.read_text(encoding="utf-8"))
        res = REPO / "results" / "tflite"
        res.mkdir(parents=True, exist_ok=True)
        (res / f"stats-{acc}.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        for pth in outdir.rglob("preview_grid*.png"):
            g = REPO / "results" / "samples"
            g.mkdir(parents=True, exist_ok=True)
            shutil.copy(pth, g / f"tflite-{acc}.png")
        tf_dir = next(iter(outdir.rglob("tflite")), None)
        if tf_dir and any(tf_dir.iterdir()):
            updir = STORES / f"tflite-{ACCOUNTS[acc]['tag']}"
            if updir.exists():
                shutil.rmtree(updir)
            shutil.copytree(tf_dir, updir)
            bump_dataset(acc, f"pocketwall-artifact-winner-tflite", updir)
            st["artifacts"][job["kernel"]][acc]["dataset"] = "pocketwall-artifact-winner-tflite"
        hist(st, "harvest", f"tflite {acc} winner={stats.get('winner')} mode={stats.get('mode')}")
        job["action"] = "done"
        return


def on_complete_next(acc, job, st):
    """Move the plan forward for this account. Returns the replacement job or None."""
    st["done_kernels"].append(job["kernel"])
    job["action"] = "idle"
    for item in st["plan"]:
        when = item.get("when", "")
        if item["account"] == acc and not item["done"] and when.startswith("after:"):
            if when.split("after:", 1)[1] == job["kernel"]:
                st_next = dict(item)
                item["done"] = True
                return {"kernel": st_next["kernel"], "phase": st_next["phase"],
                        "action": "dispatch", "retries": 0}
    return None


def unclaim_kernel(acc, kernel, st):
    """Return a failed kernel's plan item to the pool so the account retries
    after a cooldown instead of idling forever."""
    for item in st["plan"]:
        if item["kernel"] == kernel and item["account"] == acc:
            item["done"] = False
    hist(st, "requeue", f"{acc}/{kernel}")
    log(f"requeued {acc}/{kernel} for a later cycle")


def prune_harvest():
    """Keep only the newest MAX_HARVEST_DIRS_PER_KERNEL harvest dirs per kernel."""
    if not HARVEST.is_dir():
        return
    groups = {}
    for d in HARVEST.iterdir():
        if not d.is_dir():
            continue
        slug = re.sub(r"-\d+$", "", d.name)
        groups.setdefault(slug, []).append(d)
    for slug, dirs in groups.items():
        dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for old in dirs[MAX_HARVEST_DIRS_PER_KERNEL:]:
            shutil.rmtree(old, ignore_errors=True)
            log(f"pruned harvest dir {old.name}")


def composition_ratio(outdir, best_ckpt):
    """Mean-|gradient| of the best checkpoint grid vs the baseline grid.
    Smudge collapse destroys edges, so the ratio drops far below 1.
    >= 0.3 reads as composition preserved (calibrated on r2 smudges 0.09-0.13, r3 haze 0.12-0.14 vs r3 soft-coherent 0.39-0.44)."""
    try:
        from PIL import Image
        import numpy as np
        qa = next(iter(outdir.rglob("qa")), None)
        if qa is None:
            return None
        base = qa / "grid_baseline_base.png"
        best = qa / f"grid_r2_{best_ckpt}.png"
        if not best.is_file():
            cands = sorted(qa.glob("grid_r2_*.png"))
            best = cands[-1] if cands else None
        if not (base.is_file() and best and best.is_file()):
            return None
        def gm(p):
            a = np.asarray(Image.open(p).convert("L"), dtype=np.float32)
            return float(np.abs(np.diff(a, axis=1)).mean() + np.abs(np.diff(a, axis=0)).mean())
        b, r = gm(base), gm(best)
        return round(r / b, 4) if b > 0 else None
    except Exception:
        return None


def process_account(acc, accst, st):
    """One account's turn — runs in its own thread; accounts are independent."""
    accst["quota_gpu_remaining"] = quota_gpu_hours(acc)
    accst["quota_checked_at"] = utcnow()
    job = accst.get("job")
    try:
        if job is None:
            for item in st["plan"]:
                if item["account"] != acc or item["done"]:
                    continue
                when = item.get("when", "now")
                if when.startswith("after-all:"):
                    prefix = when.split("after-all:", 1)[1]
                    deps = [i2["kernel"] for i2 in st["plan"]
                            if i2["kernel"].startswith(prefix)]
                    if not deps or not all(d in st["done_kernels"] for d in deps):
                        continue
                elif not (when == "now" or when.startswith("after:") and \
                        when.split("after:", 1)[1] in st["done_kernels"]):
                    continue
                nb = item.get("not_before")
                if nb and utcnow() < nb:
                    continue
                if item["kernel"].startswith("pw-lora-") and "-c" in item["kernel"]:
                    # the combined pw-lora-full run supersedes the chunk chain:
                    # defer while it trains, mark the chain done once it lands
                    L = ACCOUNTS[acc]["tag"]
                    full = kernel_status(acc, f"pw-lora-full-{L}")
                    if full in ("running", "queued"):
                        log(f"{acc}: combined run {full} — deferring {item['kernel']}")
                        break
                    if full == "complete":
                        for it2 in st["plan"]:
                            if it2["account"] == acc and it2["kernel"].startswith(f"pw-lora-{L}-c"):
                                it2["done"] = True
                        log(f"{acc}: combined run complete — chunk chain superseded")
                        continue
                    # full run not present/failed -> chain proceeds as planned
                if item.get("attempts", 0) >= MAX_TOTAL_ATTEMPTS:
                    item["done"] = True
                    item["parked"] = True
                    hist(st, "park", f"{acc}/{item['kernel']} attempt cap {MAX_TOTAL_ATTEMPTS}")
                    continue
                item["attempts"] = item.get("attempts", 0) + 1
                item["done"] = True
                job = {"kernel": item["kernel"], "phase": item["phase"],
                       "action": "dispatch", "retries": 0}
                accst["job"] = job
                break
        if job is None or job["action"] in ("done", "idle"):
            accst["job"] = None
            return
        if job["action"] == "dispatch":
            need = 0.0
            for k, v in GPU_NEED_HOURS.items():
                if k == job["kernel"] or (k.endswith("*") and job["kernel"].startswith(k[:-1])):
                    need = v
            q = accst.get("quota_gpu_remaining")
            if need > 0 and (q is None or q < need):
                log(f"{acc}: quota {'unknown' if q is None else str(q)+'h'} "
                    f"< needed {need}h — defer")
                job["last_error"] = f"deferred: quota {'unknown' if q is None else q}"
                accst["job"] = job
                return
            today = utcnow()[:10]
            disp = accst.get("dispatched_today", {})
            if disp.get("date") != today:
                disp = {"date": today, "count": 0}
            if disp["count"] >= MAX_DISPATCH_PER_ACCOUNT_PER_DAY:
                log(f"{acc}: daily dispatch cap reached ({disp['count']}) — defer")
                job["last_error"] = "deferred: daily dispatch cap"
                accst["dispatched_today"] = disp
                accst["job"] = job
                return
            dispatch(acc, job, st)
            disp["count"] += 1
            accst["dispatched_today"] = disp
            accst["last_error"] = None
        elif job["action"] == "poll":
            status = kernel_status(acc, job["kernel"])
            log(f"{acc}/{job['kernel']}: {status}")
            if status == "complete":
                harvest(acc, job, st)
                accst["last_error"] = None
                new_job = on_complete_next(acc, job, st)
                if new_job is not None:
                    job = new_job
                    log(f"{acc}: plan advances -> {job['kernel']} (dispatch next cycle)")
            elif status in ("error", "cancelack"):
                job["retries"] = int(job.get("retries", 0)) + 1
                if job["retries"] <= MAX_RETRIES:
                    log(f"{acc}/{job['kernel']} errored, retry {job['retries']}")
                    job["action"] = "dispatch"
                    for it3 in st["plan"]:
                        if it3.get("account") == acc and it3.get("kernel") == job["kernel"]:
                            it3["attempts"] = it3.get("attempts", 0) + 1
                            if it3["attempts"] > MAX_TOTAL_ATTEMPTS:
                                job["action"] = "failed"
                                it3["parked"] = True
                                hist(st, "park", f"{acc}/{job['kernel']} attempt cap {MAX_TOTAL_ATTEMPTS}")
                            break
                else:
                    job["action"] = "failed"
                    accst["last_error"] = f"kernel failed after {MAX_RETRIES} retries"
                    hist(st, "fail", f"{acc}/{job['kernel']}")
                    unclaim_kernel(acc, job["kernel"], st)
                    accst["job"] = None
                    return
            # queued/running/unknown -> keep polling next cycle
        elif job["action"] == "failed":
            accst["job"] = None
            return
    except subprocess.TimeoutExpired as e:
        job["last_error"] = f"timeout: {e}"[:200]
        log(f"timeout on {acc}: {e}")
        if job["action"] == "poll":
            hr = int(job.get("harvest_retries", 0)) + 1
            job["harvest_retries"] = hr
            if hr > MAX_RETRIES:
                job["action"] = "failed"
                accst["last_error"] = "harvest timed out repeatedly"
                hist(st, "fail", f"{acc}/{job['kernel']} harvest timeout")
                unclaim_kernel(acc, job["kernel"], st)
                accst["job"] = None
                job = None
    except Exception as e:
        job["last_error"] = str(e)[:300]
        accst["last_error"] = str(e)[:300]
        log(f"ERROR {acc}: {e}")
        if job["action"] == "poll":
            hr = int(job.get("harvest_retries", 0)) + 1
            job["harvest_retries"] = hr
            if hr > MAX_RETRIES:
                job["action"] = "failed"
                hist(st, "fail", f"{acc}/{job['kernel']} harvest: {str(e)[:120]}")
                unclaim_kernel(acc, job["kernel"], st)
                accst["job"] = None
                job = None
    accst["job"] = job


def cycle():
    st = load_state()
    st["cycle"] = int(st.get("cycle", 0)) + 1
    log(f"=== cycle {st['cycle']} start (parallel)")
    threads = []
    for acc, accst in st["accounts"].items():
        t = threading.Thread(target=process_account, args=(acc, accst, st),
                             name=acc, daemon=True)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    prune_harvest()
    save_state(st)
    render_readme(st)
    log(f"=== cycle {st['cycle']} end")


# ---------------------------------------------------------------- README

def esc(s):
    return str(s).replace("|", "\\|").replace("\n", " ")


def render_readme(st):
    lines = []
    A = lines.append
    pushfail = (REPO / ".pushfail").is_file()
    trouble = pushfail or any(a.get("last_error") for a in st["accounts"].values()) \
        or any((a.get("job") or {}).get("action") == "failed"
               for a in st["accounts"].values())
    A("# PocketWall 🖼️ — a wallpaper-generating diffusion model, trained forever on free GPUs")
    A("")
    if trouble:
        A("> ## ⚠️ ALERT — the babysitter reports a problem")
        A(">")
        if pushfail:
            A("> - **git push is failing from the VPS** (auth?) — GitHub is stale until fixed.")
        for acc, accst in st["accounts"].items():
            if accst.get("last_error"):
                A(f"> - `{acc}`: {esc(accst['last_error'])}")
            job = accst.get("job") or {}
            if job.get("action") == "failed":
                A(f"> - `{acc}`: kernel {job.get('kernel')} failed after retries; "
                  "plan item requeued")
        A("")
    A("> **This page updates itself.** A babysitter on a $5 VPS drives three free Kaggle GPU")
    A("> accounts around the clock: it dispatches training kernels, harvests results, and")
    A("> commits the status you are reading — even while everyone is asleep. Last refresh:")
    A(f"> **{st['updated_at']}** (cycle {st['cycle']}).")
    A("")
    A("**Goal:** distill SD-Turbo into a phone-sized int4 wallpaper generator — recognizable")
    A("scenes at 512×896, themed LoRAs on top — deployed to a mid-range Android via ONNX")
    A("Runtime, with every model release gated by an automatic metric evaluation.")
    A("")
    A("## Live status")
    A("")
    A("| Phase | Cycle | Updated (UTC) |")
    A("|---|---|---|")
    A(f"| {st['phase']} | {st['cycle']} | {st['updated_at']} |")
    A("")
    A("| Account | GPU quota left | Current job | Status |")
    A("|---|---|---|---|")
    for acc, accst in st["accounts"].items():
        job = accst.get("job") or {}
        q = accst.get("quota_gpu_remaining")
        q = f"{q} h" if q is not None else "n/a"
        A(f"| {acc} ({accst['tag'].upper()}) | {q} | {esc(job.get('kernel','-'))} "
          f"({job.get('action','idle')}) | {esc(accst.get('last_error') or 'ok')} |")
    A("")
    A("## Pipeline")
    A("")
    A("```mermaid")
    A("flowchart LR")
    A('  VPS["VPS babysitter\\n(flock + systemd timer)"] -->|quota-aware dispatch| K1["Kaggle A\\nT4"]')
    A("  VPS --> K2[Kaggle B]")
    A("  VPS --> K3[Kaggle C]")
    A("  K1 --> O1[kernels output]")
    A("  K2 --> O2[kernels output]")
    A("  K3 --> O3[kernels output]")
    A("  O1 & O2 & O3 --> H[harvest: verify markers] --> R[\"results/ + datasets\\n(checkpoints, processed data)\"]")
    A("  R --> G{auto metric gate} -->|better| REL[GitHub Release: int4 ONNX]")
    A("  R --> RD[\"this README, every cycle\"]")
    A("```")
    A("")
    A("## Timeline — learn by reading")
    A("")
    A("_Every event below is auto-logged by the babysitter. Read top-down for the")
    A("chronological story of this project: what ran, what broke, what fixed it._")
    A("")
    A("| Date (UTC) | Event | Detail |")
    A("|---|---|---|")
    for h in reversed(st.get("history", [])[-40:]):
        A(f"| {h['ts'][:16]} | {h['event']} | {esc(h['detail'])} |")
    A("")
    A("## Lessons — the bugs that shaped this system")
    A("")
    A("Each entry below is a real failure this pipeline hit, with the fix that now")
    A("lives in the code. Read them as a field guide to autonomous ML on free GPUs.")
    A("")
    A("| Date | Failure | Fix (in the code) |")
    A("|---|---|---|")
    A("| 2026-12-15 | Kaggle API returns 403 (not 404) when versioning a missing dataset | `store_update` falls back to `datasets create` on 403 |")
    A("| 2026-12-15 | Unsplash Lite zip nests everything under a versioned dir | kernels glob `**/photos` recursively instead of hardcoding paths |")
    A("| 2026-12-15 | The 'lite' zip is metadata-only — images live on the CDN | threaded CDN download stage with per-image retries |")
    A("| 2026-12-15 | API-created datasets are PRIVATE by default | `make_public`: metadata download → `isPrivate:false` → `--update` (probe-verified 200) |")
    A("| 2026-12-15 | Crop math inverted → distorted wallpapers, silent data loss on hi-res | cover-scale-then-crop; zero-kept raises loudly |")
    A("| 2026-12-15 | peft >=0.16 refuses torchao 0.10 (Kaggle default) | kernels `pip uninstall torchao` before any peft import |")
    A("| 2026-12-16 | Quota regex read the *used* column → deadlock after weekly reset | parse the *remaining* column; unknown quota defers |")
    A("| 2026-12-16 | One transient API blip re-ran 4h GPU jobs | transport errors → `unknown` (keep polling); only exact status strings act |")
    A("| 2026-12-16 | 700MB dataset upload exceeded 2h subprocess timeout | 4h upload timeout + resumable harvests (reuse fully-downloaded dirs) |")
    A("| 2026-12-16 | Sequential account processing: one slow upload blocked everything | thread-parallel account threads + per-account state saves |")
    A("")
    A("## What each kernel does (read the .ipynb next to this README)")
    A("")
    A("| Kernel | What it does | Key technique |")
    A("|---|---|---|")
    A("| `pw-dataprep-*` | 25k Unsplash photos → 512×896 crops + BLIP captions | threaded CDN fetch (12 workers), cover-scale crop, batch-24 fp16 captioning |")
    A("| `pw-lora-full-*` | self-prep + LoRA training in ONE 9h session | r64 LoRA on attention (fp32 adapter, fp16 base, autocast), global time budget, seeds 11/22/33 |")
    A("| `pw-quant-*` | merge LoRA → ONNX → int4 | peft layer.merge(), torch.onnx.export (opset 14), MatMul4Bits with int8 fallback |")
    A("| `pw-tflite-w` | winner → TFLite for Pixel/Mali GPUs | reads quant stats from the store, picks best CLIP, onnx2tf fp16 |")
    A("| `pw-qnn-w` | winner → Snapdragon Hexagon NPU binary | Qualcomm AI Hub compile job, `qnn_context_binary`, per-SoC target |")
    A("")
    A("## Recent cycles")
    A("")
    A("| When (UTC) | Event | Detail |")
    A("|---|---|---|")
    for h in reversed(st.get("history", [])[-12:]):
        A(f"| {h['ts']} | {h['event']} | {esc(h['detail'])} |")
    A("")
    A("## Artifacts")
    A("")
    arts = st.get("artifacts", {})
    if arts:
        for k, v in arts.items():
            for acc, meta in v.items():
                ds = meta.get("dataset", "")
                A(f"- `{k}` on {acc}: harvested {meta.get('harvested_at','?')}"
                  + (f" → dataset `{ds}`" if ds else ""))
    else:
        A("_none yet_")
    A("")
    samples = REPO / "results" / "samples"
    if samples.is_dir():
        grids = sorted(samples.glob("grid-*.png"))
        if grids:
            A("## Latest samples")
            A("")
            for g in grids:
                A(f"![{g.name}]({g.relative_to(REPO).as_posix()})")
            A("")
    A("## Roadmap")
    A("")
    order = ["P0", "P1", "P2", "P3", "P4", "P5", "P6"]
    cur = st.get("phase", "P0")[:2]
    for name in ["P0 prove the loop", "P1 data: Unsplash Lite + BLIP captions",
                 "P2 LoRA r64 scene adaptation (512×896)", "P3 step-distill + int4 export",
                 "P4 eval gate + first Release", "P5 Compose demo app on moto",
                 "P6 forever-mode: scenes + style-of-the-week LoRAs"]:
        tag = name[:2]
        try:
            done = order.index(tag) < order.index(cur) if cur in order else False
        except ValueError:
            done = False
        A(f"- [{'x' if done else ' '}] {name}")
    A("")
    A("## Model downloads & winner")
    A("")
    qdir = REPO / "results" / "quant"
    qstats = sorted(qdir.glob("stats-*.json")) if qdir.is_dir() else []
    qa = st.get("artifacts", {}).get("pw-quant", {})
    if qstats:
        rows = []
        for qf in qstats:
            s = json.loads(qf.read_text(encoding="utf-8"))
            acc = s.get("account", "?")
            ds = qa.get(acc, {}).get("dataset", "")
            url = f"https://www.kaggle.com/datasets/{ds}" if ds else "_quantizing_"
            rows.append((s.get("clip_mean", 0), acc, s.get("seed"), url,
                         s.get("unet_artifact", "?"), s.get("artifact_mb")))
        rows.sort(reverse=True)
        A("| Rank | Account (seed) | CLIP mean | Unet artifact | Size | Download |")
        A("|---|---|---|---|---|---|")
        for rank, (cm, acc, seed, url, ua, mb) in enumerate(rows, 1):
            star = " 🏆 **WINNER**" if rank == 1 else ""
            A(f"| {rank} | {acc} (seed {seed}){star} | {cm:.4f} | `{ua}` | ~{mb} MB | {url} |")
        A("")
        A(f"_R1's 🏆 above won the relative CLIP gate but failed the later visual pass (composition collapse); it stays published for provenance. The effective phone model is the clean base until a round passes both gates._ The tflite-gpu")
        A("variant of the same winner builds in P4 and lands as")
        A("`pocketwall-artifact-winner-tflite`; the Snapdragon NPU build compiles")
        A("via Qualcomm AI Hub and lands as")
        A("[`pocketwall-artifact-qnn`](https://www.kaggle.com/datasets/jaigoyalbaiiiii/pocketwall-artifact-qnn)")
        A("(precompiled-QNN-ONNX context binary + int8 ONNX source, Hexagon v75-class).")
        _tagmap = {"priyankabaiiiii": "a", "jaigoyalbaiiiii": "b", "kitanshhhh": "c"}
        _qdir = REPO / "results" / "qlora"
        _rounds = []
        if _qdir.is_dir():
            for _f in sorted(_qdir.glob("stats-*.json")):
                try:
                    _rounds.append(json.loads(_f.read_text(encoding="utf-8")))
                except Exception:
                    pass
        if _rounds:
            A("")
            A("## Quality rounds (post-training)")
            A("")
            A("_Gate: a round must beat the clean base on CLIP (baseline floor) AND pass the "
              "composition check (edge-density vs the base grid; smudge collapse fails). "
              "All rounds stay published; the pointer only moves on a double pass. From r4 on "
              "the floor is the prior champion re-measured in-kernel, and the paired margin must "
              "clear 0.005: the same champion scored 0.3107-0.3255 across eval seeds, so a win "
              "inside noise does not move the crown._")
            for _rnd, _label in (("r2", "Round 2 — QLoRA r128, full-range timesteps (recipe retired)"),
                                 ("r3", "Round 3 — distill-aware micro-LoRA (native few-step grid)"),
                                 ("r4", "Round 4 — champion-stacked refinement (micro-LoRA on r3 winner)")):
                _rs = [s for s in _rounds if s.get("round", "r2") == _rnd]
                if not _rs:
                    continue
                A("")
                A(f"**{_label}:**")
                A("")
                A("| Account (seed) | CLIP mean | vs base | Composition | Artifact |")
                A("|---|---|---|---|---|")
                for _s in _rs:
                    _cm = _s.get("clip_mean", 0)
                    _acc = _s.get("account", "?")
                    _tag = _tagmap.get(_acc, "x")
                    _bc = _s.get("baseline_clip", 0)
                    if _rnd == "r4":
                        _v = (f"above champion floor ({_cm:.4f} > {_bc:.4f})" if _bc and _cm > _bc
                              else f"below champion floor ({_cm:.4f} < {_bc:.4f})")
                    else:
                        _v = (f"beats base ({_cm:.4f} > {_bc:.4f})" if _bc and _cm > _bc
                              else f"below base ({_cm:.4f} < {_bc:.4f})")
                    _cr = _s.get("composition_ratio")
                    _comp = (f"{_cr:.2f} ({'ok' if _s.get('visual_ok') else 'smudge'})"
                             if isinstance(_cr, (int, float)) else "review pending")
                    A(f"| {_acc} (seed {_s.get('seed')}) | {_cm:.4f} | {_v} | {_comp} | "
                      f"[pocketwall-{_rnd}-artifact-{_tag}](https://www.kaggle.com/datasets/{_acc}/pocketwall-{_rnd}-artifact-{_tag}/) |")
                _noise_floor = {"r2": 0.0, "r3": 0.0, "r4": 0.005}
                _win = [s for s in _rs if s.get("beats_baseline") and s.get("visual_ok")
                        and (s.get("clip_mean", 0) - s.get("baseline_clip", 0)) > _noise_floor.get(_rnd, 0.0)]
                if _win:
                    _b = max(_win, key=lambda s: s.get("clip_mean", 0))
                    A("")
                    A(f"🏆 **New phone model: {_rnd}** ({_b.get('account')}, CLIP "
                      f"{_b.get('clip_mean'):.4f} vs base {_b.get('baseline_clip'):.4f}, composition ok). "
                      "All earlier rounds stay published; nothing is ever removed.")
                    if _rnd == "r3":
                        A(" Snapdragon NPU build: [`pocketwall-r3-qnn-b`](https://www.kaggle.com/datasets/jaigoyalbaiiiii/pocketwall-r3-qnn-b) "
                          "(precompiled QNN context binary + int8 ONNX source, AI Hub S24-family).")
                else:
                    A("")
                    if _rnd == "r4":
                        A(f"_{_rnd} trained cleanly but its margins sit inside the eval-seed noise "
                          f"floor (the unchanged champion scored 0.3107-0.3255 across the three "
                          f"kernels); the r3 champion retains the crown._")
                    else:
                        A(f"_{_rnd} has not passed the gate (CLIP floor + composition); the clean base remains the phone model._")
    else:
        A("_Quantization in progress — the CLIP-scored table with download links")
        A("appears here automatically once the quant kernels land._")
    A("")
    A("## Variant roadmap")
    A("")
    A("| Variant | Target device | Status |")
    A("|---|---|---|")
    A("| `cpu-int4` | everything | ✅ this run (universal baseline) |")
    A("| `tflite-gpu` | Pixel / Mali GPUs | 🔄 P4 — winner auto-converts |")
    A("| `qnn-v75` / `-v79` | Snapdragon Hexagon NPU (1-3s/wallpaper) | ⏳ P6 — needs a free")
    A("[Qualcomm AI Hub](https://app.aihub.qualcomm.com) API token (Settings → API Token),")
    A("then `pip install qai-hub && qai-hub configure --api_token <TOKEN>` on the VPS; the")
    A("compile job targets your moto's exact SoC (`adb shell getprop ro.soc.model`) |")
    A("")
    A("## On-device deployment (Android)")
    A("")
    A("The quantized artifacts are standard ONNX — they run on any modern Android")
    A("device via [ONNX Runtime](https://onnxruntime.ai) (`onnxruntime-android` AAR,")
    A("CPU execution; int4 block-wise ops supported on ARM64 in ORT ≥ 1.19).")
    A("")
    A("- **Recipe**: 4 steps, guidance scale 0.0 (turbo), 512×896, UniPC/DDIM scheduling")
    A("- **Expected speed**: ~10–25 s/wallpaper on flagship (Pixel 9 class),")
    A("  ~15–40 s on mid-range — CPU path, no NPU required")
    A("- **App assets**: bundle the CLIP BPE tokenizer files (`vocab.json` +")
    A("  `merges.txt` from the `stabilityai/sd-turbo` tokenizer) — static across")
    A("  all SD-1.x-family models, included in the app, not the artifact")
    A("- **Memory**: full int4 pipeline < 1.2 GB of weights; fits 12 GB devices")
    A("- **Test device: Moto Edge 60** — MediaTek Dimensity 7300 (`MT6878`), so the")
    A("  Snapdragon-only QNN binary does NOT apply to it: the fast path here is")
    A("  `tflite-gpu` (Mali-G615 GPU delegate), with `cpu-int4` as fallback. The QNN")
    A("  variant remains published for Snapdragon readers. One-line re-target if a")
    A("  Snapdragon test device is ever added.")
    A("")
    A("### Chipset coverage — why variants exist")
    A("")
    A("| Chipset | NPU accessible to third parties? | Best variant on that phone |")
    A("|---|---|---|")
    A("| Snapdragon (moto, Samsung US, OnePlus, Xiaomi) | ✅ Hexagon via Qualcomm QNN | `qnn` (~1-3s/wallpaper) |")
    A("| Google Tensor (Pixel) | ❌ TPU is closed; TFLite/AI Edge is the only door | `tflite-gpu` (Mali GPU) |")
    A("| Samsung Exynos (intl. flagships) | ❌ ENN is closed | `tflite-gpu` (Xclipse = Mali GPU) |")
    A("| MediaTek Dimensity (budget/mid) | ⚠️ APU needs enterprise NeuroPilot | `tflite-gpu` (GPU delegate) |")
    A("| Anything else / fallback | — | `cpu-int4` (universal baseline) |")
    A("")
    A("_This fragmentation is an industry openness problem, not a technical one:_")
    A("_every vendor's NPU needs its own compiler, SDK and op coverage. The `cpu-int4`")
    A("_baseline exists precisely so no device is left behind._")
    A("")
    A("## Use it on Android (integration sketch)")
    A("")
    A("```kotlin")
    A("// build.gradle.kts: implementation(\"com.microsoft.onnxruntime:onnxruntime-android:1.18.0\")")
    A("val env = OrtEnvironment.getEnvironment()")
    A("val session = env.createSession(\"unet.int8.onnx\") // from the winner artifact (1x4x112x64 latent)")
    A("val textEmb = clipTextEncoder(tokenize(prompt))    // 1x77x1024 (CLIP int8, bundled)")
    A("var latent = randLatent()                          // 1x4x112x64, pure noise")
    A("for (t in floatArrayOf(999f, 749f, 499f, 249f)) {  // SD-Turbo: 4 steps, guidance 0")
    A("    val noise = session.run(mapOf(")
    A("        \"sample\" to OnnxTensor.createTensor(env, latent),")
    A("        \"timestep\" to OnnxTensor.createTensor(env, floatArrayOf(t)),")
    A("        \"encoder_hidden_states\" to OnnxTensor.createTensor(env, textEmb)))")
    A("    latent = schedulerStep(latent, noise)")
    A("}")
    A("val wallpaper = vaeDecode(latent)                  // 1x3x512x896 -> Bitmap")
    A("```")
    A("")
    A("_Sketch, not the shipped app: it shows the whole integration --- pick the")
    A("artifact for the chipset (QNN binary on Snapdragon, TFLite/ONNX elsewhere),")
    A("run 4 UNet steps + one VAE decode entirely on-device. No server, no prompt")
    A("leaves the phone._")
    A("")
    A("## Data & licenses")
    A("")
    A("- Images: [Unsplash Lite](https://github.com/unsplash/datasets) (free license),")
    A("  auto-captioned with BLIP. No human faces by policy.")
    A("- Base weights: SD-Turbo lineage (CreativeML OpenRAIL-M).")
    A("- Code datasets/checkpoints rotate per Kaggle account; see `STATE.json` for pointers.")
    A("- Captioned corpus (canonical): [pocketwall-data-a](https://www.kaggle.com/datasets/priyankabaiiiii/pocketwall-data-a)"
      " — ~8.3k 512×896 tall crops + BLIP captions, Unsplash-sourced.")
    A("")
    A("## Repo map")
    A("")
    A("```text")
    A("babysitter/   state machine + systemd units (the only always-on component)")
    A("kernels/      Kaggle kernels, one dir per dispatchable job")
    A("configs/      dispatch configs injected into kernels via the store dataset")
    A("results/      stats, metrics, sample grids (committed every cycle)")
    A("app/          Android Compose demo (P5)")
    A("```")
    (REPO / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    REPO.mkdir(parents=True, exist_ok=True)
    cycle()
