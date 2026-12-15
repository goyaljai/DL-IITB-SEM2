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

GPU_NEED_HOURS = {"pw-dataprep-a": 4.0, "pw-dataprep-b": 4.0, "pw-dataprep-c": 4.0,
                  "pw-toy": 0.0, "pw-lora-*": 6.0}
MAX_RETRIES = 2
MAX_DISPATCH_PER_ACCOUNT_PER_DAY = 4      # plausibility cap on kernel pushes
MAX_HARVEST_DIRS_PER_KERNEL = 2           # disk cap: prune old harvest dirs
DRYRUN = os.environ.get("PW_DRYRUN") == "1"


def utcnow():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg):
    line = f"[{utcnow()}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a") as f:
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
    return json.loads(STATE_PATH.read_text())


def save_state(st):
    st["updated_at"] = utcnow()
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=2, ensure_ascii=False))
    tmp.replace(STATE_PATH)


def hist(st, event, detail=""):
    st["history"].append({"ts": utcnow(), "event": event, "detail": detail[:300]})
    del st["history"][:-200]


# ---------------------------------------------------------------- kaggle ops

def quota_gpu_hours(acc):
    """Return remaining weekly GPU hours (float) or None if unparseable."""
    if DRYRUN:
        return 25.0
    try:
        rc, out, err = sh([str(VENV / "kaggle"), "quota"], env=kaggle_env(acc), timeout=120)
        text = out + err
        m = re.search(r"GPU[^\n]*?([\d.]+)\s*(?:h|hr|hour)", text, re.I)
        if m:
            return float(m.group(1))
        m = re.search(r"([\d.]+)\s*(?:h|hr|hour)[^\n]*GPU", text, re.I)
        if m:
            return float(m.group(1))
    except Exception as e:
        log(f"quota({acc}) failed: {e}")
    return None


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
                    or rel.startswith("kernels/.*") or "/.ipynb_checkpoints" in rel:
                continue
            if p.is_file():
                t.add(p, arcname=rel, recursive=False)
    meta = {"title": f"pocketwall-store-{tag}", "id": f"{acc}/pocketwall-store-{tag}",
            "licenses": [{"name": "CC0-1.0"}]}
    (sd / "dataset-metadata.json").write_text(json.dumps(meta, indent=1))
    rc, out, err = sh([str(VENV / "kaggle"), "datasets", "version", "-p", str(sd),
                       "-m", f"code sync {utcnow()}"], env=kaggle_env(acc), timeout=2400)
    if rc != 0 and ("404" in out + err or "not found" in (out + err).lower()
                    or "409" in out + err or "403" in out + err
                    or "have access" in (out + err).lower()):
        log(f"store-{tag}: version failed ({(out+err)[:120]}), trying create")
        rc, out, err = sh([str(VENV / "kaggle"), "datasets", "create", "-p", str(sd)],
                          env=kaggle_env(acc), timeout=2400)
    if rc != 0:
        raise RuntimeError(f"store-{tag} update failed: {(out + err)[:300]}")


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
    job["retries"] = 0
    hist(st, "dispatch", f"{acc}/{job['kernel']}")
    log(f"dispatched {acc}/{job['kernel']}")


def kernel_status(acc, slug):
    if DRYRUN:
        return "complete"
    rc, out, err = sh([str(VENV / "kaggle"), "kernels", "status", f"{acc}/{slug}"],
                      env=kaggle_env(acc), timeout=120)
    s = (out + err).lower()
    for st_name in ("cancelack", "complete", "error", "running", "queued"):
        if st_name in s:
            return st_name
    return "unknown"


def bump_dataset(acc, slug_title, src_dir):
    """Version (or create) a per-account dataset from a local dir."""
    tag = ACCOUNTS[acc]["tag"]
    meta = {"title": slug_title, "id": f"{acc}/{slug_title}",
            "licenses": [{"name": "CC0-1.0"}]}
    (src_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=1))
    rc, out, err = sh([str(VENV / "kaggle"), "datasets", "version", "-p", str(src_dir),
                       "-m", f"update {utcnow()}"], env=kaggle_env(acc), timeout=7200)
    if rc != 0 and ("404" in out + err or "not found" in (out + err).lower()
                    or "403" in out + err or "have access" in (out + err).lower()):
        rc, out, err = sh([str(VENV / "kaggle"), "datasets", "create", "-p", str(src_dir)],
                          env=kaggle_env(acc), timeout=7200)
    if rc != 0:
        raise RuntimeError(f"dataset {slug_title} bump failed: {(out + err)[:300]}")


def harvest(acc, job, st):
    if DRYRUN:
        # fabricate minimal artifacts so the full state machine is exercised
        dest = REPO / "results" / ("toy" if job["kernel"] == "pw-toy" else "dataprep")
        dest.mkdir(parents=True, exist_ok=True)
        if job["kernel"] == "pw-toy":
            (dest / f"{acc}.json").write_text(json.dumps({"ok": True, "dryrun": True}))
        else:
            (dest / f"stats-{acc}.json").write_text(json.dumps(
                {"account": acc, "shard": 0, "total": 3, "kept": 0,
                 "captioned": 0, "dur_s": 0, "dryrun": True}, indent=2))
        st["artifacts"].setdefault(job["kernel"], {})[acc] = {
            "harvested_at": utcnow(), "dryrun": True}
        job["action"] = "done"
        hist(st, "harvest", f"DRYRUN {acc}/{job['kernel']}")
        return
    outdir = HARVEST / f"{job['kernel']}-{int(time.time())}"
    outdir.mkdir(parents=True, exist_ok=True)
    rc, out, err = sh([str(VENV / "kaggle"), "kernels", "output", f"{acc}/{job['kernel']}",
                       "-p", str(outdir)], env=kaggle_env(acc), timeout=7200)
    if rc != 0:
        raise RuntimeError(f"kernels output failed: {(out + err)[:200]}")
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
        stats_p = None
        for p in outdir.rglob("stats.json"):
            stats_p = p
            break
        if not stats_p:
            raise RuntimeError("no stats.json in dataprep output")
        stats = json.loads(stats_p.read_text())
        res = REPO / "results" / "dataprep"
        res.mkdir(parents=True, exist_ok=True)
        (res / f"stats-{acc}.json").write_text(json.dumps(stats, indent=2))
        cap = None
        for p in outdir.rglob("captions_*.jsonl"):
            cap = p
            break
        if cap:
            shutil.copy(cap, res / f"captions_{ACCOUNTS[acc]['tag']}.jsonl")
        for p in outdir.rglob("thumbnail_grid*.png"):
            g = REPO / "results" / "samples"
            g.mkdir(parents=True, exist_ok=True)
            shutil.copy(p, g / f"grid-{acc}.png")
        # heavy processed data -> per-account dataset
        proc = None
        for p in outdir.rglob("processed"):
            proc = p
            break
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


def cycle():
    st = load_state()
    st["cycle"] = int(st.get("cycle", 0)) + 1
    log(f"=== cycle {st['cycle']} start")
    for acc, accst in st["accounts"].items():
        accst["quota_gpu_remaining"] = quota_gpu_hours(acc)
        accst["quota_checked_at"] = utcnow()
        job = accst.get("job")
        try:
            if job is None:
                # claim next plan item for this account whose deps are met
                for item in st["plan"]:
                    if item["account"] != acc or item["done"]:
                        continue
                    when = item.get("when", "now")
                    if when == "now" or when.startswith("after:") and \
                            when.split("after:", 1)[1] in st["done_kernels"]:
                        item["done"] = True
                        job = {"kernel": item["kernel"], "phase": item["phase"],
                               "action": "dispatch", "retries": 0}
                        accst["job"] = job
                        break
            if job is None or job["action"] in ("done", "idle"):
                accst["job"] = job
                continue
            if job["action"] == "dispatch":
                need = 0.0
                for k, v in GPU_NEED_HOURS.items():
                    if k == job["kernel"] or (k.endswith("*") and job["kernel"].startswith(k[:-1])):
                        need = v
                q = accst.get("quota_gpu_remaining")
                if q is not None and q < need:
                    log(f"{acc}: quota {q}h < needed {need}h — defer")
                    job["last_error"] = f"deferred: quota {q}h"
                    continue
                today = utcnow()[:10]
                disp = accst.get("dispatched_today", {})
                if disp.get("date") != today:
                    disp = {"date": today, "count": 0}
                if disp["count"] >= MAX_DISPATCH_PER_ACCOUNT_PER_DAY:
                    log(f"{acc}: daily dispatch cap reached ({disp['count']}) — defer")
                    job["last_error"] = "deferred: daily dispatch cap"
                    accst["dispatched_today"] = disp
                    continue
                disp["count"] += 1
                accst["dispatched_today"] = disp
                dispatch(acc, job, st)
                accst["last_error"] = None
            elif job["action"] == "poll":
                status = kernel_status(acc, job["kernel"])
                log(f"{acc}/{job['kernel']}: {status}")
                if status == "complete":
                    harvest(acc, job, st)
                    new_job = on_complete_next(acc, job, st)
                    accst["last_error"] = None
                    if new_job is not None:
                        job = new_job
                        log(f"{acc}: plan advances -> {job['kernel']} (dispatch next cycle)")
                elif status in ("error", "cancelack"):
                    job["retries"] = int(job.get("retries", 0)) + 1
                    if job["retries"] <= MAX_RETRIES:
                        log(f"{acc}/{job['kernel']} errored, retry {job['retries']}")
                        job["action"] = "dispatch"
                    else:
                        job["action"] = "failed"
                        accst["last_error"] = f"kernel failed after {MAX_RETRIES} retries"
                        hist(st, "fail", f"{acc}/{job['kernel']}")
                # queued/running/unknown -> keep polling next cycle
        except subprocess.TimeoutExpired as e:
            job["last_error"] = f"timeout: {e}"[:200]
            log(f"timeout on {acc}: {e}")
        except Exception as e:
            job["last_error"] = str(e)[:300]
            accst["last_error"] = str(e)[:300]
            log(f"ERROR {acc}: {e}")
        accst["job"] = job
    prune_harvest()
    save_state(st)
    render_readme(st)
    log(f"=== cycle {st['cycle']} end")


def prune_harvest():
    """Keep only the newest MAX_HARVEST_DIRS_PER_KERNEL harvest dirs per kernel."""
    if not HARVEST.is_dir():
        return
    groups = {}
    for d in HARVEST.iterdir():
        if not d.is_dir():
            continue
        slug = d.name.rsplit("-", 1)[0]
        groups.setdefault(slug, []).append(d)
    for slug, dirs in groups.items():
        dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for old in dirs[MAX_HARVEST_DIRS_PER_KERNEL:]:
            shutil.rmtree(old, ignore_errors=True)
            log(f"pruned harvest dir {old.name}")


# ---------------------------------------------------------------- README

def render_readme(st):
    lines = []
    A = lines.append
    A("# PocketWall 🖼️ — a wallpaper-generating diffusion model, trained forever on free GPUs")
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
    A(f"| Phase | Cycle | Updated (UTC) |")
    A(f"|---|---|---|")
    A(f"| {st['phase']} | {st['cycle']} | {st['updated_at']} |")
    A("")
    A("| Account | GPU quota left | Current job | Status |")
    A("|---|---|---|---|")
    for acc, accst in st["accounts"].items():
        job = accst.get("job") or {}
        q = accst.get("quota_gpu_remaining")
        q = f"{q} h" if q is not None else "n/a"
        A(f"| {acc} ({accst['tag'].upper()}) | {q} | {job.get('kernel','-')} ({job.get('action','idle')}) | {accst.get('last_error') or 'ok'} |")
    A("")
    A("## Pipeline")
    A("")
    A("```mermaid")
    A("flowchart LR")
    A('  VPS["VPS babysitter\\n(flock + systemd timer)"] -->|quota-aware dispatch| K1["Kaggle A\\nT4×?"]')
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
    A("## Recent cycles")
    A("")
    A("| When (UTC) | Event | Detail |")
    A("|---|---|---|")
    for h in reversed(st.get("history", [])[-12:]):
        A(f"| {h['ts']} | {h['event']} | {h['detail']} |")
    A("")
    A("## Artifacts")
    A("")
    arts = st.get("artifacts", {})
    if arts:
        for k, v in arts.items():
            for acc, meta in v.items():
                ds = meta.get("dataset", "")
                A(f"- `{k}` on {acc}: harvested {meta.get('harvested_at','?')}" + (f" → dataset `{ds}`" if ds else ""))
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
    A("## Data & licenses")
    A("")
    A("- Images: [Unsplash Lite](https://github.com/unsplash/datasets) (free license),")
    A("  auto-captioned with BLIP. No human faces by policy.")
    A("- Base weights: SD-Turbo lineage (CreativeML OpenRAIL-M).")
    A("- Code datasets/checkpoints rotate per Kaggle account; see `STATE.json` for pointers.")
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
    (REPO / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    REPO.mkdir(parents=True, exist_ok=True)
    cycle()
