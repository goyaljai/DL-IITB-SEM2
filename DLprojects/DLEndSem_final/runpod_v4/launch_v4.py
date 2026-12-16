#!/usr/bin/env python3
"""v4 (SEntFiN, 15 Dec 2026): code from /workspace/sentfin/code, runner v4/runner_v4.py, start runs = --runs-file only.
Build a job and start it on a new RunPod pod.
python3 launch.py NAME --plans H7 H8 H3 [--split H4:0:3] [--standin] [--gpu "NVIDIA GeForce RTX 4090"]
Before: /workspace/kaggle/merge/drive_runs.jsonl must be fresh from Drive (< 40 min)."""
import argparse, io, json, os, shutil, sys, tarfile, time
from pathlib import Path
sys.path.insert(0, "/workspace/runpod")
import rp

ap = argparse.ArgumentParser()
ap.add_argument("name"); ap.add_argument("--plans", nargs="+", required=True)
ap.add_argument("--split", action="append", default=[]); ap.add_argument("--standin", action="store_true")
ap.add_argument("--reverse", nargs="*", default=[]); ap.add_argument("--skip-check", action="store_true"); ap.add_argument("--gpu", action="append"); ap.add_argument("--max-age-min", type=float, default=40); ap.add_argument("--custom"); ap.add_argument("--runs-file"); ap.add_argument("--art-only", nargs="*")
a = ap.parse_args()

K = Path("/workspace/kaggle")
drive = max([rp.ROOT / "merge/drive_runs.jsonl", K / "merge/drive_runs.jsonl"], key=lambda f: f.stat().st_mtime)
if a.runs_file: drive = Path(a.runs_file)
age = (time.time() - drive.stat().st_mtime) / 60
if age > a.max_age_min:
    sys.exit(f"drive_runs.jsonl is {age:.0f} min old; refresh it from Drive first")
text = drive.read_text()
if text and not text.endswith("\n"):
    text += "\n"
ids = {json.loads(l)["run_id"] for l in text.splitlines() if l.strip()}
extra = ""   # v4: the start file is exactly --runs-file (no extra merge)
job = rp.ROOT / "jobs" / a.name
job.mkdir(parents=True, exist_ok=True)
(job / "runs.jsonl").write_text(text + extra)
split = {s.split(":")[0]: [int(s.split(":")[1]), int(s.split(":")[2])] for s in a.split}
(job / "plans.json").write_text(json.dumps(dict(custom=json.load(open(a.custom)) if a.custom else {}, plans=a.plans, split=split, standin_all=a.standin, reverse=a.reverse, skip_check=a.skip_check,
                                                written=time.strftime("%Y-%m-%d %H:%M:%S %z"))))
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    for f in Path("/workspace/sentfin/code").iterdir():
        if f.suffix in (".ipynb", ".json") and f.name != "dataset-metadata.json":
            tar.add(f, arcname=f"code/{f.name}")
    tar.add(job / "runs.jsonl", arcname="runs.jsonl"); tar.add(job / "plans.json", arcname="plans.json")
    tar.add(rp.ROOT / "v4/runner_v4.py", arcname="runner.py"); tar.add(rp.ROOT / "pod_setup.sh", arcname="pod_setup.sh")
    if a.art_only and "H8" not in a.plans:   # art_only_any: bundle the named model files for any plan (H9e)
        for d in [K / "artifacts_dataset"] + [p for p in (K / "merge/staged/artifacts", rp.ROOT / "merge/staged/artifacts") if p.exists()]:
            for f in d.glob("*.pt"):
                if f.name in a.art_only and f"artifacts/{f.name}" not in tar.getnames():
                    tar.add(f, arcname=f"artifacts/{f.name}")
    if "H8" in a.plans:
        arts = [K / "artifacts_dataset"] + [p for p in (K / "merge/staged/artifacts", rp.ROOT / "merge/staged/artifacts") if p.exists()]
        for d in arts:
            for f in list(d.glob("E1_phrasebank_*.pt")) + list(d.glob("E1_dialogsum_*.pt")):
                if a.art_only is not None and f.name not in a.art_only:
                    continue
                if f.stat().st_size < 400 * 2**20:
                    tar.add(f, arcname=f"artifacts/{f.name}")
data = buf.getvalue()
print(f"{a.name}: state {len((text + extra).splitlines())} lines, plans {a.plans}, split {split}, bundle {len(data)//1024} KB", flush=True)

pod, gpu, cloud = rp.create_pod("dlendsem-" + a.name, a.gpu)
pid = pod["id"]
rp.update_pod(a.name, **dict(id=pid, gpu=gpu, cloud=cloud, cost_per_hr=pod.get("costPerHr"), plans=a.plans, split=split,
                         launched=time.time(), last_progress=time.time(), status="starting", start_ids=len(ids)))

ip = port = None
for _ in range(90):
    try:
        p = rp.get_pod(pid); ip, port = rp.ssh_target(p)
    except Exception as e:
        print("get_pod:", str(e)[:150], flush=True)
    if ip:
        break
    time.sleep(10)
if not ip:
    print("no public ssh after 15 min; terminating", flush=True); rp.terminate(pid)
    rp.update_pod(a.name, status="failed_start"); sys.exit(1)
print(f"ssh root@{ip} -p {port}", flush=True)
for _ in range(40):
    try:
        if rp.ssh(ip, port, "echo ok", timeout=40).returncode == 0:
            break
    except Exception:
        pass
    time.sleep(10)
r = rp.ssh(ip, port, "mkdir -p /workspace/job && tar xzf - -C /workspace/job && ls /workspace/job | head", stdin=data, timeout=300)
print(r.stdout.decode()[-300:], r.stderr.decode()[-300:], flush=True)
r = rp.ssh(ip, port, "bash /workspace/job/pod_setup.sh", timeout=1200)
out = r.stdout.decode() + r.stderr.decode()
print(out[-1500:], flush=True)
rp.update_pod(a.name, ip=ip, port=port, status="running" if "STARTED" in out else "setup_failed",
                                               last_progress=time.time())
