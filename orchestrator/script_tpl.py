"""Kaggle kernel entry point (runs ON Kaggle's GPU). Rendered from script_tpl.py
by the babysitter, which substitutes ONLY_RE / STORE / SKIP_RE and EMBEDS the
repo tarball (+ previous results) as base64 directly into this file.

WHY THE REPO IS EMBEDDED IN THE SCRIPT (not cloned, not a dataset):
  v1: git clone of the private repo fails anonymously (exit 128).
  v2: shipping repo.tgz in a Kaggle dataset failed twice — first the tarball
      was EMPTY (the VPS clone ran before its deploy key existed), then
      kernels stopped seeing the mount at all (probe showed /kaggle/input
      contained only ['datasets']). Embedding kills the dependency entirely.

WHAT THIS SCRIPT DOES, IN ORDER:
  1. Decodes and extracts the embedded repo tarball.
  2. Restores the previous session's results.csv if embedded (resume support).
  3. Installs pip deps (peft, datasets, rouge-score, bitsandbytes, rdkit) —
     every package here is used; an earlier list included `evaluate`, which
     Kaggle's index doesn't serve.
  4. Starts a thread syncing results.csv to /kaggle/working every 5 min —
     results survive Kaggle's 12h session kill and are visible mid-run.
  5. Runs core/scripts/run_matrix.sh with THIS kernel's python (PY env — an
     earlier version pointed at a deleted VM's venv), teeing output to both
     matrix.log and the Kaggle console for live debugging.
  6. Exports results.csv + a DONE/PARTIAL status marker for the babysitter.
"""
import os, shutil, subprocess, sys, time

ONLY_RE = "{{ONLY_RE}}"
STORE = "{{STORE}}"
REPO = "/kaggle/working/DL-IITB-SEM2"

# Repo travels INSIDE this script (Kaggle dataset mounts proved unreliable).
# Babysitter embeds repo.tgz (and previous results.csv) as base64 at render time.
import base64
tgz_path = "/kaggle/working/repo.tgz"
with open(tgz_path, "wb") as _f:
    _f.write(base64.b64decode("{{REPO_B64}}".encode()))
subprocess.run(["tar", "xzf", tgz_path, "-C", "/kaggle/working"], check=True)
assert os.path.isdir(REPO), f"repo extract failed: {REPO} not found"

results_dir = os.path.join(REPO, "core", "results")
os.makedirs(results_dir, exist_ok=True)
_prev_b64 = "{{RESULTS_B64}}"
if _prev_b64:
    with open(os.path.join(results_dir, "results.csv"), "wb") as _f:
        _f.write(base64.b64decode(_prev_b64.encode()))
    print("resumed from previous session results")

# Export progress every 5 min: results must survive a session kill (12h cap)
# and be visible mid-run, not only at the very end.
import threading, time
def _sync_loop():
    while True:
        time.sleep(300)
        try:
            src = os.path.join(results_dir, "results.csv")
            if os.path.exists(src):
                shutil.copy(src, "/kaggle/working/results.csv")
        except Exception:
            pass
threading.Thread(target=_sync_loop, daemon=True).start()

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "peft", "datasets", "rouge-score",
                "bitsandbytes", "rdkit"], check=True)

# Kaggle's base image preinstalls torchao 0.10.0, but current peft hard-raises
# on anything < 0.16 when wrapping plain (non-quantized) Linear layers with LoRA
# — every LoRA arm died on v1 with "incompatible version of torchao" (QLoRA was
# unaffected: the bnb-4bit dispatcher claims its layers first). Nothing we use
# imports torchao, so remove it rather than upgrade (an upgrade could demand a
# newer torch than the image ships). With torchao gone, peft's
# is_torchao_available() returns False and LoRA uses the default dispatcher.
# check=False: this cleanup must never block the run if torchao is absent.
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"],
               check=False)

env = dict(os.environ)
# Pin to ONE GPU. Kaggle hands us T4x2 and HF Trainer silently wraps the model
# in DataParallel; that breaks every method built on manual hooks — prefix-tuning
# v2 died at step 0 with "tensors on cuda:1 vs cuda:0 (wrapper_CUDA_cat)" because
# hook-created tensors land on the default cuda:0 while the replica runs on
# cuda:1. SimplexLoRA/adapter hooks are the same bug class, and we can't test DP
# locally (no 2-GPU box). Single GPU is deterministic AND keeps every arm on
# identical hardware, so the report's latency/train_min columns stay comparable.
env["CUDA_VISIBLE_DEVICES"] = "0"
env["PY"] = sys.executable  # run_matrix.sh must use THIS python, not the old VM venv
env["SKIP_RE"] = "{{SKIP_RE}}"  # rendered per account; empty = run everything
if ONLY_RE:
    env["ONLY_RE"] = ONLY_RE
# tee: progress lands in matrix.log AND the kaggle console (live debug visibility)
run = subprocess.run(
    ["bash", "-c", "bash scripts/run_matrix.sh 2>&1 | tee /kaggle/working/matrix.log"],
    cwd=os.path.join(REPO, "core"), env=env)
print("matrix runner exit code:", run.returncode)

res_csv = os.path.join(results_dir, "results.csv")
if os.path.exists(res_csv):
    shutil.copy(res_csv, "/kaggle/working/results.csv")
else:
    print("WARNING: no results.csv produced by the runner")
done = "MATRIX_DONE" in open("/kaggle/working/matrix.log").read()
open("/kaggle/working/MATRIX_STATUS", "w").write("DONE" if done else "PARTIAL")
print("KERNEL_FINISHED slice =", ONLY_RE or "all", "| done =", done)
