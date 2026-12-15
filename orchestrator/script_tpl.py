"""Kaggle kernel entry point (runs ON Kaggle's GPU). Rendered from script_tpl.py
by the babysitter (ONLY_RE and STORE are substituted per account).
Extract repo tarball from the attached dataset -> restore previous results ->
install deps -> run this account's slice -> export results.csv + status."""
import os, shutil, subprocess, sys, time

ONLY_RE = "{{ONLY_RE}}"
STORE = "{{STORE}}"
REPO = "/kaggle/working/DL-IITB-SEM2"

tgz = f"/kaggle/input/{STORE}/repo.tgz"
# Kaggle mounts datasets asynchronously at startup — wait for it.
for _wait in range(90):
    if os.path.exists(tgz):
        break
    time.sleep(2)
else:
    raise FileNotFoundError(f"dataset tarball never mounted: {tgz}")
subprocess.run(["tar", "xzf", tgz, "-C", "/kaggle/working"], check=True)
assert os.path.isdir(REPO), f"repo extract failed: {REPO} not found"

results_dir = os.path.join(REPO, "core", "results")
os.makedirs(results_dir, exist_ok=True)
prev = f"/kaggle/input/{STORE}/results.csv"
if os.path.exists(prev):
    shutil.copy(prev, os.path.join(results_dir, "results.csv"))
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

env = dict(os.environ)
env["PY"] = sys.executable  # run_matrix.sh must use THIS python, not the old VM venv
env["SKIP_RE"] = "{{SKIP_RE}}"  # rendered per account; empty = run everything
if ONLY_RE:
    env["ONLY_RE"] = ONLY_RE
with open("/kaggle/working/matrix.log", "w") as log:
    subprocess.run(["bash", "scripts/run_matrix.sh"],
                   cwd=os.path.join(REPO, "core"),
                   stdout=log, stderr=subprocess.STDOUT, env=env)

res_csv = os.path.join(results_dir, "results.csv")
if os.path.exists(res_csv):
    shutil.copy(res_csv, "/kaggle/working/results.csv")
else:
    print("WARNING: no results.csv produced by the runner")
done = "MATRIX_DONE" in open("/kaggle/working/matrix.log").read()
open("/kaggle/working/MATRIX_STATUS", "w").write("DONE" if done else "PARTIAL")
print("KERNEL_FINISHED slice =", ONLY_RE or "all", "| done =", done)
