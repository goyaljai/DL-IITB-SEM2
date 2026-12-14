"""Kaggle kernel entry point (runs ON Kaggle's GPU). Rendered from script_tpl.py
by the babysitter (ONLY_RE and STORE are substituted per account).
Clone repo -> restore this account's previous results -> install deps ->
run its slice of the matrix -> export results.csv + status marker."""
import os, shutil, subprocess, sys

ONLY_RE = "{{ONLY_RE}}"
STORE = "{{STORE}}"
REPO = "/kaggle/working/DL-IITB-SEM2"
subprocess.run(["git", "clone", "-b", "jai",
                "https://github.com/goyaljai/DL-IITB-SEM2.git", REPO], check=True)

results_dir = os.path.join(REPO, "core", "results")
os.makedirs(results_dir, exist_ok=True)
prev = f"/kaggle/input/{STORE}/results.csv"
if os.path.exists(prev):
    shutil.copy(prev, os.path.join(results_dir, "results.csv"))
    print("resumed from previous session results")

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "peft", "datasets", "evaluate", "rouge-score",
                "bitsandbytes", "rdkit"], check=True)

env = dict(os.environ)
env["SKIP_RE"] = "simplexlora"  # port still pending; configs auto-skip
if ONLY_RE:
    env["ONLY_RE"] = ONLY_RE
with open("/kaggle/working/matrix.log", "w") as log:
    subprocess.run(["bash", "scripts/run_matrix.sh"],
                   cwd=os.path.join(REPO, "core"),
                   stdout=log, stderr=subprocess.STDOUT, env=env)

shutil.copy(os.path.join(results_dir, "results.csv"),
            "/kaggle/working/results.csv")
done = "MATRIX_DONE" in open("/kaggle/working/matrix.log").read()
open("/kaggle/working/MATRIX_STATUS", "w").write("DONE" if done else "PARTIAL")
print("KERNEL_FINISHED slice =", ONLY_RE or "all", "| done =", done)
