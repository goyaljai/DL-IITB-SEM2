"""Kaggle kernel entry point (runs ON Kaggle's GPU).
Clone repo -> restore previous results -> install deps -> run matrix ->
export updated results.csv + status marker. Idempotent: resumes where
the previous Kaggle session stopped."""
import os, shutil, subprocess, sys

REPO = "/kaggle/working/DL-IITB-SEM2"
subprocess.run(["git", "clone", "-b", "jai",
                "https://github.com/goyaljai/DL-IITB-SEM2.git", REPO], check=True)

results_dir = os.path.join(REPO, "core", "results")
os.makedirs(results_dir, exist_ok=True)
prev = "/kaggle/input/peft-results-store/results.csv"
if os.path.exists(prev):
    shutil.copy(prev, os.path.join(results_dir, "results.csv"))
    print("resumed from previous session results")

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "peft", "datasets", "evaluate", "rouge-score",
                "bitsandbytes", "rdkit"], check=True)

env = dict(os.environ)
env["SKIP_RE"] = "simplexlora"  # port still pending; configs auto-skip
with open("/kaggle/working/matrix.log", "w") as log:
    subprocess.run(["bash", "scripts/run_matrix.sh"],
                   cwd=os.path.join(REPO, "core"),
                   stdout=log, stderr=subprocess.STDOUT, env=env)

shutil.copy(os.path.join(results_dir, "results.csv"),
            "/kaggle/working/results.csv")
done = "MATRIX_DONE" in open("/kaggle/working/matrix.log").read()
open("/kaggle/working/MATRIX_STATUS", "w").write("DONE" if done else "PARTIAL")
print("KERNEL_FINISHED done =", done)
