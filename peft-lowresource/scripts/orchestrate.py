"""Unattended runner with a thermal safety guard.

* Watches GPU temperature every 15 s.
* If it is >= TRIP_C for 4 readings in a row (~1 min): kills ONLY this project's
  experiment processes (run_all.py / src.run / benchmark_efficiency.py), waits until
  the GPU stays <= COOL_C for 10 min, then resumes (finished runs are skipped).
* After MAX_TRIPS trips it stops for good and writes SAFETY_STOP.txt.
* When every experiment stream has finished it runs the efficiency benchmark
  (alone on the GPU) and the analysis, then exits.

    python scripts/orchestrate.py      (log: logs_orchestrator.txt)
"""
import datetime as dt
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(Path.home() / "venvs" / "peft" / "Scripts" / "python.exe")
LOG = ROOT / "logs_orchestrator.txt"
TRIP_C, COOL_C, MAX_TRIPS = 88, 70, 3
STREAMS = [("phrasebank", "main,rank,quant,vtokens,lowdata,adapters", "logs_stream_pb.txt"),
           ("dolly", "main,rank,quant,vtokens,lowdata,adapters", "logs_stream_dolly.txt"),
           ("dialogsum", "sota,main,rank,quant,vtokens,lowdata,adapters", "logs_stream_ds.txt")]
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8"}


def log(msg):
    line = f"[{dt.datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def gpu_temp():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=30).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:
        return None


PS_FILTER = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object "
             "{ $_.CommandLine -match 'run_all\\.py|src\\.run|benchmark_efficiency\\.py' }")


def experiment_pids():
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          PS_FILTER + " | ForEach-Object { $_.ProcessId }"],
                         capture_output=True, text=True).stdout
    return [int(x) for x in out.split() if x.strip().isdigit()]


def streams_running():
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          PS_FILTER + " | Where-Object { $_.CommandLine -match 'run_all\\.py' } | "
                          "Measure-Object | ForEach-Object { $_.Count }"],
                         capture_output=True, text=True).stdout.strip()
    return int(out or 0)


def kill_experiments():
    # launchers (run_all) first so they cannot start new runs, then the workers
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    PS_FILTER + " | Where-Object { $_.CommandLine -match 'run_all\\.py' } | "
                    "ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"])
    time.sleep(2)
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    PS_FILTER + " | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"])


def launch_streams():
    for task, groups, logf in STREAMS:
        with open(ROOT / logf, "a", encoding="utf-8") as f:
            subprocess.Popen([PY, "scripts/run_all.py", "--group", groups, "--task", task],
                             cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=ENV)
    log("launched experiment streams")


def remaining():
    out = subprocess.run([PY, "scripts/run_all.py", "--group",
                          "main,rank,quant,vtokens,lowdata,adapters,sota", "--dry"],
                         cwd=ROOT, capture_output=True, text=True, env=ENV).stdout
    first = out.splitlines()[0] if out else ""
    try:
        return int(first.split(",")[-1].split()[0])
    except Exception:
        return -1


def cool_down():
    log(f"cooling: waiting for <= {COOL_C}C for 10 consecutive minutes")
    ok = 0
    while ok < 40:
        t = gpu_temp()
        ok = ok + 1 if (t is not None and t <= COOL_C) else 0
        time.sleep(15)
    log("cooled down")


def guarded(phase_running):
    """Watch temperature while `phase_running()` is true. Returns True if it tripped."""
    hot = 0
    while phase_running():
        t = gpu_temp()
        hot = hot + 1 if (t is not None and t >= TRIP_C) else 0
        if hot >= 4:
            log(f"THERMAL TRIP: GPU {t}C >= {TRIP_C}C for ~1 min -> stopping experiments")
            kill_experiments()
            return True
        time.sleep(15)
    return False


def main():
    log("orchestrator started")
    trips, launches = 0, 0
    # phase 1: experiment grid
    while True:
        if streams_running() == 0:
            left = remaining()
            if left == 0:
                break
            if launches >= 3 + trips:
                log(f"{left} runs still missing after {launches} passes (failing runs?) -> moving on")
                break
            launches += 1
            log(f"{left} runs left and no stream running -> launching")
            launch_streams()
            time.sleep(30)
        if guarded(lambda: streams_running() > 0):
            trips += 1
            if trips >= MAX_TRIPS:
                (ROOT / "SAFETY_STOP.txt").write_text(
                    f"Stopped at {dt.datetime.now()} after {trips} thermal trips (GPU >= {TRIP_C}C).\n"
                    "Finished results are saved; restart with: python scripts/orchestrate.py\n")
                log("too many trips -> permanent stop (SAFETY_STOP.txt)")
                return
            cool_down()
            continue
        # streams exited on their own: loop re-checks remaining (relaunches if a run failed)
        left = remaining()
        log(f"streams finished, {left} runs left")
        if left <= 0:
            break
    log("experiment grid complete")

    # phase 2: efficiency benchmark, alone on the GPU, also guarded
    for attempt in range(3):
        with open(ROOT / "logs_bench.txt", "w", encoding="utf-8") as f:
            p = subprocess.Popen([PY, "scripts/benchmark_efficiency.py"], cwd=ROOT, stdout=f,
                                 stderr=subprocess.STDOUT, env=ENV)
        if not guarded(lambda: p.poll() is None):
            log(f"benchmark finished (rc={p.returncode})")
            break
        cool_down()

    # phase 3: analysis
    for extra in ([], ["--appendix"]):
        r = subprocess.run([PY, "scripts/analyze.py", *extra], cwd=ROOT, capture_output=True,
                           text=True, env=ENV)
        log(f"analyze {' '.join(extra)} rc={r.returncode} {r.stdout.strip().splitlines()[-1:]}")
    log("ALL DONE")


if __name__ == "__main__":
    sys.exit(main())
