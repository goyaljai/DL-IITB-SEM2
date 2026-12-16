#!/usr/bin/env python3
"""v4 monitor (SEntFiN + DialogSum/ChEBI extra seeds, 15 Dec 21:40): pods v4-*, start balance 10.79, stop all at 9.60 spent or 04:00 BKK 16 Dec.
(was: v3 monitor (15 Dec): prefix reruns + DialogSum seeds. Only pods named v2-*.
Every 2 min: pull runs/predictions (watcher.pull/stage), terminate a pod on DONE / crash / stall / setup failure.
Stops ALL pods if v3 spend >= 3.00 USD (or projected >= 3.40 within 2 ticks) or at 02:30 Bangkok 15 Dec."""
import sys, time, datetime, traceback
sys.path.insert(0, "/workspace/runpod")
import rp, watcher
from watcher import pull, stage, finish, log
BKK = datetime.timezone(datetime.timedelta(hours=7))
DEADLINE = datetime.datetime(2026, 12, 16, 4, 0, tzinfo=BKK).timestamp()
START_BAL = 10.79
CAP, PROJ = 9.60, 9.90
TICK, STALL, GRACE = 120, 45 * 60, 35 * 60
TERM = watcher.TERMINAL | {"setup_failed_terminated"}

def v2pods(s):
    return {k: p for k, p in s["pods"].items() if k.startswith("v4-")}

def stop_all(reason):
    s = rp.load_state()
    for k, p in v2pods(s).items():
        if p.get("status") not in TERM and p.get("id"):
            finish(k, p, reason)
    for p in rp.list_pods():
        if p.get("desiredStatus") != "TERMINATED":
            rp.terminate(p["id"])

def tick():
    now = time.time()
    if now >= DEADLINE:
        log("v3 deadline: stop all"); stop_all("deadline"); return False
    bal, rate = rp.balance(); spent = START_BAL - bal
    log(f"v3 balance {bal:.2f}, v3 spent {spent:.2f}, rate {rate:.2f}/hr")
    if spent >= CAP or spent + rate * (2 * TICK / 3600) >= PROJ:
        log("v3 spend cap: stop all"); stop_all("spend_stop"); return False
    s = rp.load_state(); pods = v2pods(s)
    for k, p in pods.items():
        st = p.get("status")
        if st in TERM:
            continue
        try:
            if st == "setup_failed":
                ok = rp.terminate(p["id"]); rp.update_pod(k, status="setup_failed_terminated", ended=time.time()); log(k, "setup failed -> terminated"); continue
            if st == "starting":
                if now - p.get("launched", now) > GRACE + 600:
                    finish(k, p, "stalled")
                continue
            info = pull(k, p)
            n, fin = stage(k)
            if fin > p.get("finished", 0):
                rp.update_pod(k, finished=fin, last_progress=now)
                p["last_progress"] = now
            log(k, f"running={info.get('running')} finished={fin} done={'yes' if info.get('done') else 'no'}")
            if info.get("done"):
                finish(k, p, "done")
            elif info.get("running") == 0:
                finish(k, p, "crashed")
            elif now - p.get("last_progress", now) > STALL and now - p.get("launched", now) > GRACE:
                finish(k, p, "stalled")
        except Exception as e:
            log(k, "tick error", str(e)[:200])
    s = rp.load_state(); pods = v2pods(s)
    if pods and all(p.get("status") in TERM for p in pods.values()) and len(pods) >= EXPECT:
        log("v3 all pods finished"); return False
    return True

EXPECT = int(sys.argv[1]) if len(sys.argv) > 1 else 4
if __name__ == "__main__":
    while True:
        try:
            if not tick():
                break
        except Exception:
            log("v3 tick crashed", traceback.format_exc()[-400:])
        time.sleep(TICK)
    for p in rp.list_pods():
        if p.get("desiredStatus") != "TERMINATED":
            log("leftover pod", p["id"])
