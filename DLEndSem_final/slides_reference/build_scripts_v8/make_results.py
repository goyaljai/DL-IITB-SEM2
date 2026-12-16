#!/usr/bin/env python3
"""Turn runs.jsonl (Colab experiment log) into the results tables + charts for the deck.

Usage:  python3 make_results.py [runs.jsonl] [outdir]
Writes: charts/*.png  and  charts/results_data.json (every number the slides quote).
Re-run whenever a fresh runs.jsonl lands; anything not finished is reported as "pending".
Plan/method definitions mirror DLEndSem/4_experiments.ipynb and 2_methods.ipynb (T4 GPU, QLoRA included).
"""
import json, sys, os, datetime as dt
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = sys.argv[1] if len(sys.argv) > 1 else "runs.jsonl"
OUT = sys.argv[2] if len(sys.argv) > 2 else "charts"
os.makedirs(OUT, exist_ok=True)

# ---- definitions from the notebooks -------------------------------------------------
METHODS = {  # key: (label, family, lr_grid)
    "zero_shot": ("Zero-shot", "baseline", []),
    "full_ft": ("Full fine-tuning", "baseline", [5e-5, 1e-4, 3e-4]),
    "lora": ("LoRA", "low-rank", [3e-4, 1e-3, 2e-3]),
    "dora": ("DoRA", "low-rank", [3e-4, 1e-3, 2e-3]),
    "qlora": ("QLoRA", "low-rank", [3e-4, 1e-3, 2e-3]),
    "simplexlora": ("SimplexLoRA", "low-rank", [3e-4, 1e-3, 2e-3]),
    "prefix": ("Prefix-Tuning", "prompt", [1e-3, 3e-3, 1e-2]),
    "prompt": ("Prompt-Tuning", "prompt", [3e-3, 1e-2, 3e-2]),
    "ptuning": ("P-Tuning", "prompt", [3e-3, 1e-2, 3e-2]),
    "adapter": ("Bottleneck adapter", "adapter", [1e-4, 5e-4, 1e-3]),
    "ia3": ("(IA)3", "adapter", [1e-3, 3e-3, 1e-2]),
    "lora_prefix": ("LoRA + Prefix", "combination", [3e-4, 1e-3, 2e-3]),
    "lora_adapter": ("LoRA + Adapter", "combination", [3e-4, 1e-3, 2e-3]),
    "lora_ah": ("LoRA (AdapterHub)", "control", [3e-4, 1e-3, 2e-3]),
    "prefix_ah": ("Prefix (AdapterHub)", "control", [1e-3, 3e-3, 1e-2]),
}
TRAINED = [m for m in METHODS if m != "zero_shot"]
T, C = 14, 9  # trained methods / main methods with QLoRA on a GPU
# planned run order (H9 skipped); counts = EXPECTED_RUNS in 4_experiments.ipynb
PLANS = [
    ("H1", "E1, E7", "Learning-rate sweep: 3 LRs x every method on SEntFiN, plus zero-shot", 1 + 3 * T),
    ("H2", "E1", "ChEBI-20 pilot: zero-shot, full FT and LoRA for 1 epoch (gain-recovered gate)", 3),
    ("H6", "E1", "ChEBI-20 molecule description: 9 main methods + zero-shot", 1 + C),
    ("H5", "E1", "DialogSum summarisation: 9 main methods + zero-shot", 1 + C),
    ("H7", "E3", "Peak GPU memory at batch 8/16/32: full FT, LoRA, QLoRA", 9),
    ("H4", "E1", "Dolly information extraction: every method x 3 seeds", 1 + 3 * T),
    ("H8", "E8", "Inference speed, merged vs unmerged (SEntFiN + DialogSum)", 2 * (1 + T)),
    ("H3", "E1, E7", "Two more seeds (43, 44) of every method on SEntFiN", 2 * T),
]
PAL = dict(navy="#0F1B2D", teal="#0B7F8F", cyan="#22C3D6", slate="#334155", muted="#64748B",
           light="#E2E8F0", grey="#94A3B8", pending="#CBD5E1")
FAMCOL = {"baseline": PAL["navy"], "low-rank": PAL["teal"], "prompt": PAL["grey"], "adapter": PAL["cyan"],
          "combination": PAL["slate"], "control": PAL["muted"]}
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 13,
                     "axes.edgecolor": PAL["grey"], "axes.labelcolor": PAL["slate"], "xtick.color": PAL["slate"],
                     "ytick.color": PAL["slate"], "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.transparent": False})

# ---- load ---------------------------------------------------------------------------
rows = [json.loads(l) for l in open(SRC) if l.strip()]
latest = {}
for r in rows:  # last line per run_id wins
    latest[r["run_id"]] = r
runs = list(latest.values())
# runs whose last line is an exclusion marker (status != ok) after an earlier ok line: shown as excluded, never picked
EXCL = {}
for r in rows:
    if r.get("status") == "ok" and latest[r["run_id"]].get("status") != "ok":
        EXCL[r["run_id"]] = r
ok = [r for r in runs if r.get("status") == "ok"]
not_ok = [r for r in runs if r.get("status") != "ok"]
finished = [r["finished"] for r in runs if r.get("finished") and r.get("plan") != "smoke"]
as_of_utc = max(finished) if finished else None
as_of_ict = None
if as_of_utc:
    t = dt.datetime.strptime(as_of_utc, "%Y-%m-%d %H:%M:%S") + dt.timedelta(hours=7)
    as_of_ict = t.strftime("%Y-%m-%d %H:%M")
stamp = f"Data: {os.path.basename(SRC).replace('runs_current', 'runs_final')}, last run finished {as_of_utc} UTC ({as_of_ict} ICT)" if as_of_utc else "Data: runs_final.jsonl"

def f1(r): return (r.get("test") or {}).get("macro_f1")
def lrs(x): return f"{x:g}"

# ---- status per plan ------------------------------------------------------------------
done = Counter(r["plan"] for r in ok)
failed = Counter(r["plan"] for r in not_ok)
status = []
for p, exp, what, n in PLANS:
    d = done.get(p, 0)
    st = "done" if d >= n else ("running" if d > 0 else "pending")
    status.append(dict(plan=p, experiment=exp, what=what, planned=n, done=d, failed=failed.get(p, 0), status=st))

# ---- H1 sweep -------------------------------------------------------------------------
h1 = [r for r in ok if r.get("experiment") == "E1" and not r.get("overrides") and r.get("dataset") == "sentfin" and r.get("seed") == 42]
def h1run(m, lr):
    for r in h1:
        if r["method"] == m and (lr is None or (r.get("lr") is not None and abs(r["lr"] - lr) < 1e-12)):
            return r
zs = h1run("zero_shot", None)
sweep, best = [], {}
for m in TRAINED:
    label, fam, grid = METHODS[m]
    cells = []
    for lr in grid:
        r = h1run(m, lr)
        x = None if r else next((e for e in EXCL.values() if e.get("plan") == "H1" and e["method"] == m and abs((e.get("lr") or 0) - lr) < 1e-12), None)
        if x:
            cells.append(dict(lr=lr, test_f1=f1(x), val_f1=x.get("best_val"), excluded=True))
        else:
            cells.append(dict(lr=lr, test_f1=f1(r) if r else None, val_f1=r.get("best_val") if r else None))
    complete = all(c["test_f1"] is not None for c in cells)
    elig = [i for i in range(3) if not cells[i].get("excluded")]
    pick = max(elig, key=lambda i: cells[i]["val_f1"]) if complete else None  # protocol: best VALIDATION (excluded runs never picked)
    if complete:
        r = h1run(m, grid[pick])
        best[m] = dict(method=m, label=label, family=fam, lr=grid[pick], test_f1=f1(r), val_f1=r["best_val"],
                       test_acc=r["test"]["accuracy"], ood_f1=(r.get("ood") or {}).get("macro_f1"),
                       trainable=r.get("trainable_params"), pct_trainable=r.get("pct_trainable"),
                       train_s=r.get("train_seconds"), peak_mb=r.get("peak_mem_allocated_mb"),
                       best_test_any_lr=max(c["test_f1"] for c in cells if not c.get("excluded")))
    sweep.append(dict(method=m, label=label, family=fam, cells=cells, picked_index=pick,
                      status="done" if complete else ("running" if any(c["test_f1"] is not None for c in cells) else "pending")))
ft = best.get("full_ft")
for b in best.values():
    if zs and ft and ft["test_f1"] != f1(zs):
        b["gain_recovered_pct"] = 100 * (b["test_f1"] - f1(zs)) / (ft["test_f1"] - f1(zs))

data = dict(as_of_utc=as_of_utc, as_of_ict=as_of_ict, stamp=stamp,
            total_done=sum(s["done"] for s in status), total_planned=sum(s["planned"] for s in status),
            failed_runs=[r["run_id"] for r in not_ok], status=status,
            zero_shot=dict(test_f1=f1(zs), val_f1=zs.get("best_val"), ood_f1=(zs.get("ood") or {}).get("macro_f1")) if zs else None,
            h1_sweep=sweep, best=sorted(best.values(), key=lambda b: -b["test_f1"]),
            pending_methods=[METHODS[m][0] for m in TRAINED if m not in best])
# ---- per-plan run blocks for later plans (filled as runs land; never extrapolated) ------
GEN_METRIC = {"chebi": "rougeL", "dialogsum": "rougeL", "dolly": "token_f1", "sentfin": "macro_f1"}
plans = {}
for p, exp, what, n in PLANS:
    if p == "H1":
        continue
    pr = [r for r in ok if r.get("plan") == p]
    if not pr:
        continue
    items = []
    for r in sorted(pr, key=lambda r: r.get("finished") or ""):
        key = GEN_METRIC.get(r.get("dataset"), "macro_f1")
        items.append(dict(run_id=r["run_id"], method=r["method"], label=METHODS.get(r["method"], (r["method"],))[0],
                          dataset=r.get("dataset"), experiment=r.get("experiment"), lr=r.get("lr"), seed=r.get("seed"),
                          epochs=(r.get("hp") or {}).get("epochs") or r.get("epochs"), metric=key,
                          val=(r.get("val") or {}).get(key), test=(r.get("test") or {}).get(key),
                          finished=r.get("finished"), host=r.get("host")))
    blk = dict(plan=p, done=len(pr), planned=n, runs=items)
    if p == "H2":
        byv = {i["method"]: i for i in items}
        z, f, l = byv.get("zero_shot"), byv.get("full_ft"), byv.get("lora")
        blk["gain_recovered_val_pct"] = (100 * (l["val"] - z["val"]) / (f["val"] - z["val"])
                                         if z and f and l and f["val"] != z["val"] else None)
    plans[p] = blk
data["plans"] = plans
json.dump(data, open(f"{OUT}/results_data.json", "w"), indent=1)

# ---- charts ---------------------------------------------------------------------------
def foot(fig, extra=""):
    fig.text(0.01, 0.01, stamp + (" · " + extra if extra else ""), fontsize=9, color=PAL["muted"], ha="left")

# 1 status
fig, ax = plt.subplots(figsize=(11, 4.6))
ys = list(range(len(status)))[::-1]
for y, s in zip(ys, status):
    ax.barh(y, s["planned"], color=PAL["light"], height=0.6)
    ax.barh(y, s["done"], color=PAL["teal"] if s["status"] != "pending" else PAL["pending"], height=0.6)
    ax.text(s["planned"] + 0.8, y, f'{s["done"]}/{s["planned"]}  {s["status"]}', va="center", fontsize=12,
            color=PAL["navy"] if s["status"] != "pending" else PAL["muted"])
ax.set_yticks(ys, [s["plan"] for s in status]); ax.set_xlabel("runs (finished / planned)")
ax.set_xlim(0, max(s["planned"] for s in status) * 1.3)
fig.tight_layout(rect=(0, 0.04, 1, 1)); foot(fig); fig.savefig(f"{OUT}/status.png"); plt.close(fig)

# 2 H1 sweep table as image (fallback; deck uses a native table filled from results_data.json)
fig, ax = plt.subplots(figsize=(11, 5.6)); ax.axis("off")
hdr = ["Method", "LR grid", "LR 1", "LR 2", "LR 3", "Picked (val)"]
cell, colors = [], []
for s in sweep:
    row = [s["label"], " / ".join(lrs(c["lr"]) for c in s["cells"])]
    cc = ["white", "white"]
    for i, c in enumerate(s["cells"]):
        row.append(f'{c["test_f1"]:.1f}' if c["test_f1"] is not None else "pending")
        cc.append("#CFF3F7" if s["picked_index"] == i else "white")
    row.append(lrs(s["cells"][s["picked_index"]]["lr"]) if s["picked_index"] is not None else "pending")
    cc.append("white"); cell.append(row); colors.append(cc)
tb = ax.table(cellText=cell, colLabels=hdr, cellColours=colors, loc="center", cellLoc="center")
tb.auto_set_font_size(False); tb.set_fontsize(11); tb.scale(1, 1.35)
for (r_, c_), k in tb.get_celld().items():
    k.set_edgecolor(PAL["light"])
    if r_ == 0: k.set_facecolor(PAL["navy"]); k.get_text().set_color("white"); k.get_text().set_weight("bold")
    elif k.get_text().get_text() == "pending": k.get_text().set_color(PAL["grey"])
foot(fig, "test macro-F1; highlighted = LR picked by validation macro-F1")
fig.savefig(f"{OUT}/h1_sweep_table.png", bbox_inches="tight"); plt.close(fig)

# 3 best per method bars
bs = [b for b in data["best"] if b["method"] != "full_ft"]
fig, ax = plt.subplots(figsize=(9.5, 5.0))  # 6.9 in on the slide; smaller canvas = larger printed fonts
x = range(len(bs))
ax.bar(x, [b["test_f1"] for b in bs], color=[FAMCOL[b["family"]] for b in bs], width=0.65)
for i, b in enumerate(bs):
    ax.text(i, b["test_f1"] - 2.5, f'{b["test_f1"]:.1f}', ha="center", va="top", fontsize=13, color="white", weight="bold")
if ft:
    ax.axhline(ft["test_f1"], color=PAL["navy"], ls="--", lw=1.5)
    ax.text(len(bs) - 0.5, ft["test_f1"] + 0.8, f'Full fine-tuning {ft["test_f1"]:.1f}', ha="right", fontsize=11, color=PAL["navy"])
if zs:
    ax.axhline(f1(zs), color="#B91C1C", ls=":", lw=1.5)
    ax.text(-0.4, f1(zs) + 0.8, f"Zero-shot {f1(zs):.1f}", ha="left", fontsize=11, color="#B91C1C",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=4)
pend = data["pending_methods"]
SHORTB = {"Bottleneck adapter": "Adapter", "SimplexLoRA": "Simplex-\nLoRA", "LoRA (AdapterHub)": "LoRA\n(AH)",
          "LoRA + Adapter": "LoRA +\nAdapter", "LoRA + Prefix": "LoRA +\nPrefix", "Prefix (AdapterHub)": "Prefix\n(AH)",
          "P-Tuning": "P-\nTuning", "Prefix-Tuning": "Prefix", "Prompt-Tuning": "Prompt"}
ax.set_xticks(list(x), [SHORTB.get(b["label"], b["label"]) for b in bs], fontsize=11)
ax.set_ylabel("test macro-F1 (SEntFiN)"); ax.set_ylim(0, 100)
fig.tight_layout(rect=(0, 0.05, 1, 1))
foot(fig, "best LR per method chosen on validation, seed 42 · AH = AdapterHub" + (f" · {len(pend)} methods pending" if pend else ""))
fig.savefig(f"{OUT}/best_per_method.png"); plt.close(fig)

# 4 efficiency: params vs F1, memory vs F1
eff = [b for b in data["best"] if b["trainable"]]
# hand-tuned label offsets (points) for the low-rank cluster; unknown methods default to the right
OFFS = {("trainable", "adapter"): (22, 14), ("trainable", "simplexlora"): (-100, 18), ("trainable", "dora"): (30, -2),
        ("trainable", "lora_ah"): (-20, 34), ("trainable", "lora"): (-62, -6), ("trainable", "qlora"): (-30, -30),
        ("trainable", "ptuning"): (8, -4), ("trainable", "lora_adapter"): (10, -16), ("trainable", "full_ft"): (-70, -22),
        ("trainable", "ia3"): (-20, 14),
        ("peak_mb", "adapter"): (-70, 16), ("peak_mb", "simplexlora"): (20, 30), ("peak_mb", "dora"): (24, 4),
        ("peak_mb", "lora_ah"): (-70, 34), ("peak_mb", "lora"): (-30, -34), ("peak_mb", "qlora"): (-75, -12),
        ("peak_mb", "ia3"): (60, -6), ("peak_mb", "lora_adapter"): (30, -22), ("peak_mb", "full_ft"): (-60, -20)}
fig, axs = plt.subplots(1, 2, figsize=(12, 5))
for ax, key, xl, logx in [(axs[0], "trainable", "trainable parameters (log scale)", True),
                          (axs[1], "peak_mb", "peak GPU memory in training (MB)", False)]:
    for b in eff:
        if b.get(key) is None: continue
        ax.scatter(b[key], b["test_f1"], s=90, color=FAMCOL[b["family"]], zorder=3)
        off = OFFS.get((key, b["method"]), (7, -4))
        ax.annotate(b["label"].replace("Bottleneck adapter", "Adapter"), (b[key], b["test_f1"]),
                    textcoords="offset points", xytext=off, fontsize=10, color=PAL["slate"],
                    arrowprops=dict(arrowstyle="-", color=PAL["grey"], lw=0.6) if abs(off[0]) + abs(off[1]) > 20 else None)
    if logx: ax.set_xscale("log")
    ax.set_xlabel(xl); ax.set_ylabel("test macro-F1"); ax.set_ylim(55, 90); ax.grid(alpha=0.25)
fig.tight_layout(rect=(0, 0.05, 1, 1)); foot(fig, "best-LR model per method, seed 42" + (f" · zero-shot (0 trained params) = {f1(zs):.1f}" if zs else ""))
fig.savefig(f"{OUT}/efficiency.png"); plt.close(fig)

# 5 out-of-domain tweets vs in-domain
od = [b for b in data["best"] if b.get("ood_f1") is not None]
if zs and (zs.get("ood") or {}).get("macro_f1") is not None:
    od = od + [dict(label="Zero-shot", test_f1=f1(zs), ood_f1=zs["ood"]["macro_f1"])]
fig, ax = plt.subplots(figsize=(6.4, 4.3))  # drawn at slide size (6.4 in wide) so fonts print at true pt
import numpy as np
SHORT = {"Full fine-tuning": "Full FT", "Bottleneck adapter": "Adapter", "LoRA (AdapterHub)": "LoRA (AH)",
         "Prefix (AdapterHub)": "Prefix (AH)", "Prefix-Tuning": "Prefix", "Prompt-Tuning": "Prompt"}
y = np.arange(len(od))[::-1]
ax.barh(y + 0.2, [b["test_f1"] for b in od], 0.4, color=PAL["teal"], label="SEntFiN test (in-domain)")
ax.barh(y - 0.2, [b["ood_f1"] for b in od], 0.4, color=PAL["cyan"], label="Financial tweets (out-of-domain)")
for yy, b in zip(y, od):
    ax.text(b["ood_f1"] + 0.8, yy - 0.2, f'{b["ood_f1"]:.1f}', va="center", fontsize=9, color=PAL["navy"], weight="bold")
ax.set_yticks(y, [SHORT.get(b["label"], b["label"]) for b in od], fontsize=10)
ax.tick_params(axis="x", labelsize=10)
ax.set_xlabel("macro-F1", fontsize=11); ax.set_xlim(0, 100); ax.set_ylim(-0.7, len(od) - 0.3)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, fontsize=10, handlelength=1.2, columnspacing=1.0)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.text(0.01, 0.01, "best-LR model per method, seed 42 · AH = AdapterHub · " + stamp.replace("Data: ", "").split(" (")[0], fontsize=8.5, color=PAL["muted"], ha="left")
fig.savefig(f"{OUT}/ood_tweets.png"); plt.close(fig)

print(f"{len(runs)} runs ({len(ok)} ok, {len(not_ok)} not ok); {data['total_done']}/{data['total_planned']} planned runs done; {stamp}")
for s in status: print(f'  {s["plan"]}: {s["done"]}/{s["planned"]} {s["status"]}')
for b in data["best"]:
    print(f'  {b["label"]:20s} lr={lrs(b["lr"])} test={b["test_f1"]:.2f} val={b["val_f1"]:.2f} ood={b["ood_f1"]:.1f} gain={b.get("gain_recovered_pct",0):.1f}% params={b["trainable"]} mem={b["peak_mb"]:.0f} t={b["train_s"]:.0f}s best_any={b["best_test_any_lr"]:.2f}')
print("  pending methods:", data["pending_methods"])
