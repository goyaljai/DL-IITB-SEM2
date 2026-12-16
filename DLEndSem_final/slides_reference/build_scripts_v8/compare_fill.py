# Comparison section + clean final-study wording (v6+). Executed inside final_fill.text_pass() (shares its helpers).
# Every number comes from charts/comparison.json (built by make_comparison.py from the notebook-5 tables) or the CSVs.
CJ = json.load(open(C / "comparison.json")); CM = {m["key"]: m for m in CJ["methods"]}
FAMILY = {"full_ft": "Full fine-tuning", "zero_shot": "Zero-shot", "lora": "LoRA family", "dora": "LoRA family", "qlora": "LoRA family",
          "simplexlora": "LoRA family", "lora_ah": "LoRA family", "adapter": "Adapters", "ia3": "Adapters", "lora_adapter": "Adapters",
          "prefix": "Prompt / prefix", "prompt": "Prompt / prefix", "ptuning": "Prompt / prefix", "lora_prefix": "Prompt / prefix", "prefix_ah": "Prompt / prefix"}
NM = {"adapter": "Bottleneck adapter", "lora_ah": "LoRA (AdapterHub)", "prefix_ah": "Prefix (AdapterHub)"}
def nm(k): return NM.get(k, CM[k]["method"])
DSI = {"sentfin": ("Sentiment", "SEntFiN", "Macro-F1: how well it labels the sentiment toward a named company or market in a financial news headline, 0–100, higher is better."),
       "dolly": ("Fact extraction", "Dolly", "Token F1: word overlap between the extracted answer and the correct one, 0–100, higher is better."),
       "dialogsum": ("Dialogue summaries", "DialogSum", "ROUGE-L: how closely the summary's wording matches a human-written one, 0–100, higher is better."),
       "chebi": ("Molecule descriptions", "ChEBI-20", "ROUGE-L: how closely the generated description matches the reference text, 0–100, higher is better.")}
DSK = list(DSI)
LBL = CJ.get("labels") or {d: dict(task=DSI[d][0], dataset=DSI[d][1], full=f"{DSI[d][0]} ({DSI[d][1]})") for d in DSK}
def TL(d): return LBL[d]["full"]                                   # "Sentiment (SEntFiN)"
def TL2(d): return f"{LBL[d]['task']}\n({LBL[d]['dataset']})"     # two-line table header
def KL(d): return f"{LBL[d]['dataset']} · {LBL[d]['task']}".upper()   # kicker "SENTFIN · SENTIMENT"
PEFT = [m for m in CJ["methods"] if m["key"] not in ("full_ft", "zero_shot")]
LA = {"lora", "dora", "qlora", "simplexlora", "lora_ah", "adapter", "ia3", "lora_adapter"}; PF = set(CJ["prefixlike"])
def pct(x): return "100%" if x >= 99.95 else f"{x:.1f}%" if x >= 10 else f"{x:.2f}%" if x >= 0.1 else f"{x:.3f}%"
def sc(k, d): return CM[k]["scores"][d]["score"]
def gn(k, d): return CM[k]["gains"].get(d)
FOUR = [m for m in PEFT if m["n_ds"] == 4]
ALLR = max(FOUR, key=lambda m: m["avg_gain"])["key"]                                  # best all-rounder
CHEAP = max([m for m in FOUR if m["avg_gain"] >= 80], key=lambda m: m["avg_gain"] / m["pct"])["key"]
ftpk = CM["full_ft"]["peak_mb"]
MEMK = min([m for m in FOUR if m["avg_gain"] >= 80 and m["peak_mb"]], key=lambda m: m["peak_mb"])["key"]
merged = [m for m in PEFT if m["speed_pb"] and m["speed_pb"]["merged"]]
FASTK = min(merged, key=lambda m: m["speed_pb"]["x"])["key"]
GPU = sorted({(r.get("env") or {}).get("gpu", "") for r in latest.values() if r.get("plan") in ("H4", "H7", "H8") and r.get("status") == "ok"})
GPU = ", ".join(g.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "") for g in GPU if g)
SEEDS = {d: sorted({m["scores"][d]["seeds"] for m in PEFT if d in m["scores"]}) for d in DSK}
three = [DSI[d][1] for d in DSK if SEEDS[d] == [3]]; one = [DSI[d][1] for d in DSK if SEEDS[d] == [1]]
one = [LBL[d]["full"] for d in DSK if SEEDS[d] == [1]] if CJ.get("labels") else one
def andlist(xs): return "" if not xs else xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]
mixed = [d for d in DSK if len(SEEDS[d]) > 1]
seed_line = (f"3 seeds (42, 43, 44) on {andlist(three)}, reported as the mean" if three else "") + \
            (f"; 1 seed (42) on {andlist(one)}" if one else "") + \
            "".join(f"; {LBL[d]['dataset']}: 3 seeds for {sum(1 for m in PEFT if d in m['scores'] and m['scores'][d]['seeds'] == 3)} techniques, 1 seed for "
                    f"{sum(1 for m in PEFT if d in m['scores'] and m['scores'][d]['seeds'] == 1)}" for d in mixed) + (" (± std in the appendix)." if three else ".")
IMP = "% of full fine-tuning's improvement over zero-shot"
# proof + reproducibility facts from PROOF.md (if present)
import re as _re
_pf = (C / "proof.md").read_text() if (C / "proof.md").exists() else ""
_m = _re.search(r"(\d+) runs; MATCH: (\d+)", _pf)
PROOF_N = int(_m.group(1)) if _m and _m.group(1) == _m.group(2) else None
REPRO = None
if "## 3. Reproducibility" in _pf:
    _sec = _pf.split("## 3. Reproducibility")[1].split("\n## ")[0]; cross, same = [], []
    for ln in _sec.splitlines():
        c_ = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c_) == 7 and _re.match(r"^[+-]?\d+\.\d+$", c_[6]):
            (same if c_[2] == c_[4] else cross).append(float(c_[6]))
    REPRO = dict(cross=cross, same=same) if cross else None
import csv as _csv
def _rows(n):
    f_ = C / f"{n}.csv"
    return list(_csv.DictReader(open(f_))) if f_.exists() else []
def _f(x): return float(x) if x not in ("", None) else None
# extra studies (LoRA rank, virtual tokens, little data, forgetting)
RANK = {}
for r_ in _rows("lora_rank"):
    if r_["targets"].replace(" ", "") == "q,v": RANK.setdefault(r_["dataset"], {})[int(float(r_["rank"]))] = _f(r_["score"])
RANK_ALL = {int(float(r_["rank"])): _f(r_["score"]) for r_ in _rows("lora_rank") if r_["targets"] == "all" and r_["dataset"] == "chebi"}
VT = {}
for r_ in _rows("virtual_tokens"):
    for k_, v_ in r_.items():
        if k_ != "virtual tokens" and v_: VT.setdefault(k_, {})[int(float(r_["virtual tokens"]))] = _f(v_)
LOWD = {}
for r_ in _rows("low_data"): LOWD.setdefault(int(float(r_["n"])), {})[r_["method"]] = _f(r_["mean"])
FORG = json.load(open(C / "forgetting_summary.json"))["mean_forgetting"] if (C / "forgetting_summary.json").exists() else {}
FROWS = _rows("forgetting")
def lead(n): return max(LOWD[n], key=LOWD[n].get)
NL = {"Bottleneck adapter": "bottleneck adapter"}
STANDIN = sorted({nm(r_["method"]) for r_ in latest.values() if r_.get("v3_marker") == "speed_standin_untrained_weights" and r_.get("method") in CM})

def add_text(t, src, name, x, y, w, hh, paras, size, color, bold=False):
    try:
        sp = h.shape(t, name)
    except KeyError:
        sp = copy.deepcopy(h.shape(t, src)); sp.find(".//p:cNvPr", ns).set("name", name)
        ids = [int(c.get("id")) for c in t.iter("{%s}cNvPr" % h.P)]; sp.find(".//p:cNvPr", ns).set("id", str(max(ids) + 1))
        h.shape(t, src).addprevious(sp)
    h.place(t, name, x=x, y=y, w=w, h=hh)
    bp = sp.find("p:txBody/a:bodyPr", ns)
    for c in list(bp): bp.remove(c)
    set_text1(sp.find("p:txBody", ns), paras, size=size, color=color, bold=bold)
    for p_ in sp.findall("p:txBody/a:p", ns):
        ppr = p_.find("a:pPr", ns)
        if ppr is not None: ppr.set("algn", "l")
def kicker(t, src, text): add_text(t, src, "Kicker", 0.85, 0.42, 11.0, 0.3, [text], 12, TEAL, True)

# ---------- 2 agenda ----------
p, t = h.load("slide2.xml")
h.sp_text(t, "Flow", [[("The flow: ", {"bold": True, "color": "22C3D6"}),
    (f"learn how each technique adapts a frozen model, set up one fair test on four tasks, compare all {len(PEFT) + 1} techniques side by side (slides 22–28), then look at stability, cost and conclusions.", {"bold": False, "color": "FFFFFF"})]])
for k_, tt_, dd_, ss_ in (("Techniques", "Techniques", "Prefix-Tuning · LoRA · SimplexLoRA · QLoRA", "Slides 3–13"),
                          ("Datasets", "Tasks", "SEntFiN · Dolly · DialogSum · ChEBI-20", "Slides 14–15"),
                          ("Comparison", "Setup", f"One model, {len(PEFT) + 1} techniques, same rules", "Slides 16–19"),
                          ("Architecture", "Results", "Scorecard, per-task charts, conclusions", "Slides 21–43")):
    h.sp_text(t, f"{k_} title", [tt_]); h.sp_text(t, f"{k_} detail", [dd_]); h.sp_text(t, f"{k_} slides", [ss_])
h.save(p, t)

# ---------- 18 setup (slide20.xml) ----------
p, t = h.load("slide20.xml")
kicker(t, "Slide title", "SETUP")
h.sp_text(t, "Slide title", ["How the study was run"])
h.sp_text(t, "Slide subtitle", ["One model, four tasks and the same rules for every technique."])
SET = [("Model", "FLAN-T5-small (77M parameters). The base weights stay frozen for every technique except full fine-tuning."),
       ("Tasks", ", ".join(TL(d) for d in DSK) + "."),
       ("Scores", f"Macro-F1 for {TL('sentfin')}, token F1 for {TL('dolly')}, ROUGE-L for {TL('dialogsum')} and {TL('chebi')}. All 0–100, higher is better, on held-out test data."),
       ("Techniques", f"{len(PEFT) + 1}: full fine-tuning plus {len(PEFT)} parameter-efficient techniques (next slide), compared with zero-shot (no training)."),
       ("Seeds", seed_line[0].upper() + seed_line[1:]),
       ("Learning rate", "Fixed per technique: the best of 3 candidate values on validation data in the initial sweep, then reused unchanged on all four tasks and seeds (Prefix-Tuning: 3e-3, best average validation over the 4 tasks)."),
       ("Cost", f"Peak training memory (on {TL('dolly')}) and time per answer (batch size 1), measured on one GPU type.")]
spec = [("head", [dict(text=x, fill="35CFDF", color="1F1F1F", bold=True, size=13) for x in ("What", "Details")])]
for i, (a, b) in enumerate(SET):
    fill = "FFFFFF" if i % 2 == 0 else "F4F7F9"
    spec.append(("body", [dict(text=a, fill=fill, color="101C2C", bold=True, size=13), dict(text=b, fill=fill, color="404040", bold=False, size=13)]))
rebuild_table(t, "Table 1", [2.3, 9.5], spec, {"head": 0.4, "body": 0.56}, y=1.75)
h.sp_text(t, "Common evaluation rule", ["Improvement = how much of full fine-tuning's gain over zero-shot a technique achieves: 100% = as good as full fine-tuning, 0% = no better than no training."], size=12)
h.save(p, t)
notes("slide20.xml", ["Setup facts from 4_experiments.ipynb and the results tables (main_*.csv seeds column).", f"Seeds per dataset: {SEEDS}.", f"GPU for memory/speed runs: {GPU}."])

# ---------- 19 techniques in one line (slide43.xml) ----------
p, t = h.load("slide43.xml")
kicker(t, "Slide title", "SETUP · TECHNIQUES")
h.sp_text(t, "Slide title", ["The techniques in one line each"])
h.sp_text(t, "Slide subtitle", ["Grouped by family; the colours match the charts that follow."])
TQ = [("Baselines", "zero_shot", "Zero-shot", "Use the model as it is, with no training."),
      ("", "full_ft", "Full fine-tuning", "Update all 77M weights for each task."),
      ("LoRA family", "lora", "LoRA", "Learn a small low-rank update next to the attention weights."),
      ("", "dora", "DoRA", "LoRA that also learns the size (magnitude) of each weight column."),
      ("", "qlora", "QLoRA", "LoRA on a base model stored in 4 bits to save memory."),
      ("", "simplexlora", "SimplexLoRA", "LoRA that decides how much rank each layer gets, within the same budget."),
      ("", "lora_ah", "LoRA (AdapterHub)", "The same LoRA built with the AdapterHub library, as a cross-check."),
      ("Adapters", "adapter", "Bottleneck adapter", "Insert small extra layers (squeeze, then expand) inside each block."),
      ("", "ia3", "(IA)3", "Learn one scaling number per channel in the attention and feed-forward layers."),
      ("", "lora_adapter", "LoRA + Adapter", "A LoRA update and bottleneck adapters together."),
      ("Prompt / prefix", "prompt", "Prompt-Tuning", "Learn a few 'soft prompt' vectors placed before the input."),
      ("", "ptuning", "P-Tuning", "Soft prompts produced by a small helper network."),
      ("", "prefix", "Prefix-Tuning", "Learn extra key/value vectors fed into every attention layer."),
      ("", "prefix_ah", "Prefix (AdapterHub)", "The same prefix method from AdapterHub, as a cross-check."),
      ("", "lora_prefix", "LoRA + Prefix", "A LoRA update and a learned prefix together.")]
FC = {"Baselines": "0F1B2D", "LoRA family": "0A6C79", "Adapters": "0A6C79", "Prompt / prefix": "475569"}
spec = [("head", [dict(text=x, fill="35CFDF", color="1F1F1F", bold=True, size=12) for x in ("Family", "Technique", "In one line", "Weights trained")])]
fam = None
for i, (f, k, n, d) in enumerate(TQ):
    fam = f or fam
    fill = "FFFFFF" if i % 2 == 0 else "F4F7F9"
    spec.append(("body", [dict(text=f or " ", fill=fill, color=FC[fam], bold=True, size=10.5), dict(text=n, fill=fill, color="101C2C", bold=True, size=10.5),
                          dict(text=d, fill=fill, color="404040", bold=False, size=10.5),
                          dict(text="0%" if k == "zero_shot" else pct(CM[k]["pct"]), fill=fill, color="404040", bold=False, size=10.5)]))
rebuild_table(t, "Table 1", [1.8, 2.3, 6.1, 1.6], spec, {"head": 0.32, "body": 0.255}, y=1.55)
h.sp_text(t, "Common evaluation rule", ["Weights trained = share of the model's 77M weights that each technique updates (counted from each trained model)."], size=11)
h.save(p, t)
notes("slide43.xml", ["Trainable share from main_sentfin.csv (pct_trainable): " + "; ".join(f"{nm(k)} {CM[k]['pct']:.3f}%" for _, k, *_ in TQ) + "."])

# ---------- 21 bridge ----------
p, t = h.load("slide21.xml")
h.sp_text(t, "Text 5", ["From methods to", "results"])
h.sp_text(t, "Text 9", ["Prefix-Tuning steers attention.", "LoRA updates weights in low rank.", "SimplexLoRA decides where rank goes.",
                        f"Next: how {len(PEFT) + 1} techniques compare on 4 tasks."])
h.sp_text(t, "Text 4", ["What we compared on FLAN-T5-small", "SEntFiN, Dolly, DialogSum, ChEBI-20", "1  Quality on four tasks",
                        "2  Weights, memory and speed", "3  Stability across seeds", f"4  {len(PEFT) + 1} techniques + zero-shot"])
h.save(p, t)

# ---------- 22 divider ----------
p, t = h.load("slide22.xml")
h.sp_text(t, "Slide title", ["Results", "How the techniques compare"])
lo3 = min(gn(k, d) for k in LA for d in DSK[:3] if gn(k, d) is not None); hi3 = max(gn(k, d) for k in LA for d in DSK[:3] if gn(k, d) is not None)
chl = [gn(k, "chebi") for k in LA if gn(k, "chebi") is not None]
h.sp_text(t, "Fine-tuning problem", ["One model (FLAN-T5-small), four tasks, every score on held-out test data."])
h.sp_text(t, "LoRA approach", [f"LoRA-family and adapter techniques reach {lo3:.0f}–{hi3:.0f}% of full fine-tuning's improvement on {LBL['sentfin']['dataset']}, {LBL['dolly']['dataset']} and {LBL['dialogsum']['dataset']}, but only {min(chl):.0f}–{max(chl):.0f}% on {LBL['chebi']['dataset']}."])
h.sp_text(t, "Reported GPU memory", [str(len(PEFT) + 1)])
h.sp_text(t, "Memory metric description", ["techniques compared, plus a zero-shot baseline"])
h.sp_text(t, "Source citation", [f"All {PROOF_N} test scores recomputed from saved predictions: exact match." if PROOF_N else "Scores: test-set results from notebook 5 (final results tables)."])
h.save(p, t)
notes("slide22.xml", ["Results section. Sources: notebook 5 tables main_*.csv and gain_recovered.csv."])

# ---------- 23 scorecard (slide39.xml) ----------
def light(v, g=90, a=60, rev=False):
    if v is None: return "F1F5F9", "94A3B8"
    good = v <= g if rev else v >= g; ok = v <= a if rev else v >= a
    return ("D1FAE5", "065F46") if good else ("FEF3C7", "92400E") if ok else ("FEE2E2", "991B1B")
def miss(m): return [LBL[d]["dataset"] for d in DSK if d not in m["scores"]]
def two_ds(m): return "no " + " or ".join(miss(m))
MAXDS = max(m["n_ds"] for m in PEFT)
PART = [m for m in PEFT if m["n_ds"] < MAXDS]
MISSING = sorted({x for m in PART for x in miss(m)}) or ["–"]
def verdict(m):
    k = m["key"]; gs = [v for v in m["gains"].values() if v is not None]
    if k == ALLR: return "Best all-rounder"
    if k == CHEAP: return "Cheapest strong option"
    if min(gs) < 0: return "Avoid for generation"
    if k == FASTK: return "Fastest once merged"
    if m["n_ds"] < MAXDS and min(gs) >= 95: return f"Strong ({two_ds(m)})"
    if m["n_ds"] == MAXDS and min(gn(k, d) for d in DSK[:3]) >= 85 and gn(k, "chebi") < 75: return f"Good; weaker on {LBL['chebi']['dataset']}"
    if m["avg_gain"] >= 85: return "Good" + (f" ({two_ds(m)})" if m["n_ds"] < MAXDS else "")
    if m["avg_gain"] >= 60: return "Middle of the pack"
    return "Weak overall"
p, t = h.load("slide39.xml")
h.sp_text(t, "Text 5", ["Comparison · scorecard"])
gen_red = all(min(gn(k, d) for d in ("dolly", "dialogsum", "chebi") if gn(k, d) is not None) < 60 for k in ("prefix", "prompt"))
h.sp_text(t, "Text 6", [f"All 4 datasets: the {nm(ALLR).lower() if ALLR == 'adapter' else nm(ALLR)} is the best all-rounder"], size=28)
head = [dict(text=x, fill="35CFDF", color="1F1F1F", bold=True, size=10.5) for x in
        ["Technique"] + [TL2(d) for d in DSK] + ["Weights\ntrained", "Memory\nsaved", "Speed", "Verdict"]]
spec = [("head", head)]
for i, m in enumerate([m for m in CJ["methods"] if m["key"] != "zero_shot"]):
    k = m["key"]; base = "FFFFFF" if i % 2 == 0 else "F4F7F9"; ref = k == "full_ft"
    row = [dict(text=("★ " if k == ALLR else "") + nm(k), fill=TEAL if k == ALLR else "E6F4F7" if ref else base, color=WHITE if k == ALLR else "101C2C", bold=True, size=10.5)]
    for d in DSK:
        v = gn(k, d)
        f_, c_ = ("E2E8F0", "334155") if ref else light(v)
        row.append(dict(text="–" if v is None else f"{v:.0f}%", fill=f_, color=c_, bold=False, size=10))
    f_, c_ = ("E2E8F0", "334155") if ref else light(m["pct"], 1, 10, rev=True)
    row.append(dict(text=pct(m["pct"]), fill=f_, color=c_, bold=False, size=10))
    save = None if (ref or not m["peak_mb"]) else 100 * (1 - m["peak_mb"] / ftpk)
    f_, c_ = ("E2E8F0", "334155") if ref else light(save, 20, 5)
    row.append(dict(text="ref." if ref else "–" if save is None else f"{save:.0f}%", fill=f_, color=c_, bold=False, size=10))
    sp_ = m["speed_pb"]["x"] if m["speed_pb"] else None
    f_, c_ = ("E2E8F0", "334155") if ref else light(sp_, 1.1, 1.5, rev=True)
    row.append(dict(text="–" if sp_ is None else f"{sp_:.2f}×", fill=f_, color=c_, bold=False, size=10))
    row.append(dict(text="Reference: trains everything" if ref else verdict(m), fill="E6F4F7" if ref else base, color="0B7F8F", bold=True, size=10))
    spec.append(("body", row))
rebuild_table(t, "Comparison Table", [2.05, 1.12, 1.0, 1.15, 1.12, 0.95, 0.9, 0.75, 2.56], spec, {"head": 0.5, "body": 0.262}, y=1.42)
h.shape(t, "Comparison Table").find("p:xfrm/a:off", ns).set("x", str(int(0.85 * EMU)))
fn = h.shape(t, "H1 footnote")
x = fn.find("p:spPr/a:xfrm", ns); x.find("a:off", ns).set("y", str(int(5.72 * EMU))); x.find("a:off", ns).set("x", str(int(0.85 * EMU)))
x.find("a:ext", ns).set("cx", str(int(11.6 * EMU))); x.find("a:ext", ns).set("cy", str(int(0.9 * EMU)))
set_text1(fn.find("p:txBody", ns), [
    [("How to read: ", {"bold": True}), (f"dataset columns show {IMP} (100% = as good as full fine-tuning, 0% = no better than no training). Green = 90% or more, amber = 60–90%, red = below 60%" + ("; – = not tested on that task." if MISSING != ["–"] else "."), {})],
    [("Cost columns: ", {"bold": True}), (f"weights trained (green ≤ 1%, amber ≤ 10%); training memory saved vs full fine-tuning on {TL('dolly')} (green ≥ 20%, amber ≥ 5%); "
      f"time per answer vs the untrained model on {TL('sentfin')}, merged where possible (green ≤ 1.10×, amber ≤ 1.50×). Merged = the small trained weights are folded into the model after training. ★ = best all-rounder.", {})]], size=10.5, color="475569")
h.sp_text(t, "Text 17", ["22"])
h.save(p, t)
notes("slide39.xml", ["Scorecard. Task cells: gain_recovered.csv (= (method − zero-shot) / (full FT − zero-shot)); weights: pct_trainable; memory: main_dolly.csv peak_mb vs full FT "
                      f"{ftpk:,.0f} MB; speed: speed_sentfin.csv forward_vs_base (merged version where it exists).",
                      "Verdict rules: best average over 4 tasks = best all-rounder; highest average per % of weights (average ≥ 80%) = cheapest strong option; "
                      "any task below zero-shot = avoid for generation; fastest merged = fastest once merged."])

# ---------- 24–27 per-dataset slides ----------
def task_line(t, d):
    add_text(t, "Title", "Task line", 0.85, 1.72, 11.6, 0.32, [[(f"The task: ", {"bold": True}), (f"{LBL[d]['what']}.", {})]], 13, "334155")
NTRAIN = {}
for r_ in latest.values():
    if r_.get("status") == "ok" and r_.get("kind") == "train" and r_.get("plan") != "smoke" and not (r_.get("overrides") or {}).get("limit_train") and r_.get("n_train"):
        NTRAIN[r_["dataset"]] = max(NTRAIN.get(r_["dataset"], 0), r_["n_train"])
def why(d):
    """Likely explanation per dataset (wording fixed per task, numbers from the data)."""
    rs, pe, best, worst, la, pf = ds_numbers(d); ft = sc("full_ft", d); zs = sc("zero_shot", d); b = best["scores"][d]["score"]; g = gn(best["key"], d)
    if d == "sentfin":
        return (f"likely because the pretrained model already understands sentiment and only needs steering, so tiny updates are enough "
                f"(LoRA trains {pct(CM['lora']['pct'])} of the weights and gets {gn('lora', d):.0f}%).")
    if d == "dolly":
        n = NTRAIN.get(d)
        return ((f"likely because there are only {n:,} training examples: updating all 77M weights overfits, while a small add-on acts as a regulariser"
                 if n else "likely because the training set is small: updating all weights overfits, while a small add-on acts as a regulariser")
                + (f", so {nm(best['key'])} beats full fine-tuning ({b:.1f} vs {ft:.1f})." if b > ft else "."))
    if d == "dialogsum":
        return (f"likely because long summaries need more rewriting capacity than a small add-on gives, but the model already writes English, "
                f"so the gap is small ({g:.0f}%).")
    if d == "chebi":
        return (f"likely because SMILES formulas are a new \"language\" the model never saw in pretraining (zero-shot {zs:.1f}); it needs broad changes "
                f"to the model, so full fine-tuning wins clearly ({ft:.1f} vs {b:.1f}).")
    return ""
def bestms(d):
    """Best cheap technique among those with the full seed count on d (1-seed rows are not crowned)."""
    pe = [m for m in PEFT if d in m["scores"]]; mx = max(m["scores"][d]["seeds"] for m in pe)
    return max([m for m in pe if m["scores"][d]["seeds"] == mx], key=lambda m: m["scores"][d]["score"])
def best1(d):
    """Top score among 1-seed rows if it beats the multi-seed winner (reported with a 1-seed mark)."""
    b = bestms(d); o = [m for m in PEFT if d in m["scores"] and m["scores"][d]["seeds"] < b["scores"][d]["seeds"] and m["scores"][d]["score"] > b["scores"][d]["score"]]
    return max(o, key=lambda m: m["scores"][d]["score"]) if o else None
def ds_numbers(d):
    rs = [m for m in CJ["methods"] if d in m["scores"]]; pe = [m for m in rs if m["key"] not in ("full_ft", "zero_shot")]
    best = bestms(d); worst = min(pe, key=lambda m: m["scores"][d]["score"])
    la = [gn(m["key"], d) for m in pe if m["key"] in LA]; pf = [m for m in pe if m["key"] in PF]
    return rs, pe, best, worst, la, pf
def ds_title(d, best, ft):
    name = TL(d); b = best["scores"][d]["score"]; g = gn(best["key"], d); k = best["key"]
    if b > ft: return f"{name}: {nm(k)} even beats full fine-tuning ({b:.1f} vs {ft:.1f})"
    if g >= 95: return f"{name}: the {nm(k).lower() if k == 'adapter' else nm(k)} matches full fine-tuning while training only {pct(best['pct'])} of the weights"
    if g >= 85: return f"{name}: the best cheap technique gets {g:.0f}% of the way to full fine-tuning"
    return f"{name}: every cheap technique falls short; the best gets only {g:.0f}% of the way"
def takeaway(d, la, pf, zs):
    below = [m for m in pf if m["scores"][d]["score"] < zs]
    a = f"LoRA-family and adapter techniques keep {min(la):.0f}–{max(la):.0f}% of the improvement; "
    if below: return a + f"{len(below)} of {len(pf)} prompt/prefix methods score below no training."
    pg = [gn(m["key"], d) for m in pf]
    return a + f"prompt/prefix methods only {min(pg):.0f}–{max(pg):.0f}%."
HOW = "How to read: longer bar = better; the score is printed on each bar; ★ = best cheap technique. Dashed line = full fine-tuning (train everything), dotted line = zero-shot (no training). "
for d, f in (("sentfin", "slide25.xml"), ("dolly", "slide36.xml"), ("chebi", "slide38.xml")):
    p, t = h.load(f)
    rs, pe, best, worst, la, pf = ds_numbers(d); ft = sc("full_ft", d); zs = sc("zero_shot", d)
    n90 = sum(1 for m in pe if gn(m["key"], d) >= 90)
    h.sp_text(t, "Kicker", [f"COMPARISON · {KL(d)}"])
    h.sp_text(t, "Title", [ds_title(d, best, ft)], size=24)
    task_line(t, d)
    h.sp_text(t, "Chart source", [HOW + DSI[d][2]], size=10.5, color="475569")
    h.place(t, "Chart source", x=0.85, y=6.47, w=6.9, h=0.5)
    h.sp_text(t, "Scope", [f"★ Best cheap technique: {nm(best['key'])} {best['scores'][d]['score']:.1f}", f"= {gn(best['key'], d):.0f}% of full fine-tuning's gain over zero-shot"])
    h.sp_text(t, "Caveats head", ["In plain words"])
    h.sp_text(t, "Caveat 1", [f"Full fine-tuning {ft:.1f} · zero-shot {zs:.1f}"], size=13)
    h.sp_text(t, "Caveat 2", [f"{n90} of {len(pe)} techniques reach 90% or more"], size=13)
    h.sp_text(t, "Caveat 3", [f"Weakest: {nm(worst['key'])} {worst['scores'][d]['score']:.1f}" + (" (below zero-shot)" if worst["scores"][d]["score"] < zs else "")], size=13)
    for c in ("Caveat 1", "Caveat 2", "Caveat 3"): h.place(t, c, w=4.3)
    h.sp_text(t, "Our question", [[("Takeaway: ", {"bold": True}), (takeaway(d, la, pf, zs), {"bold": False})]], size=12.5)
    for c in ("Caveat 3", "Caveat 3 dot"):
        sp_ = h.shape(t, c); sp_.getparent().remove(sp_)
    h.sp_text(t, "Caveat 2", [f"{n90} of {len(pe)} techniques reach 90% or more · weakest: {nm(worst['key'])} {worst['scores'][d]['score']:.1f}"], size=13)
    h.place(t, "Caveat 2", w=4.3, h=0.55)
    h.place(t, "Our question", x=7.85, y=5.3, w=4.65, h=0.72)
    add_text(t, "Our question", "Why", 7.85, 6.05, 4.65, 0.85, [[("Why: ", {"bold": True}), (why(d), {"bold": False})]], 12.5, "334155")
    h.save(p, t)
    notes(f, [f"{DSI[d][1]} test scores (" + ("mean of 3 seeds" if SEEDS[d] == [3] else "seed 42" if SEEDS[d] == [1] else "mean where 3 seeds") + "): " +
              "; ".join(f"{nm(m['key'])} {m['scores'][d]['score']:.2f}" + (f" ± {m['scores'][d]['std']:.2f}" if m['scores'][d]['std'] else "") for m in rs) + ".",
              "Improvement (% of full FT's gain over zero-shot): " + "; ".join(f"{nm(m['key'])} {gn(m['key'], d):.1f}%" for m in pe) + ".",
              f"Source: main_{d}.csv and gain_recovered.csv (notebook 5). Chart: charts/final_{d}.png."])
# DialogSum (numbered-points layout)
d = "dialogsum"; p, t = h.load("slide37.xml")
rs, pe, best, worst, la, pf = ds_numbers(d); ft = sc("full_ft", d); zs = sc("zero_shot", d)
n90 = sum(1 for m in pe if gn(m["key"], d) >= 90)
h.sp_text(t, "Kicker", [f"COMPARISON · {KL(d)}"])
h.sp_text(t, "Title", [ds_title(d, best, ft)], size=24)
task_line(t, d)
b1 = best1(d)
h.sp_text(t, "Point 1", [f"Best: {nm(best['key'])} {best['scores'][d]['score']:.1f}", (f"± {best['scores'][d]['std']:.1f} over {best['scores'][d].get('seeds', 3)} seeds; " if best['scores'][d]['std'] else "") + f"{gn(best['key'], d):.0f}% of full fine-tuning's improvement (full fine-tuning {ft:.1f})." + (f" {nm(b1['key'])} scores {b1['scores'][d]['score']:.1f} on 1 seed only." if b1 else "")])
h.sp_text(t, "Point 2", [f"{n90} of {len(pe)} reach 90% or more", f"LoRA-family and adapters: {min(la):.0f}–{max(la):.0f}%. Weakest: {nm(worst['key'])} {worst['scores'][d]['score']:.1f} (zero-shot {zs:.1f})."])
h.sp_text(t, "Point 3", ["Why", why(d)[0].upper() + why(d)[1:]])
add_text(t, "Title", "How to read", 0.95, 6.62, 6.4, 0.66, [HOW + DSI[d][2]], 10.5, "475569")
h.save(p, t)
notes("slide37.xml", [f"DialogSum test ROUGE-L (" + ("mean of 3 seeds" if SEEDS[d] == [3] else "seed 42") + "): " +
                      "; ".join(f"{nm(m['key'])} {m['scores'][d]['score']:.2f}" + (f" ± {m['scores'][d]['std']:.2f}" if m['scores'][d]['std'] else "") for m in rs) + ".",
                      "Source: main_dialogsum.csv, gain_recovered.csv. Chart: charts/final_dialogsum.png."])

# ---------- 28 trade-off (slide26.xml) ----------
p, t = h.load("slide26.xml")
kicker(t, "Slide title", "COMPARISON · QUALITY VS COST")
cm = CM[CHEAP]
h.sp_text(t, "Slide title", [f"All 4 datasets averaged: {nm(CHEAP)} gets {cm['avg_gain']:.0f}% of full fine-tuning's improvement while training {pct(cm['pct'])} of the weights"], size=24)
h.sp_text(t, "Figure citation", [[("How to read: ", {"bold": True}), ("each dot is one technique. Higher = closer to full fine-tuning; further left = fewer weights trained, so the top-left corner is best. "
                                  f"The height is the average {IMP} over {andlist([TL(d) for d in DSK])} {'' if MISSING == ['–'] else ' (* = not tested on ' + andlist(MISSING) + ')'}.", {})]], size=11, color="475569")
h.save(p, t)
notes("slide26.xml", ["Average improvement over tasks run and trainable share: " + "; ".join(f"{nm(m['key'])} {m['avg_gain']:.1f}% at {m['pct']:.3f}% ({m['n_ds']} tasks)" for m in CJ['methods'] if m['key'] != 'zero_shot') + ".",
                      "Source: gain_recovered.csv, main_sentfin.csv (pct_trainable). Chart: charts/final_tradeoff.png."])

# ---------- 29 which technique when (slide44.xml) ----------
p, t = h.load("slide44.xml")
kicker(t, "Slide title", "COMPARISON · DECISION LIST")
h.sp_text(t, "Slide title", ["Which technique when: a simple decision list"])
h.sp_text(t, "Slide subtitle", [f"Picks use all 4 datasets: {andlist([TL(d) for d in DSK])}. Every pick is backed by a number from the scorecard (slide 22)."])
a = CM[ALLR]; c = CM[CHEAP]; mk = CM[MEMK]; fk = CM[FASTK]
pfd = [m for m in PEFT if m["key"] in PF and "dolly" in m["scores"]]; zsd = sc("zero_shot", "dolly")
bestpf = max(pfd, key=lambda m: m["scores"]["dolly"]["score"]); worstpf = min(pfd, key=lambda m: m["scores"]["dolly"]["score"])
belowpf = [m for m in pfd if m["scores"]["dolly"]["score"] < zsd]
chb = bestms("chebi")
unad = CM["adapter"]["speed_pb"]["x"] if CM["adapter"]["speed_pb"] else None
WW = [("The best results overall", nm(ALLR), f"Highest average over all 4 tasks: {a['avg_gain']:.0f}% of full fine-tuning's improvement."),
      ("As few trained weights as possible", nm(CHEAP), f"{c['avg_gain']:.0f}% on average while training only {pct(c['pct'])} of the weights ({c['trainable']:,})."),
      ("Low training memory", nm(MEMK), f"{mk['peak_mb']:,.0f} MB vs {ftpk:,.0f} MB for full fine-tuning on {TL('dolly')} ({100 * (1 - mk['peak_mb'] / ftpk):.0f}% less)."),
      ("Fast answers after training", f"{nm(FASTK)} (merged)", f"{fk['speed_pb']['x']:.2f}× the untrained model's time once merged" + (f"; an unmerged adapter takes {unad:.2f}×." if unad else ".")),
      ("Generation tasks", "Avoid prompt / prefix methods", f"On {TL('dolly')} {len(belowpf)} of {len(pfd)} score below zero-shot ({zsd:.1f}); prompt tuning gets {gn('prompt', 'dialogsum'):.0f}% on {TL('dialogsum')}."),
      *([("Very little data", lead(min(LOWD)), f"With only {min(LOWD)} {LBL['sentfin']['dataset']} pairs it scores {LOWD[min(LOWD)][lead(min(LOWD))]:.1f}, the best of all (full fine-tuning {LOWD[min(LOWD)].get('Full fine-tuning', float('nan')):.1f}).")] if LOWD else []),
      *([("Keep the model's old skills", f"{min(FORG, key=FORG.get)} or LoRA", f"Smallest average drop on tasks it was not trained on: {FORG[min(FORG, key=FORG.get)]:.1f} points (LoRA {FORG.get('LoRA', float('nan')):.1f}; the adapter {FORG.get('Bottleneck adapter', float('nan')):.1f}).")] if FORG else []),
      (TL("chebi"), f"{nm(chb['key'])} or full fine-tuning", f"LoRA reaches only {gn('lora', 'chebi'):.0f}% here (vs {gn('lora', 'sentfin'):.0f}% on {TL('sentfin')}); the {nm(chb['key']).lower() if chb['key'] == 'adapter' else nm(chb['key'])} reaches {gn(chb['key'], 'chebi'):.0f}%.")]
spec = [("head", [dict(text=x, fill="35CFDF", color="1F1F1F", bold=True, size=12) for x in ("If you need…", "Pick", "Because")])]
for i, (a_, b_, c_) in enumerate(WW):
    fill = "FFFFFF" if i % 2 == 0 else "F4F7F9"
    spec.append(("body", [dict(text=a_, fill=fill, color="101C2C", bold=True, size=12), dict(text=b_, fill=fill, color="0B7F8F", bold=True, size=12),
                          dict(text=c_, fill=fill, color="404040", bold=False, size=11.5)]))
rebuild_table(t, "Table 1", [3.0, 2.9, 5.9], spec, {"head": 0.38, "body": 0.5}, y=1.7)
h.sp_text(t, "Common evaluation rule", [f"Improvement = % of full fine-tuning's gain over zero-shot. Memory = peak training memory on {TL('dolly')}; speed = time per answer vs the untrained model (batch size 1, {TL('sentfin')})."], size=11)
h.save(p, t)
notes("slide44.xml", ["Picks computed in compare_fill.py from comparison.json: best average over 4 tasks; best average per % trained (average ≥ 80%); lowest Dolly peak memory with average ≥ 80%; fastest merged forward time (speed_sentfin.csv)."])

# ---------- 31 H3 seeds: plain wording ----------
p, t = h.load("slide30.xml")
st_ = {m["key"]: m["scores"]["sentfin"]["std"] for m in CJ["methods"] if m["scores"]["sentfin"]["std"]}
mx = max(st_, key=st_.get)
h.sp_text(t, "Text 2", [f"{TL('sentfin')}, 3 seeds: the same top four every time; scores move by at most {st_[mx]:.1f} points"], size=26)
h.sp_text(t, "Text 6", [f"Every technique was trained with 3 seeds (42, 43, 44) on {TL('sentfin')} to check that the ranking does not depend on luck. A seed = the random starting point of training; std = how much the score moves between seeds."])
h.sp_text(t, "Dataset 1", ["What it tested", "Is one seed enough?", "Every technique × 3 seeds", "Same learning rate for all seeds"])
_s42 = {r["method"]: r["test"]["macro_f1"] for r in latest.values() if r.get("experiment") == "E1" and r.get("dataset") == "sentfin" and r.get("seed") == 42
       and r.get("status") == "ok" and not r.get("overrides") and r.get("method") != "zero_shot" and r.get("test")}
_mean = {m["key"]: m["scores"]["sentfin"]["score"] for m in CJ["methods"] if m["key"] != "zero_shot" and "sentfin" in m["scores"]}
_t42 = sorted(_s42, key=_s42.get, reverse=True)[:4]; _tm = sorted(_mean, key=_mean.get, reverse=True)[:4]
_same = set(_t42) == set(_tm)
h.sp_text(t, "Text 2", [f"{TL('sentfin')}, 3 seeds: " + ("the same top four with 1 or 3 seeds" if _same else f"{len(set(_t42) & set(_tm))} of the top four stay the same") + f"; largest spread ± {st_[mx]:.1f} ({nm(mx)})"], size=26)
h.sp_text(t, "Dataset 3", ["Verdict", "Seed 42 ranked the leaders right" if _same else "Seed 42 mostly ranked the leaders right", "Gaps under 1 point are noise", f"Prefix-Tuning varies by ± {st_['prefix']:.1f}"])
h.sp_text(t, "Text 11", ["Top 4 unchanged" if _same else f"Top 4: {len(set(_t42) & set(_tm))} of 4 kept"])
h.sp_text(t, "Metric explanation 1", [andlist([nm(k) for k in _tm]) + " lead on the 3-seed mean" + (" and with seed 42 alone." if _same else f"; seed 42 alone put {andlist([nm(k) for k in _t42 if k not in _tm])} in the top four.")])
h.sp_text(t, "Metric explanation 2", [f"Largest std of any method ({nm(mx)}): one of its seeds ended near a one-label answer." if st_[mx] > 10 else f"Largest std of any method ({nm(mx)})."])
h.sp_text(t, "Metric explanation 3", [f"Prefix-Tuning: {sc('prefix', 'sentfin'):.1f} on average over 3 seeds ({gn('prefix', 'sentfin'):.0f}% of full fine-tuning's improvement)."])
h.save(p, t)

# ---------- 33 H8 speed: no run counts ----------
p, t = h.load("slide41.xml")
h.sp_text(t, "Point 3", [f"{TL('dialogsum')} agrees", "Merged models stay close to the untrained model's speed on long summaries too."])
h.save(p, t)

# ---------- 35 conclusions (slide28.xml) ----------
p, t = h.load("slide28.xml")
pbb = bestms("sentfin")
dsb = bestms("dialogsum")
h.sp_text(t, "Kicker", ["CONCLUSIONS"])
h.sp_text(t, "Title", [f"Cheap techniques nearly match full fine-tuning, except on {TL('chebi')}"], size=28)
h.sp_text(t, "TextBox 6", ["Matches"]); h.sp_text(t, "TextBox 10", ["Close"]); h.sp_text(t, "TextBox 14", ["Falls short"])
h.sp_text(t, "TextBox 7", [f"On {TL('sentfin')}, the {nm(pbb['key']).lower() if pbb['key'] == 'adapter' else nm(pbb['key'])} matches full fine-tuning ({gn(pbb['key'], 'sentfin'):.0f}% of its improvement)."], size=15)
h.sp_text(t, "TextBox 11", [f"On {TL('dialogsum')}, the best cheap technique gets {gn(dsb['key'], 'dialogsum'):.0f}% of the way."], size=15)
h.sp_text(t, "TextBox 15", [f"On {TL('chebi')}, even the best cheap technique gets only {gn(chb['key'], 'chebi'):.0f}%."], size=15)
h.sp_text(t, "Watch-outs", [[("Bottom line: ", {"bold": True}),
    (f"{nm(CHEAP)} trains just {pct(c['pct'])} of the weights and still stays close. "
     f"{len(belowpf)} of {len(pfd)} prompt and prefix methods score below zero-shot on {TL('dolly')} (down to {worstpf['scores']['dolly']['score']:.1f} vs {zsd:.1f}), so avoid them for generation.", {"bold": False})]], size=15)
h.save(p, t)
notes("slide28.xml", ["Numbers from comparison.json (notebook 5 tables): " + f"{nm(pbb['key'])} SEntFiN {gn(pbb['key'], 'sentfin'):.1f}%; {nm(dsb['key'])} DialogSum {gn(dsb['key'], 'dialogsum'):.1f}%; "
                      f"{nm(chb['key'])} ChEBI-20 {gn(chb['key'], 'chebi'):.1f}%; {nm(CHEAP)} {c['pct']:.3f}% trainable, average {c['avg_gain']:.1f}%; prompt/prefix on Dolly below zero-shot: {len(belowpf)} of {len(pfd)} (lowest {nm(worstpf['key'])} {worstpf['scores']['dolly']['score']:.2f} vs zero-shot {zsd:.2f})."])

# ---------- 36 limitations (slide42.xml) ----------
p, t = h.load("slide42.xml")
h.sp_text(t, "Slide title", ["Limitations"])
h.sp_text(t, "Slide subtitle", ["What these results do not show."])
LM = [("Small model", "All results use FLAN-T5-small (77M parameters); the gaps may be different for larger models.")]
if one: LM.append(("Limited seeds", f"{andlist(one)} uses one seed (42), so small differences there may be noise; the other tasks average 3 seeds."))
mixed_rows = [(d, [nm(m["key"]) for m in PEFT if d in m["scores"] and m["scores"][d]["seeds"] == 1]) for d in DSK if len(SEEDS[d]) > 1]
for d, ms in mixed_rows:
    if ms: LM.append(("Single-seed rows", f"On {TL(d)}, {andlist(ms)} have 1 seed (marked ¹ / \"1 seed\"), so their small gaps may be noise."))
if RANK or VT: LM.append(("Single-run studies", "The LoRA-rank and virtual-token studies use one run per setting, so differences of 1–2 points may be noise."))
if REPRO:
    LM.append(("Hardware variance", f"The same run on a different GPU type moved scores by up to {max(abs(x) for x in REPRO['cross']):.1f} points; reruns on the same GPU type were identical."))
LM += [("One GPU type for cost", "Memory and speed were measured on one GPU type; absolute numbers will differ on other hardware." +
        (f" {andlist(STANDIN)} speed was timed on an untrained model of the same architecture (speed does not depend on weight values)." if STANDIN else "")),
       ("Prompt / prefix on generation", f"{len(belowpf)} of {len(pfd)} stay below zero-shot on {TL('dolly')} (down to {worstpf['scores']['dolly']['score']:.1f} vs {zsd:.1f}); prompt tuning gets {gn('prompt', 'dialogsum'):.0f}% on {TL('dialogsum')}."),
       ("Not studied", "Models larger than 77M parameters, other languages and tasks beyond these four datasets.")]
spec = [("head", [dict(text=x, fill="35CFDF", color="1F1F1F", bold=True, size=14) for x in ("Limitation", "What it means")])]
for i, (a_, b_) in enumerate(LM):
    fill = "FFFFFF" if i % 2 == 0 else "F4F7F9"
    spec.append(("body", [dict(text=a_, fill=fill, color="101C2C", bold=True, size=12.5), dict(text=b_, fill=fill, color="404040", bold=False, size=12.5)]))
rebuild_table(t, "Table 1", [3.0, 8.8], spec, {"head": 0.42, "body": 0.6}, y=1.62)
h.sp_text(t, "Common evaluation rule", ["Scores are test-set results; each technique's learning rate was picked earlier on validation data and reused unchanged on all 4 tasks."], size=12)
h.save(p, t)
notes("slide42.xml", [f"Seeds per dataset from main_*.csv: {SEEDS}. GPU for memory and speed runs (run records): {GPU}."])

# ---------- 37 links (slide31.xml) ----------
p, t = h.load("slide31.xml")
h.sp_text(t, "Text 6", ["Everything behind these slides is in the project's Google Drive (blue text is clickable)."])
for i, col in enumerate([["Results", "Results file (runs_final_v4.jsonl)", "One record per trained model"],
                         ["Analysis", "Notebook 5 (executed)", "Final outputs folder"],
                         ["Proof", "PROOF.md (score check)", (f"All {PROOF_N} test scores recomputed: exact match" if PROOF_N else "Scores recomputed from saved predictions")]], 1):
    h.sp_text(t, f"Dataset {i}", col)
h.sp_text(t, "QLoRA forward pass", [f"4 tasks  ·  {len(PEFT) + 1} techniques  ·  test-set scores"], size=22)
h.sp_text(t, "QLoRA formula key", [f"Results file: {LINKS['runs_final']}", f"Notebook 5: {LINKS['nb5']}", f"Final outputs: {LINKS['outputs']}", f"PROOF.md: {LINKS['proof']}"], size=10, color="0B7F8F")
h.save(p, t)
notes("slide31.xml", [f"{k}: {LINKS[k]}" for k in ("runs_final", "nb5", "outputs", "proof")])

# ---------- 38–39 appendix tables (slide45.xml, slide46.xml) ----------
def best_of(vals, low=False):
    vs = [v for v in vals if v is not None]
    return (min(vs) if low else max(vs)) if vs else None
rowsA = [m for m in CJ["methods"]]
p, t = h.load("slide45.xml")
h.sp_text(t, "Text 5", ["Appendix A · all scores"])
h.sp_text(t, "Text 6", ["Appendix A: every score, with its spread over seeds"])
head = [dict(text=x, fill="35CFDF", color="1F1F1F", bold=True, size=11) for x in ["Technique", "Weights trained"] + [TL2(d) for d in DSK] + ["Average\nimprovement"]]
spec = [("head", head)]
bestA = {d: bestms(d)["scores"][d]["score"] for d in DSK}
bestAvg = max(m["avg_gain"] for m in FOUR)
for i, m in enumerate(rowsA):
    k = m["key"]; base = "E6F4F7" if k == "full_ft" else "FFFFFF" if i % 2 == 0 else "F4F7F9"
    row = [dict(text=nm(k), fill=base, color="101C2C", bold=True, size=10.5), dict(text="0%" if k == "zero_shot" else pct(m["pct"]), fill=base, color="404040", bold=False, size=10.5)]
    for d in DSK:
        s_ = m["scores"].get(d)
        if not s_: row.append(dict(text="–", fill=base, color="94A3B8", bold=False, size=10.5)); continue
        hl = k not in ("full_ft", "zero_shot") and abs(s_["score"] - bestA[d]) < 1e-9
        row.append(dict(text=f"{s_['score']:.1f}" + (f" ± {s_['std']:.1f}" if s_["std"] else "¹" if (s_["seeds"] == 1 and k != "zero_shot" and max(x["scores"][d]["seeds"] for x in PEFT if d in x["scores"]) > 1) else ""), fill=TEAL if hl else base, color=WHITE if hl else "404040", bold=hl, size=10.5))
    av = m["avg_gain"]; hl = m in FOUR and abs(av - bestAvg) < 1e-9
    row.append(dict(text="–" if k == "zero_shot" else f"{av:.0f}%" + ("*" if m["n_ds"] < MAXDS else ""), fill=TEAL if hl else base, color=WHITE if hl else "404040", bold=hl, size=10.5))
    spec.append(("body", row))
rebuild_table(t, "Comparison Table", [2.4, 1.3, 1.6, 1.6, 1.6, 1.5, 1.6], spec, {"head": 0.42, "body": 0.262}, y=1.45)
h.shape(t, "Comparison Table").find("p:xfrm/a:off", ns).set("x", str(int(0.85 * EMU)))
fn = h.shape(t, "H1 footnote"); x = fn.find("p:spPr/a:xfrm", ns); x.find("a:off", ns).set("y", str(int(6.1 * EMU)))
seeds_txt = "; ".join(f"{TL(d)}: " + ("3 seeds" if SEEDS[d] == [3] else "1 seed" if SEEDS[d] == [1] else "1–3 seeds") for d in DSK)
set_text1(fn.find("p:txBody", ns), [f"Scores: {TL('sentfin')} macro-F1, {TL('dolly')} token F1, {TL('dialogsum')} and {TL('chebi')} ROUGE-L (all 0–100, higher is better), shown as mean ± std. Teal = best technique per column; full fine-tuning is the reference row. Seeds: {seeds_txt}; zero-shot has no training, so no spread.",
                                    (f"– = not tested on that task. ¹ = 1 seed. Average improvement = mean {IMP} over the tasks tested; * = not tested on {andlist(MISSING)}, so its average is over fewer tasks." if MISSING != ["–"] else f"Every technique was run on every task with 3 seeds. Average improvement = mean {IMP} over the 4 tasks.")], size=10, color=MUTED)
h.sp_text(t, "Text 17", ["42"]); h.save(p, t)
notes("slide45.xml", ["Source: main_sentfin.csv, main_dolly.csv, main_dialogsum.csv, main_chebi.csv, gain_recovered.csv (notebook 5)."])

p, t = h.load("slide46.xml")
h.sp_text(t, "Text 5", ["Appendix B · cost"])
h.sp_text(t, "Text 6", ["Appendix B: what each technique costs to train and run"])
head = [dict(text=x, fill="35CFDF", color="1F1F1F", bold=True, size=11) for x in ("Technique", "Weights trained", "Share of model", f"Training memory\n{TL('dolly')}", f"Answer time\n{TL('sentfin')}", f"Answer time\n{TL('dialogsum')}", "Average\nimprovement")]
spec = [("head", head)]
bM = best_of([m["peak_mb"] for m in PEFT], low=True); bP = best_of([m["speed_pb"]["x"] for m in PEFT if m["speed_pb"]], low=True)
bD = best_of([m["speed_ds"]["x"] for m in PEFT if m["speed_ds"]], low=True)
def spd(sv): return "–" if not sv else f"{sv['x']:.2f}×" + (" (merged)" if sv["merged"] else "")
for i, m in enumerate(rowsA):
    k = m["key"]; base = "E6F4F7" if k == "full_ft" else "FFFFFF" if i % 2 == 0 else "F4F7F9"; peft_ = k not in ("full_ft", "zero_shot")
    def cell_(txt, hl=False): return dict(text=txt, fill=TEAL if hl else base, color=WHITE if hl else ("94A3B8" if txt == "–" else "404040"), bold=hl, size=10.5)
    row = [dict(text=nm(k), fill=base, color="101C2C", bold=True, size=10.5), cell_(f"{m['trainable']:,}"), cell_("0%" if k == "zero_shot" else pct(m["pct"])),
           cell_("–" if not m["peak_mb"] else f"{m['peak_mb']:,.0f} MB", peft_ and m["peak_mb"] == bM),
           cell_(spd(m["speed_pb"]), peft_ and m["speed_pb"] and m["speed_pb"]["x"] == bP),
           cell_(spd(m["speed_ds"]), peft_ and m["speed_ds"] and m["speed_ds"]["x"] == bD),
           cell_("–" if k == "zero_shot" else f"{m['avg_gain']:.0f}%" + ("*" if m["n_ds"] < MAXDS else ""))]
    spec.append(("body", row))
rebuild_table(t, "Comparison Table", [2.3, 1.4, 1.2, 1.7, 1.85, 1.85, 1.3], spec, {"head": 0.42, "body": 0.262}, y=1.45)
h.shape(t, "Comparison Table").find("p:xfrm/a:off", ns).set("x", str(int(0.85 * EMU)))
fn = h.shape(t, "H1 footnote"); x = fn.find("p:spPr/a:xfrm", ns); x.find("a:off", ns).set("y", str(int(6.1 * EMU)))
set_text1(fn.find("p:txBody", ns), [f"Teal = lowest per column among the cheap techniques. Memory and time measured on one 24 GB GPU; time = forward pass vs the untrained model, batch size 1, merged where the technique allows it.",
                                    f"– = not measured (zero-shot is not trained; {TL('dialogsum')} timings exist for {sum(1 for m in PEFT if m['speed_ds'])} cheap techniques)." + ((" * = not tested on " + andlist(MISSING) + ", so its average is over fewer tasks.") if MISSING != ["–"] else "")], size=10, color=MUTED)
h.sp_text(t, "Text 17", ["43"]); h.save(p, t)
notes("slide46.xml", ["Source: main_sentfin.csv (trainable, pct_trainable), main_dolly.csv (peak_mb), speed_sentfin.csv and speed_dialogsum.csv (forward_vs_base), gain_recovered.csv."])

# ---------- clarity pass: name the dataset on the out-of-domain, memory and speed slides ----------
p, t = h.load("slide27.xml")
h.sp_text(t, "Kicker", [f"OUT-OF-DOMAIN · TRAINED ON {LBL['sentfin']['dataset'].upper()}, TESTED ON FINANCIAL TWEETS"])
h.sp_text(t, "Title", [f"Financial tweets: models lose {avg:.1f} points on average; low-rank and adapters still score {(f'{min(lowad_t):.0f}–{max(lowad_t):.0f}' if round(min(lowad_t)) != round(max(lowad_t)) else f'about {min(lowad_t):.0f}')}"], size=24)
add_text(t, "Title", "Task line", 0.85, 1.72, 11.6, 0.32, [[("The test: ", {"bold": True}), (f"models trained on {TL('sentfin')} news are scored, unchanged, on financial tweets they never saw.", {})]], 13, "334155")
h.save(p, t)

p, t = h.load("slide40.xml")
kicker(t, "Slide title", f"TRAINING MEMORY · {KL('dialogsum')}")
h.sp_text(t, "Slide title", [f"Memory on {TL('dialogsum')}: QLoRA saves only {min(q_vs_l):.0f}–{max(q_vs_l):.0f}% over LoRA; LoRA uses {min(l_vs_f):.0f}–{max(l_vs_f):.0f}% less than full fine-tuning"], size=24)
h.save(p, t)

p, t = h.load("slide41.xml")
h.sp_text(t, "Kicker", [f"ANSWER SPEED · {KL('sentfin')}"])
h.sp_text(t, "Title", [f"Speed on {TL('sentfin')}: merged adapters run at {min(mg[k] for k in low):.2f}–{max(mg[k] for k in low):.2f}× the untrained model; unmerged QLoRA {un['qlora']:.2f}×"], size=24)
add_text(t, "Title", "Task line", 0.85, 1.72, 11.6, 0.32, [[("Merged ", {"bold": True}), ("= trained weights folded into the model after training. 1.0× = the untrained model's speed; lower = faster.", {})]], 13, "334155")
h.save(p, t)

p, t = h.load("slide14.xml")
h.sp_text(t, "Text 6", [f"Same data split and scoring rules for every technique. Fourth dataset, {TL('chebi')}: {LBL['chebi']['what']}; scored with {LBL['chebi']['metric']}."])
h.save(p, t)

# ---------- 38 why these results (slide51.xml, decision-list layout) ----------
p, t = h.load("slide51.xml")
kicker(t, "Slide title", "RESULTS · LIKELY EXPLANATIONS")
h.sp_text(t, "Slide title", ["Why these results: the likely reasons"])
h.sp_text(t, "Slide subtitle", ["What we measured (left) and the most likely explanation (right). Reasons are interpretations, not separately tested."])
def short_why(d): return why(d)[0].upper() + why(d)[1:]
rsP, peP, bestP, _, laP, _ = ds_numbers("sentfin"); rsD, peD, bestD, _, _, _ = ds_numbers("dolly")
_, _, bestS, _, _, _ = ds_numbers("dialogsum"); _, _, bestC, _, _, _ = ds_numbers("chebi")
la4 = [m for m in FOUR if m["key"] in LA]
rk_c = RANK.get("chebi", {}); rk_p = RANK.get("sentfin", {})
fmin = min(FORG, key=FORG.get) if FORG else None; fmax = max(FORG, key=FORG.get) if FORG else None
YW = [(f"{TL('sentfin')}: LoRA-family and adapters get {min(laP):.0f}–{max(laP):.0f}%", short_why("sentfin")),
      (f"{TL('dolly')}: {nm(bestD['key'])} {sc(bestD['key'], 'dolly'):.1f} vs full fine-tuning {sc('full_ft', 'dolly'):.1f}", short_why("dolly")),
      (f"{TL('dialogsum')}: best cheap technique {gn(bestS['key'], 'dialogsum'):.0f}%", short_why("dialogsum")),
      (f"{TL('chebi')}: best cheap technique only {gn(bestC['key'], 'chebi'):.0f}%" + (f"; LoRA climbs from {rk_c[min(rk_c)]:.1f} (r={min(rk_c)}) to {rk_c[max(rk_c)]:.1f} (r={max(rk_c)})" if rk_c else ""),
       short_why("chebi") + (" More rank = more capacity, which helps here but not on SEntFiN." if rk_c else "")),
      (f"Prompt / prefix: {len(belowpf)} of {len(pfd)} below zero-shot on {TL('dolly')}",
       "Likely because they only add a few learned input vectors and change no weights: too little capacity for a 77M model. Published work finds they catch up only at billions of parameters."),
      (f"Bottleneck adapter averages {CM['adapter']['avg_gain']:.0f}% vs LoRA {CM['lora']['avg_gain']:.0f}%",
       f"Likely because it trains more weights ({pct(CM['adapter']['pct'])} vs {pct(CM['lora']['pct'])}) and adds a nonlinearity, so it can learn richer changes."),
      *([(f"Forgetting: {fmin} drops least ({FORG[fmin]:.1f}), the {NL.get(fmax, fmax)} most ({FORG[fmax]:.1f})",
          "Likely because the adapter adds new nonlinear layers that can override what the model did before, while (IA)3 only rescales existing activations.")] if FORG else []),
      *([(f"Little data: with {min(LOWD)} pairs {lead(min(LOWD))} is best ({LOWD[min(LOWD)][lead(min(LOWD))]:.1f})",
          ("Likely because entity-level sentiment is a new answer format for the model: updating all weights adapts to it fastest, even from a few examples." if lead(min(LOWD)) == "Full fine-tuning" else "Likely because a small low-rank update is hard to overfit with so few examples; with more data, updating all weights pays off again."))] if LOWD else []),
      (f"QLoRA saves only {min(q_vs_l):.0f}–{max(q_vs_l):.0f}% memory over LoRA ({TL('dialogsum')})",
       "Likely because in a tiny model the activations, not the weights, take most of the memory, so storing the weights in 4 bits saves little."),
      (f"Financial tweets: models trained on {LBL['sentfin']['dataset']} drop {avg:.1f} points on average",
       f"Likely because every method learned from formal {LBL['sentfin']['dataset']} news; tweets use different words and style, so all trained models drop.")]
spec = [("head", [dict(text=x, fill="35CFDF", color="1F1F1F", bold=True, size=12) for x in ("What we found", "Likely reason")])]
for i, (a_, b_) in enumerate(YW):
    fill = "FFFFFF" if i % 2 == 0 else "F4F7F9"
    spec.append(("body", [dict(text=a_, fill=fill, color="101C2C", bold=True, size=10), dict(text=b_, fill=fill, color="404040", bold=False, size=10)]))
rebuild_table(t, "Table 1", [4.4, 7.4], spec, {"head": 0.3, "body": 0.43}, y=1.56)
h.sp_text(t, "Common evaluation rule", [f"% = {IMP}. Numbers from the notebook 5 results tables; training-set size from the run records."], size=11)
h.save(p, t)
notes("slide51.xml", ["Why slide. Training-set sizes (n_train): " + ", ".join(f"{LBL[d]['dataset']} {NTRAIN.get(d, 0):,}" for d in DSK) +
                      ". Explanations are standard interpretations (task familiarity, overfitting on small data, capacity of prompt methods at small scale, activation memory) and were not separately tested."])

# ---------- conclusions: result summary ----------
p, t = h.load("slide28.xml")
h.sp_text(t, "Title", [f"Conclusion: adapters or LoRA when the task is half-known, full fine-tuning for a new domain"], size=26)
h.sp_text(t, "TextBox 6", ["Half-known task"]); h.sp_text(t, "TextBox 10", ["Close"]); h.sp_text(t, "TextBox 14", ["New domain"])
h.sp_text(t, "TextBox 7", [f"On {TL('sentfin')}, the bottleneck adapter gets {gn('adapter', 'sentfin'):.0f}% and LoRA {gn('lora', 'sentfin'):.0f}% of full fine-tuning's gain with under 1% of the weights."], size=13.5)
h.sp_text(t, "TextBox 11", [f"On {TL('dialogsum')}, the {NL.get(nm(dsb['key']), nm(dsb['key']))} gets {gn(dsb['key'], 'dialogsum'):.0f}%; on {TL('dolly')}, {nm(bestD['key'])} even beats full fine-tuning."], size=13.5)
h.sp_text(t, "TextBox 15", [f"On {TL('chebi')}, a new \"language\", the best cheap technique gets only {gn(chb['key'], 'chebi'):.0f}% and LoRA {gn('lora', 'chebi'):.0f}%: use full fine-tuning."], size=13.5)
h.sp_text(t, "Watch-outs", [[("Avoid prompt / prefix tuning on small models: ", {"bold": True}),
    (f"{len(belowpf)} of {len(pfd)} score below zero-shot on {TL('dolly')}. Cheapest strong option: {nm(CHEAP)}, {c['avg_gain']:.0f}% on average with {pct(c['pct'])} of the weights.", {"bold": False})]]
    + ([[("Special cases: ", {"bold": True}), (f"very little data → {lead(min(LOWD))} ({LOWD[min(LOWD)][lead(min(LOWD))]:.1f} with {min(LOWD)} pairs); keep old skills → {min(FORG, key=FORG.get)} (average drop {min(FORG.values()):.1f}) or LoRA ({FORG.get('LoRA', float('nan')):.1f}).", {"bold": False})]] if LOWD and FORG else []), size=14)
h.save(p, t)

# kickers that name the dataset
def set_kicker(f, txt):
    p, t = h.load(f)
    for nm_ in ("Kicker", "Text 5"):
        try:
            h.sp_text(t, nm_, [txt]); break
        except KeyError: pass
    else: kicker(t, "Text 2", txt)
    h.save(p, t)
set_kicker("slide30.xml", f"STABILITY · {KL('sentfin')}")
set_kicker("slide34.xml", "SIMPLEXLORA VS LORA · ALL 4 DATASETS")

# ---------- 31–34 extra studies (copies of the out-of-domain layout: slide47–50.xml) ----------
HOWX = "How to read: higher = better; gold ring = best setting. "
def extra(f, kick, title, task, p1, p2, why_, how):
    p, t = h.load(f)
    h.sp_text(t, "Kicker", [kick]); h.sp_text(t, "Title", [title], size=24)
    add_text(t, "Title", "Task line", 0.85, 1.72, 11.6, 0.32, [[("The test: ", {"bold": True}), (task, {})]], 13, "334155")
    h.sp_text(t, "Point 1", p1); h.sp_text(t, "Point 2", p2); h.sp_text(t, "Point 3", ["Why", why_])
    add_text(t, "Title", "How to read", 0.95, 6.62, 6.4, 0.66, [how], 10.5, "475569")
    h.save(p, t)
if RANK:
    rp, rc = RANK["sentfin"], RANK["chebi"]; bp = max(rp, key=rp.get); bc = max(rc, key=rc.get)
    extra("slide47.xml", f"LORA RANK · {KL('sentfin')} AND {KL('chebi')}",
          f"LoRA rank: {TL('sentfin')} peaks at r={bp} ({rp[bp]:.1f}); {TL('chebi')} keeps improving up to r={bc} ({rc[bc]:.1f})",
          "LoRA trained with different ranks r (the size of its small update; higher r = more trainable weights).",
          [f"{LBL['sentfin']['dataset']}: higher rank helps a little", ", ".join([f"r={min(rp)} {rp[min(rp)]:.1f}"] + ([f"r=8 {rp[8]:.1f}"] if 8 in rp and 8 not in (min(rp), bp) else []) + [f"r={bp} {rp[bp]:.1f} (best)"] + ([f"r={max(rp)} {rp[max(rp)]:.1f}"] if max(rp) != bp else [])) + "."],
          [f"{LBL['chebi']['dataset']}: more rank helps", f"r={min(rc)} {rc[min(rc)]:.1f} → r={bc} {rc[bc]:.1f}; full fine-tuning {sc('full_ft', 'chebi'):.1f}." +
           (f" LoRA on all layers, r={max(RANK_ALL)}: {RANK_ALL[max(RANK_ALL)]:.1f}." if RANK_ALL else "")],
          "Likely because sentiment needs only light steering, while a new domain (SMILES chemistry) needs much more capacity.",
          HOWX + f"Scores: Macro-F1 ({LBL['sentfin']['dataset']}), ROUGE-L ({LBL['chebi']['dataset']}), 0–100. Each point is one run (seed 42), except {LBL['sentfin']['dataset']} r=8 (3-seed mean).")
    notes("slide47.xml", ["lora_rank.csv (q, v targets): " + "; ".join(f"{d} r={r}: {v:.2f}" for d, dd in RANK.items() for r, v in sorted(dd.items())) + f". All-layer ChEBI-20: {RANK_ALL}."])
if VT:
    bestvt = {m: max(v, key=v.get) for m, v in VT.items()}; top = max(VT, key=lambda m: VT[m][bestvt[m]])
    pf_, pr_ = VT.get("Prefix-Tuning", {}), VT.get("Prompt-Tuning", {})
    extra("slide48.xml", f"VIRTUAL TOKENS · {KL('sentfin')}",
          f"Virtual tokens on {TL('sentfin')}: {top} is best with {bestvt[top]} tokens ({VT[top][bestvt[top]]:.1f}), still below LoRA ({sc('lora', 'sentfin'):.1f})",
          "prefix, prompt and P-Tuning with 5, 20, 50 and 100 learned virtual tokens (the length of the trained prompt).",
          [f"Prefix-Tuning: fewer is better", f"Best with {bestvt['Prefix-Tuning']} tokens ({pf_[bestvt['Prefix-Tuning']]:.1f}); {max(pf_)} tokens fall to {pf_[max(pf_)]:.1f}."] if pf_ else ["", ""],
          [f"Prompt-Tuning: more tokens", f"{min(pr_)} tokens: {pr_[min(pr_)]:.1f} (zero-shot {sc('zero_shot', 'sentfin'):.1f}); best {bestvt['Prompt-Tuning']} tokens: {pr_[bestvt['Prompt-Tuning']]:.1f}."] if pr_ else ["", ""],
          "Likely because the tokens are all these methods learn: prompt tuning needs more of them to steer the model, while long prefixes are harder to train.",
          HOWX + f"Dashed = full fine-tuning, dotted = zero-shot. Macro-F1, 0–100. One run per point (seed 42).")
    notes("slide48.xml", ["virtual_tokens.csv: " + "; ".join(f"{m}: " + ", ".join(f"{k} → {v:.2f}" for k, v in sorted(d.items())) for m, d in VT.items())])
if LOWD:
    n0 = min(LOWD); ns_ = sorted(LOWD); mids = [n for n in ns_ if n not in (n0, max(ns_))]
    extra("slide49.xml", f"LITTLE DATA · {KL('sentfin')}",
          f"Little data on {TL('sentfin')}: with {n0} pairs {lead(n0)} is best ({LOWD[n0][lead(n0)]:.1f})" + ("; it stays best at every size" if all(lead(n) == lead(n0) for n in ns_[:-1]) else "; with more data full fine-tuning leads again"),
          f"train on only " + ", ".join(f"{n:,}" for n in ns_[:-1]) + f" pairs (3 seeds each) and compare with the full {max(ns_):,}.",
          [f"{n0} pairs: {lead(n0)} {LOWD[n0][lead(n0)]:.1f}", f"Full fine-tuning {LOWD[n0].get('Full fine-tuning', float('nan')):.1f}, (IA)3 {LOWD[n0].get('(IA)3', float('nan')):.1f}, adapter {LOWD[n0].get('Bottleneck adapter', float('nan')):.1f}."],
          [(f"{mids[0]:,}+ pairs: {lead(mids[0])}") if mids else "More data", ", ".join(f"{n:,}: {lead(n)} {LOWD[n][lead(n)]:.1f}" for n in mids) +
           (f". Prompt-Tuning stays at {LOWD[n0]['Prompt-Tuning']:.1f} (one label for everything)." if 'Prompt-Tuning' in LOWD[n0] else ".")],
          ("Likely because entity-level sentiment is a new answer format for the model: updating all weights adapts to it fastest, even from a few examples." if lead(n0) == "Full fine-tuning" else "Likely because a small low-rank update is hard to overfit with very few examples; with more data, updating all weights pays off."),
          f"How to read: each line is one technique; higher = better; ★ = best with {n0} pairs. Macro-F1, 0–100, mean of 3 seeds.")
    notes("slide49.xml", ["low_data.csv (mean of 3 seeds): " + "; ".join(f"n={n}: " + ", ".join(f"{m} {v:.2f}" for m, v in LOWD[n].items()) for n in sorted(LOWD))])
if FORG:
    _zb = next((r_ for r_ in latest.values() if r_.get("kind") == "forgetting" and r_.get("method") == "zero_shot" and r_.get("dataset") == "all"), None)
    ZS_SST2 = _zb["probes"]["sst2"]["accuracy"] if _zb else None
    fmin = min(FORG, key=FORG.get); fmax = max(FORG, key=FORG.get)
    worst = max(((r_["trained on"], r_["method"], p_, _f(r_[p_])) for r_ in FROWS for p_ in ("sst2", "sentfin", "dolly", "dialogsum", "chebi") if r_[p_] not in ("", None)), key=lambda x: x[3])
    extra("slide50.xml", "FORGETTING · OLD SKILLS AFTER TRAINING ON ONE DATASET",
          f"Forgetting: {fmin} keeps old skills best (average drop {FORG[fmin]:.1f}); the {NL.get(fmax, fmax)} forgets most ({FORG[fmax]:.1f})",
          f"train on one of the 4 datasets, then score on SST-2 (general sentiment) and the other 3; drop = zero-shot − new score.",
          [f"Least forgetting: {fmin} {FORG[fmin]:.1f}", "LoRA-family: " + ", ".join(f"{m} {FORG[m]:.1f}" for m in ("LoRA", "QLoRA", "DoRA") if m in FORG) + "."],
          [f"Worst case: {worst[3]:.1f} points", f"The {NL.get(worst[1], worst[1])} trained on {worst[0].split(' (')[0]} loses {worst[3]:.1f} points on {'SST-2' if worst[2] == 'sst2' else worst[2]}" + (f": from {ZS_SST2:.1f} to 0 (no valid sentiment answer left)." if worst[2] == "sst2" and ZS_SST2 is not None and abs(worst[3] - ZS_SST2) < 0.05 else f" (zero-shot {ZS_SST2:.1f})." if worst[2] == "sst2" and ZS_SST2 is not None else ".")],
          "Likely because the adapter adds new nonlinear layers that can override what the model did before, while (IA)3 only rescales existing activations.",
          "How to read: shorter bar = keeps old skills better. Average drop in points over all trained-on datasets and probe tasks (same definition as notebook 5).")
    notes("slide50.xml", ["forgetting.csv, mean per method over probes (notebook 5 Q6 definition): " + "; ".join(f"{m} {v:.2f}" for m, v in sorted(FORG.items(), key=lambda x: x[1])) + f". Worst: {worst}."])
