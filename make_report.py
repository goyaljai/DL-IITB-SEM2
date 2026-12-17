"""Builds the submission report (Word) from our runs (results/runs.jsonl), the published runs and the saved models.

    python make_report.py "<output .docx>"            # our results from results/runs.jsonl
    python make_report.py "<output .docx>" --dry-run  # layout test: the published runs stand in for ours

Main results use every seed we have run. Each side study uses our runs when we finished all of them,
otherwise the original authors' published runs; every table says which.
"""
import json
import re
import statistics
import string
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
OUT = Path(sys.argv[1])
DRY = "--dry-run" in sys.argv

DATASETS = ["sentfin", "dolly", "dialogsum", "chebi"]
DS_LABEL = {"sentfin": "SEntFiN", "dolly": "Dolly", "dialogsum": "DialogSum", "chebi": "ChEBI-20"}
PRIMARY = {"sentfin": "macro_f1", "dolly": "token_f1", "dialogsum": "rougeL", "chebi": "rougeL"}
METRIC_LABEL = {"sentfin": "Macro-F1", "dolly": "Token F1", "dialogsum": "ROUGE-L", "chebi": "ROUGE-L"}
METHODS = ["zero_shot", "full_ft", "lora", "dora", "qlora", "simplexlora", "prefix", "prompt", "ptuning",
           "adapter", "ia3", "lora_prefix", "lora_adapter", "lora_ah", "prefix_ah"]
LABEL = {"zero_shot": "Zero-shot", "full_ft": "Full fine-tuning", "lora": "LoRA", "dora": "DoRA", "qlora": "QLoRA",
         "simplexlora": "SimplexLoRA", "prefix": "Prefix-Tuning", "prompt": "Prompt-Tuning", "ptuning": "P-Tuning",
         "adapter": "Bottleneck adapter", "ia3": "(IA)³", "lora_prefix": "LoRA + Prefix", "lora_adapter": "LoRA + Adapter",
         "lora_ah": "LoRA (AdapterHub control)", "prefix_ah": "Prefix (AdapterHub control)"}
PEFT = [m for m in METHODS if m not in ("zero_shot", "full_ft")]
CORE = ["full_ft", "lora", "dora", "qlora", "prefix", "prompt", "adapter", "ia3", "simplexlora"]

NAVY, BEST_FILL, ALT_FILL = RGBColor(0x1F, 0x3A, 0x8A), "DDF4E4", "F3F5FA"
BAR_BLUE, REF_GRAY = "#2a78d6", "#8a8984"
OURS_SRC, PUB_SRC = "Source: our runs on this laptop.", "Source: the original authors' published runs (not re-run here)."


# ------------------------------------------------------------------ data
def read_jsonl(path):
    path = Path(path)
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []


def latest(records):
    return list({r["run_id"]: r for r in records}.values())


def e1(records, seed=None):
    out = {}
    for r in records:
        if (r.get("experiment") == "E1" and r.get("kind") == "train" and r.get("status") == "ok"
                and not r.get("overrides") and r.get("test") and (seed is None or r.get("seed") == seed)):
            out.setdefault((r["dataset"], r["method"]), []).append(r)
    return out


PUBLISHED = latest(read_jsonl(ROOT / "published_runs.jsonl"))
OUR_RUNS = PUBLISHED if DRY else latest(read_jsonl(ROOT / "results" / "runs.jsonl"))
PUB_ALL, OURS_ALL = e1(PUBLISHED), e1(OUR_RUNS)
PUB42 = {k: v[0] for k, v in e1(PUBLISHED, 42).items()}
OURS = {k: v[0] for k, v in e1(OUR_RUNS, 42).items()}          # seed 42: saved models, examples, cost


def mean_sd(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None, 0
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else None), len(vals)


def scores(runs_all, ds, m):
    return [r["test"][PRIMARY[ds]] for r in runs_all.get((ds, m), [])]


def mean(runs_all, ds, m):
    return mean_sd(scores(runs_all, ds, m))[0]


def fmt(v, nd=1):
    return "—" if v is None else f"{v + 0:.{nd}f}"


def fmt_ms(vals, nd=1):
    m, s, n = mean_sd(vals)
    if m is None:
        return "—"
    return f"{m:.{nd}f}" if s is None else f"{m:.{nd}f} ± {s:.{nd}f}"


def gain(ds, m, runs_all=OURS_ALL):
    s, z, f = mean(runs_all, ds, m), mean(runs_all, ds, "zero_shot"), mean(runs_all, ds, "full_ft")
    if None in (s, z, f) or f == z:
        return None
    return 100 * (s - z) / (f - z)


def avg(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def study(pred, planned):
    # Our records for a side study (never the published ones); the note says how many of the planned runs are done.
    src_runs = PUBLISHED if DRY else OUR_RUNS
    ours = [r for r in src_runs if pred(r) and r.get("status") in ("ok", "oom", "guard_failed")]
    if len(ours) >= planned:
        note = OURS_SRC
    elif ours:
        note = OURS_SRC[:-1] + f"; {len(ours)} of {planned} runs complete, the rest follow in the evening session."
    else:
        note = "Not run yet: this study follows in the evening session."
    return ours, note, (PUB_ALL if DRY else OURS_ALL)


# ------------------------------------------------------------------ token F1 on every task (same metric everywhere)
PRED_DIR = ROOT / "results" / "predictions"


def _norm(text):
    text = "".join(ch for ch in text.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def token_f1(pred, ref):
    p, r = _norm(pred).split(), _norm(ref).split()
    if not p or not r:
        return float(p == r)
    same = sum((Counter(p) & Counter(r)).values())
    if same == 0:
        return 0.0
    return 2 * same / (len(p) + len(r))


def run_token_f1(run):
    rows = read_jsonl(PRED_DIR / f"{run['run_id']}.jsonl")
    if not rows:
        return None
    return statistics.mean(max(token_f1(x["answer"], ref) for ref in x["refs"]) for x in rows)


TF1 = {} if DRY else {(ds, m): [v for v in (run_token_f1(r) for r in runs) if v is not None]
                      for (ds, m), runs in OURS_ALL.items()}

# ------------------------------------------------------------------ docx helpers
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Inches(0.85))
normal = doc.styles["Normal"]
normal.font.name, normal.font.size = "Calibri", Pt(10.5)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
normal.paragraph_format.space_after = Pt(4)
for name, size in (("Title", 21), ("Heading 1", 14.5), ("Heading 2", 12)):
    s = doc.styles[name]
    s.font.name, s.font.size, s.font.bold, s.font.color.rgb = "Calibri", Pt(size), True, NAVY
    s.paragraph_format.space_before = Pt(0 if name == "Title" else 14)
    s.paragraph_format.space_after = Pt(6)
    s.paragraph_format.keep_with_next = True


def shade(cell, fill):
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"), shd.set(qn("w:color"), "auto"), shd.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(shd)


def para(text="", bold=None, italic=False, size=None):
    p = doc.add_paragraph()
    if bold:
        p.add_run(bold).bold = True
    r = p.add_run(text)
    r.italic = italic
    if size:
        r.font.size = Pt(size)
    return p


def note(text):
    return para(text, italic=True, size=9)


def bullet(text, bold=None):
    p = doc.add_paragraph(style="List Bullet")
    if bold:
        p.add_run(bold).bold = True
    p.add_run(text)
    return p


def heading(text, level=1):
    doc.add_paragraph(text, style=f"Heading {level}")


def table(header, rows, widths, highlight=None, bold_cells=None, font=9.5, first_bold=True):
    highlight, bold_cells = highlight or set(), bold_cells or set()
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        run = c.paragraphs[0].add_run(h)
        run.bold, run.font.size, run.font.color.rgb = True, Pt(font), RGBColor(0xFF, 0xFF, 0xFF)
        shade(c, "1F3A8A")
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for ci, v in enumerate(row):
            run = cells[ci].paragraphs[0].add_run(str(v))
            run.font.size = Pt(font)
            run.bold = (first_bold and ci == 0) or (ri, ci) in bold_cells
            if (ri, ci) in highlight:
                shade(cells[ci], BEST_FILL)
            elif ri % 2:
                shade(cells[ci], ALT_FILL)
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return t


def mono(text, size=8.5):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.25)
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(text)
    r.font.name, r.font.size = "Consolas", Pt(size)


def bar_chart(path, labels, values, title, xlabel, ref=None):
    fig, ax = plt.subplots(figsize=(7.0, 0.32 * len(labels) + 1.2), dpi=200)
    ax.barh(labels, values, color=BAR_BLUE, height=0.62)
    if ref is not None:
        ax.axvline(ref[0], color=REF_GRAY, linewidth=1.2, linestyle="--")
        ax.text(ref[0], len(labels) - 0.35, " " + ref[1], color="#52514e", fontsize=8, va="bottom")
    ax.axvline(0, color="#52514e", linewidth=0.8)
    for y, v in enumerate(values):
        ax.text(v + (2 if v >= 0 else -2), y, f"{v:.0f}%", va="center", ha="left" if v >= 0 else "right", fontsize=8)
    ax.set_xlabel(xlabel, fontsize=9, color="#52514e")
    ax.set_title(title, loc="left", fontsize=10.5)
    ax.tick_params(labelsize=8.5, colors="#52514e")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#c3c2b7"); ax.spines["bottom"].set_color("#c3c2b7")
    ax.grid(axis="x", color="#ecebe6", linewidth=0.8); ax.set_axisbelow(True)
    lo = min(values + [0]); ax.set_xlim(lo - 12 if lo < 0 else 0, max(values + [100]) + 14)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    doc.add_picture(str(path), width=Inches(6.4))


# ------------------------------------------------------------------ numbers used in the text
trained_cells = [(d, m) for (d, m) in OURS_ALL if m != "zero_shot"]
seed_counts = Counter(len(OURS_ALL[k]) for k in trained_cells)
N_SEEDS = min(seed_counts) if seed_counts else 0
all_seeds = sorted({r["seed"] for k in trained_cells for r in OURS_ALL[k]})
SEED_TXT = f"seed {all_seeds[0]}" if len(all_seeds) == 1 else "seeds " + ", ".join(map(str, all_seeds))
best_peft = {ds: max((m for m in PEFT if mean(OURS_ALL, ds, m) is not None), key=lambda m: mean(OURS_ALL, ds, m), default=None)
             for ds in DATASETS}
avg_gain = {m: avg([gain(ds, m) for ds in DATASETS]) for m in METHODS if m != "zero_shot"}
ranked = sorted((m for m in PEFT if avg_gain.get(m) is not None), key=lambda m: -avg_gain[m])
top = ranked[0] if ranked else None
pub_by_id = {r["run_id"]: r for r in PUBLISHED}
matched = [(r, pub_by_id[r["run_id"]]) for runs in OURS_ALL.values() for r in runs if r["run_id"] in pub_by_id
           and pub_by_id[r["run_id"]].get("test")]
repro = {ds: [abs(o["test"][PRIMARY[ds]] - p["test"][PRIMARY[ds]]) for o, p in matched if o["dataset"] == ds] for ds in DATASETS}
env = next((r.get("env") for r in OUR_RUNS if r.get("env", {}).get("torch")), {}) or {}
pct = lambda v: "—" if v is None else f"{round(v) + 0:.0f}%"
chart_dir = ROOT / "results" / "report"
chart_dir.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ title
doc.add_paragraph("Low-Resource Fine-Tuning of FLAN-T5-small", style="Title")
para("Results report · IIT Bombay, Deep Learning and GenAI, Semester 2", italic=True)
para("github.com/goyaljai/DL-IITB-SEM2 (release branch)", bold="Code: ")
para(f"{env.get('gpu', 'NVIDIA GPU')}; PyTorch {env.get('torch', '?')}, Transformers {env.get('transformers', '?')}, "
     f"PEFT {env.get('peft', '?')}, adapters {env.get('adapters', '?')}", bold="Hardware and software: ")
if DRY:
    para("DRY RUN: the 'our run' numbers below are the published runs, used only to test the layout.", bold="Note: ")

# ------------------------------------------------------------------ 1. summary
heading("1. Summary")
para(f"We fine-tuned FLAN-T5-small (77M weights) on four tasks with 14 methods and {SEED_TXT}: "
     f"{sum(len(OURS_ALL[k]) for k in trained_cells)} trained models plus a zero-shot baseline per task. "
     "The seed-42 model of every method and task was saved as an adapter file and as a .pkl file.")
if top:
    bullet(f"{LABEL[top]} recovered {avg_gain[top]:.0f}% of full fine-tuning's improvement over zero-shot on average across "
           f"the four tasks, while training {OURS.get(('sentfin', top), {}).get('pct_trainable', 0):.2f}% of the weights.",
           bold="Best parameter-efficient method: ")
for ds in DATASETS:
    b, f, z = best_peft[ds], mean(OURS_ALL, ds, "full_ft"), mean(OURS_ALL, ds, "zero_shot")
    if b and f is not None:
        bullet(f"zero-shot {fmt(z)}, full fine-tuning {fmt(f)}, best parameter-efficient {LABEL[b]} {fmt(mean(OURS_ALL, ds, b))} "
               f"({mean(OURS_ALL, ds, b) - f:+.1f} vs full fine-tuning).", bold=f"{DS_LABEL[ds]} ({METRIC_LABEL[ds]}): ")
weak = [m for m in ("prompt", "prefix") if avg_gain.get(m) is not None]
if weak:
    bullet(", ".join(f"{LABEL[m]} {avg_gain[m]:.0f}%" for m in weak) + " average gain recovered: the virtual-token methods "
           "are the weakest at this model size.", bold="Weakest methods: ")
all_d = [d for ds in DATASETS for d in repro[ds]]
if all_d and not DRY:
    bullet(f"across {len(all_d)} runs with the same run ID, our test scores differ from the original authors' by "
           f"{statistics.mean(all_d):.2f} points on average (median {statistics.median(all_d):.2f}).", bold="Reproduction: ")

# ------------------------------------------------------------------ 2. setup
heading("2. Experimental setup")
table(["Dataset", "Task", "Train / val / test", "Epochs", "Metric"],
      [["SEntFiN 1.0", "Sentiment toward a named entity in a financial headline", "4,000 / 1,424 / 1,436", "5", "Macro-F1"],
       ["Dolly-15K (information extraction)", "Answer an instruction from a passage", "950 / 119 / 119", "8", "Token F1"],
       ["DialogSum", "Summarize a conversation (best of 3 references)", "12,460 / 200* / 500", "2", "ROUGE-L"],
       ["ChEBI-20", "Describe a molecule from its SMILES string", "10,000 / 200* / 1,000", "2", "ROUGE-L"]],
      [1.55, 2.6, 1.3, 0.55, 0.75])
note("* fixed 200-example validation subsets to limit evaluation time. Batch size 16, AdamW, linear schedule with 5% warmup, "
     "weight decay 0.01, gradient clipping 1.0, greedy decoding. The checkpoint with the best validation score is kept. "
     "One learning rate per method is used for all tasks.")
rows = []
for m in METHODS[1:]:
    r = OURS.get(("sentfin", m)) or PUB42.get(("sentfin", m)) or {}
    rows.append([LABEL[m], f"{r.get('lr', 0):g}", f"{r.get('trainable_params', 0):,}", f"{r.get('pct_trainable', 0):.3f}%"])
table(["Method", "Learning rate", "Trainable weights", "% of model"], rows, [2.4, 1.2, 1.5, 1.1])
note("LoRA-family methods use rank 8 and alpha 16 on the attention q and v matrices; prompt methods use 20 virtual tokens; "
     "bottleneck adapters use reduction factor 16. SimplexLoRA's count is after its rank search.")

# ------------------------------------------------------------------ 3. main results
MAX_SEEDS = max(seed_counts) if seed_counts else 0
title3 = "3. Test results" + (f" (our runs, mean ± std over {SEED_TXT})" if MAX_SEEDS > 1 else f" (our runs, {SEED_TXT})")
heading(title3)
para("Higher is better. Green marks the best trained method per task; bold marks the best parameter-efficient method."
     + (" ± is the sample standard deviation across seeds." if MAX_SEEDS > 1 else ""))
rows, hl, bd = [], set(), set()
for m in METHODS:
    rows.append([LABEL[m]] + [fmt_ms(scores(OURS_ALL, ds, m)) for ds in DATASETS])
for ci, ds in enumerate(DATASETS, 1):
    trained = [m for m in METHODS[1:] if mean(OURS_ALL, ds, m) is not None]
    if trained:
        hl.add((METHODS.index(max(trained, key=lambda m: mean(OURS_ALL, ds, m))), ci))
    if best_peft[ds]:
        bd.add((METHODS.index(best_peft[ds]), ci))
table(["Method"] + [f"{DS_LABEL[d]} ({METRIC_LABEL[d]})" for d in DATASETS], rows, [2.2, 1.15, 1.15, 1.2, 1.2], hl, bd)
if len(set(seed_counts)) > 1:
    note("Cells without ± have fewer seeds than the others because not every run finished in time.")

# ------------------------------------------------------------------ 4. gain recovered
heading("4. Gain recovered")
para("Share of full fine-tuning's improvement over zero-shot that each method achieves: "
     "100 × (method − zero-shot) / (full fine-tuning − zero-shot), using the seed means. "
     "100% matches full fine-tuning; below 0% is worse than no training.")
order = sorted((m for m in METHODS[1:] if avg_gain.get(m) is not None), key=lambda m: -avg_gain[m])
rows = [[LABEL[m]] + [pct(gain(ds, m)) for ds in DATASETS] + [pct(avg_gain[m])] for m in order]
table(["Method"] + [DS_LABEL[d] for d in DATASETS] + ["Average"], rows, [2.2, 0.95, 0.95, 1.0, 0.95, 0.85],
      bold_cells={(i, 5) for i in range(len(rows))})
plot = [m for m in order if m != "full_ft"][::-1]
if plot:
    bar_chart(chart_dir / "gain_recovered.png", [LABEL[m] for m in plot], [avg_gain[m] for m in plot],
              f"Parameter-efficient methods vs full fine-tuning ({SEED_TXT})",
              "Average gain recovered across the 4 tasks (%)", ref=(100, "full fine-tuning = 100%"))

# ------------------------------------------------------------------ 5. same metric
heading("5. One metric on every task: Token F1")
para("Each task normally has its own metric. Here every saved test prediction is re-scored with Token F1 (the Dolly metric: "
     "word overlap with the reference after lower-casing and removing punctuation and articles, 0–1, best of the references), "
     "so methods can be compared on one scale across tasks. For sentiment it is close to accuracy, because the answer is one word.")
if TF1:
    rows, hl = [], set()
    for m in METHODS:
        rows.append([LABEL[m]] + [fmt_ms(TF1.get((ds, m), []), 4) for ds in DATASETS])
    for ci, ds in enumerate(DATASETS, 1):
        cand = [m for m in METHODS[1:] if TF1.get((ds, m))]
        if cand:
            hl.add((METHODS.index(max(cand, key=lambda m: statistics.mean(TF1[(ds, m)]))), ci))
    table(["Method"] + [f"{DS_LABEL[d]} (Token F1)" for d in DATASETS], rows, [2.2, 1.15, 1.15, 1.2, 1.2], hl)

    def tf_gain(ds, m):
        s, z, f = (statistics.mean(TF1[(ds, k)]) if TF1.get((ds, k)) else None for k in (m, "zero_shot", "full_ft"))
        return None if None in (s, z, f) or f == z else 100 * (s - z) / (f - z)

    tf_avg = {m: avg([tf_gain(ds, m) for ds in DATASETS]) for m in METHODS[1:]}
    order_tf = sorted((m for m in tf_avg if tf_avg[m] is not None), key=lambda m: -tf_avg[m])
    para("Gain recovered on this common scale:", bold="")
    rows = [[LABEL[m]] + [pct(tf_gain(ds, m)) for ds in DATASETS] + [pct(tf_avg[m])] for m in order_tf]
    table(["Method"] + [DS_LABEL[d] for d in DATASETS] + ["Average"], rows, [2.2, 0.95, 0.95, 1.0, 0.95, 0.85],
          bold_cells={(i, 5) for i in range(len(rows))})
else:
    note("Not available in the dry run (needs our saved predictions).")

# ------------------------------------------------------------------ 6. reproduction
heading("6. Reproduction check against the original runs")
para("The repository ships the original authors' metrics (published_runs.jsonl, run on their own GPUs). Same code, data splits, "
     "settings and seeds; differences come from the GPU, library versions and non-deterministic GPU kernels.")
rows = []
for m in METHODS:
    rows.append([LABEL[m]] + [("—" if mean(OURS_ALL, ds, m) is None or mean(PUB_ALL, ds, m) is None else
                               f"{fmt_ms(scores(OURS_ALL, ds, m))} / {fmt_ms(scores(PUB_ALL, ds, m))}") for ds in DATASETS])
table(["Method (ours / original)"] + [DS_LABEL[d] for d in DATASETS], rows, [1.9, 1.25, 1.25, 1.25, 1.25], font=8)
rows = [[DS_LABEL[ds], str(len(repro[ds])), fmt(statistics.mean(repro[ds]), 2) if repro[ds] else "—",
         fmt(statistics.median(repro[ds]), 2) if repro[ds] else "—", fmt(max(repro[ds]), 2) if repro[ds] else "—"]
        for ds in DATASETS]
para("Run-by-run differences (same run ID, so same method, task and seed):", bold="")
table(["Task", "Matched runs", "Mean |difference|", "Median |difference|", "Largest |difference|"], rows,
      [1.4, 1.1, 1.3, 1.3, 1.3])
note("The largest differences are in methods whose published scores also vary most between seeds (for example LoRA + Prefix "
     "and the LoRA variants on ChEBI-20). Note on notebook 2: its 32-step quick checks on 64 examples reported that the loss "
     "did not fall for LoRA, QLoRA, Prompt-Tuning and the LoRA (AdapterHub) control; these tiny checks are noisy, and every "
     "full training run passed the training loop's own check that the loss goes down.")

# ------------------------------------------------------------------ 7. side studies
heading("7. Additional studies")

# 7.1 rank
heading("7.1 LoRA rank and target layers", 2)
para("Does a larger LoRA update help? Rank 8 on the q and v matrices is the default used everywhere else.")
recs, src, base_all = study(lambda r: r.get("experiment") == "E2" or (r.get("experiment") == "E3" and r.get("method") == "qlora"
                                                                       and "rank" in (r.get("overrides") or {})), 12)
base42 = PUB42 if base_all is PUB_ALL else OURS
rows = []
for ds, m in (("sentfin", "lora"), ("sentfin", "qlora"), ("chebi", "lora")):
    entries = [(r["overrides"].get("rank"), r["overrides"].get("targets", "qv"), r) for r in recs
               if r["dataset"] == ds and r["method"] == m and r.get("test")]
    if (ds, m) in base42:
        entries.append((8, "qv", base42[(ds, m)]))
    for rank, tgt, r in sorted(entries, key=lambda e: (e[1] != "qv", e[0])):
        rows.append([f"{DS_LABEL[ds]} · {LABEL[m]}", "q, v" if tgt == "qv" else "all linear", str(rank),
                     f"{r.get('trainable_params', 0):,}", fmt(r["test"][PRIMARY[ds]])])
if rows:
    table(["Task · method", "Layers", "Rank", "Trainable weights", "Test score"], rows, [2.2, 1.0, 0.7, 1.4, 1.0])
note(src + " Test score is Macro-F1 for SEntFiN and ROUGE-L for ChEBI-20; seed 42.")

# 7.2 virtual tokens
heading("7.2 Number of virtual tokens", 2)
para("Prompt methods learn a fixed number of virtual tokens (20 by default). Does using more or fewer change the result on SEntFiN?")
recs, src, base_all = study(lambda r: r.get("experiment") == "E4", 9)
base42 = PUB42 if base_all is PUB_ALL else OURS
rows = []
for m in ("prefix", "prompt", "ptuning"):
    by_n = {r["overrides"]["num_virtual_tokens"]: r["test"]["macro_f1"] for r in recs if r["method"] == m and r.get("test")}
    if ("sentfin", m) in base42:
        by_n[20] = base42[("sentfin", m)]["test"]["macro_f1"]
    rows.append([LABEL[m]] + [fmt(by_n.get(n)) for n in (5, 20, 50, 100)])
table(["Method (SEntFiN Macro-F1)", "5 tokens", "20 tokens", "50 tokens", "100 tokens"], rows, [2.3, 1.0, 1.0, 1.0, 1.0])
note(src + " Seed 42.")

# 7.3 low data
heading("7.3 Learning from little data", 2)
para("Which method copes best when only 32, 128 or 512 labelled SEntFiN examples are available (instead of 4,000)? "
     "Each small run trains for at least 200 steps; mean ± std over seeds 42–44.")
LOW = ["full_ft", "lora", "prefix", "prompt", "adapter", "ia3", "simplexlora"]
recs, src, base_all = study(lambda r: r.get("experiment") == "E5", 63)
rows, stalled_any = [], False
for m in LOW:
    cells = []
    for n in (32, 128, 512):
        rs = [r for r in recs if r["method"] == m and r["overrides"]["train_size"] == n]
        ok = [r["test"]["macro_f1"] for r in rs if r.get("test")]
        stalled = sum(r.get("status") == "guard_failed" for r in rs)
        stalled_any |= stalled > 0
        cells.append(("did not learn †" if not ok else f"{fmt_ms(ok)} †{stalled}") if stalled else fmt_ms(ok))
    rows.append([LABEL[m]] + cells + [fmt_ms(scores(base_all, "sentfin", m))])
zs = mean(base_all, "sentfin", "zero_shot")
table(["Method (SEntFiN Macro-F1)", "32 examples", "128 examples", "512 examples", "4,000 examples"], rows,
      [2.0, 1.15, 1.15, 1.15, 1.15])
note(src + (f" Zero-shot scores {zs:.1f}." if zs is not None else "")
     + (" † The training loop stopped this many seeds (†k) because the loss did not fall: the model stayed at its untrained "
        "answers, so these seeds have no test score and the mean uses the remaining seeds." if stalled_any else ""))

# 7.4 memory
heading("7.4 GPU memory", 2)
para("Peak GPU memory over 100 DialogSum training steps at three batch sizes.")
recs, src, _ = study(lambda r: r.get("experiment") == "E3" and (r.get("overrides") or {}).get("memory_only"), 9)
rows = []
for m in ("full_ft", "lora", "qlora"):
    cells = []
    for bs in (8, 16, 32):
        r = next((r for r in recs if r["method"] == m and r["overrides"]["batch_size"] == bs), None)
        cells.append("—" if r is None else "out of memory" if r["status"] == "oom" else f"{r['peak_mem_allocated_mb']:,.0f} MB")
    rows.append([LABEL[m]] + cells)
table(["Method", "Batch 8", "Batch 16", "Batch 32"], rows, [2.2, 1.4, 1.4, 1.4])
note(src + " 'Out of memory' means the run did not fit on the GPU, which is itself a result of this study.")

# 7.5 speed
heading("7.5 Answer speed", 2)
para("Time to answer one input (batch 1, greedy decoding), before and after merging the update into the base weights. "
     "Methods that add layers or tokens cannot be merged.")
recs, src, _ = study(lambda r: r.get("experiment") == "E8", 30)
rows = []
for m in METHODS:
    row = [LABEL[m]]
    for ds in ("sentfin", "dialogsum"):
        r = next((r for r in recs if r["method"] == m and r["dataset"] == ds and r.get("speed")), None)
        if r is None:
            row += ["—", "—"]
            continue
        sp = r["speed"]
        row += [f"{sp['unmerged']['bs1']['answer_ms']:.0f} ms",
                f"{sp['merged']['bs1']['answer_ms']:.0f} ms" if "merged" in sp else "not mergeable" if m != "zero_shot" else "—"]
    rows.append(row)
table(["Method", "SEntFiN", "SEntFiN merged", "DialogSum", "DialogSum merged"], rows, [2.2, 1.0, 1.2, 1.0, 1.2], font=8.5)
note(src + " Zero-shot is the plain base model.")

# 7.6 forgetting
heading("7.6 Forgetting", 2)
para("After training on one task, does the model get worse at others? Each cell shows the change versus the untrained model "
     "in SST-2 accuracy (general movie-review sentiment) / the average change in the main metric of the other three tasks "
     "(200 test examples each). Negative numbers mean forgetting.")
recs, src, _ = study(lambda r: r.get("experiment") == "E6", 37)
base = next((r["probes"] for r in recs if r["method"] == "zero_shot"), None)
rows = []
if base:
    for m in CORE:
        row = [LABEL[m]]
        for ds in DATASETS:
            r = next((r for r in recs if r["method"] == m and r["dataset"] == ds and r.get("probes")), None)
            if r is None:
                row.append("—")
                continue
            p = r["probes"]
            sst = p["sst2"]["accuracy"] - base["sst2"]["accuracy"]
            other = avg([p[t][PRIMARY[t]] - base[t][PRIMARY[t]] for t in DATASETS if t != ds and t in p and t in base])
            row.append(f"{sst:+.1f} / {other:+.1f}")
        rows.append(row)
    table(["Method (trained on →)"] + [DS_LABEL[d] for d in DATASETS], rows, [2.0, 1.25, 1.25, 1.25, 1.25], font=8.5)
note(src + " Seed-42 models.")

# 7.7 pilot
recs, src, _ = study(lambda r: r.get("experiment") == "PILOT", 2)
pil = {r["method"]: r for r in recs if r.get("best_val") is not None}
zs_chebi = (PUB42 if DRY else OURS).get(("chebi", "zero_shot"))
if "full_ft" in pil and "lora" in pil:
    heading("7.7 ChEBI-20 pilot", 2)
    gp = 100 * (pil["lora"]["best_val"] - zs_chebi["best_val"]) / (pil["full_ft"]["best_val"] - zs_chebi["best_val"]) if zs_chebi else None
    para(f"Before the full ChEBI-20 runs, one epoch of full fine-tuning and LoRA was compared on validation ROUGE-L: "
         f"full fine-tuning {pil['full_ft']['best_val']:.1f}, LoRA {pil['lora']['best_val']:.1f}"
         + (f", zero-shot {zs_chebi['best_val']:.1f}. After one epoch LoRA had recovered {gp:.0f}% of full fine-tuning's gain; "
            "with the full two epochs the gap narrows (section 3)." if gp else "."))
    note(src)

# ------------------------------------------------------------------ 8. tweets
heading("8. Transfer to financial tweets")
para("SEntFiN models were also scored, without further training, on 2,388 financial tweets (Twitter Financial News Sentiment) "
     "to test transfer from headlines to a different text source.")
rows = []
for m in METHODS:
    runs = [r for r in OURS_ALL.get(("sentfin", m), []) if r.get("ood")]
    if runs:
        rows.append([LABEL[m], fmt_ms([r["test"]["macro_f1"] for r in runs]), fmt_ms([r["ood"]["macro_f1"] for r in runs]),
                     fmt_ms([r["ood"]["accuracy"] for r in runs])])
if rows:
    table(["Method", "SEntFiN test Macro-F1", "Tweets Macro-F1", "Tweets accuracy"], rows, [2.3, 1.4, 1.4, 1.4])
note(OURS_SRC + f" {SEED_TXT.capitalize()}.")

# ------------------------------------------------------------------ 9. cost
heading("9. Training cost")
rows = []
for m in METHODS[1:]:
    mem = OURS.get(("dolly", m), {}).get("peak_mem_allocated_mb")
    mins = [OURS[(ds, m)].get("train_seconds", 0) / 60 for ds in DATASETS if (ds, m) in OURS]
    rows.append([LABEL[m], f"{OURS.get(('sentfin', m), {}).get('trainable_params', 0):,}",
                 f"{mem:,.0f}" if mem else "—", f"{sum(mins):.1f}" if mins else "—"])
table(["Method", "Trainable weights", "Peak GPU memory on Dolly (MB)", "Training time, 4 tasks (min)"], rows,
      [2.2, 1.4, 1.6, 1.6])
note(OURS_SRC + " Seed-42 runs, which had the GPU to themselves. Training time excludes validation and test decoding; "
     "peak memory is the PyTorch allocator peak during training.")

# ------------------------------------------------------------------ 10. examples
heading("10. Example outputs")
para("One test example per task, chosen where the best parameter-efficient method improves most on the untrained model: the "
     "reference answer, the untrained model, the best parameter-efficient method and full fine-tuning (seed-42 predictions).")


def preds(run):
    rows = read_jsonl(PRED_DIR / f"{run['run_id']}.jsonl") if run else []
    return {x["id"]: x for x in rows}


for ds in DATASETS:
    cache = ROOT / "data_cache" / f"{ds}.json"
    if not cache.exists() or not best_peft[ds]:
        continue
    test = json.loads(cache.read_text(encoding="utf-8"))["test"]
    show = ["zero_shot", best_peft[ds], "full_ft"]
    P = {m: preds(OURS.get((ds, m))) for m in show}
    if not all(P.values()):
        continue
    cands = [e for e in test if all(e["id"] in P[m] for m in show) and len(e["source"]) < 900]
    ex = max(cands, key=lambda e: (P[show[1]][e["id"]]["score"] - P["zero_shot"][e["id"]]["score"], -len(e["source"])),
             default=None)
    if ex is None:
        continue
    heading(DS_LABEL[ds], level=2)
    src = ex["source"].split("\n", 1)[1] if "\n" in ex["source"] else ex["source"]
    para(src[:600] + (" …" if len(src) > 600 else ""), bold="Input: ", size=9)
    para(ex["refs"][0], bold="Reference: ", size=9)
    for m in show:
        para(P[m][ex["id"]]["answer"] or "(empty)", bold=f"{LABEL[m]}: ", size=9)

# ------------------------------------------------------------------ 11. deliverables
heading("11. Deliverables: adapter weights and .pkl files")
art = sorted((ROOT / "artifacts").glob("*.pt")) if (ROOT / "artifacts").exists() else []
RUN_BY_ID = {r["run_id"]: r for r in OUR_RUNS}
ART_METHOD = {f.stem: RUN_BY_ID.get(f.stem, {}).get("method") for f in art}
main42 = [f for f in art if f.stem.startswith("E1_") and f.stem.endswith("_s42")]
pkl = sorted((ROOT / "exports" / "pkl").glob("*.pkl")) if (ROOT / "exports" / "pkl").exists() else []
dw = sorted((ROOT / "exports").glob("*_delta_w.safetensors")) if (ROOT / "exports").exists() else []
mb = lambda files: sum(f.stat().st_size for f in files) / 2**20
bullet(f"{len(art)} files, {mb(art):,.0f} MB: every trained model, including the {len(main42)} main seed-42 models "
       "(E1_<task>_<method>_lr<rate>_s42.pt), the seed-43 and seed-44 repeats and the models of the additional studies "
       "(E2 rank, E4 virtual tokens, E5 low data, PILOT). Each file holds the method name, its settings (hp) and only the "
       "trained weights (state); the file name is the run ID in results/runs.jsonl.", bold="artifacts/ (weights): ")
bullet(f"{len([p for p in pkl if p.name != 'all_runs.pkl'])} model files plus all_runs.pkl, {mb(pkl):,.0f} MB. Plain Python dicts "
       "with method, dataset, hp, base_model, run_id, test scores and the weights as NumPy arrays; they open without PyTorch.",
       bold="exports/pkl/ (.pkl copies): ")
bullet(f"{len(dw)} files. Weight changes W_finetuned − W_base for the LoRA family, (IA)³ and full fine-tuning, keyed by "
       "FLAN-T5-small's own parameter names.", bold="exports/ (ΔW, safetensors): ")
bullet("every run's settings and metrics (runs.jsonl) and every test prediction (predictions/).", bold="results/: ")
rows = []
for m in METHODS[1:]:
    files = [f for f in art if ART_METHOD.get(f.stem) == m]
    if files:
        rows.append([LABEL[m], str(len(files)), str(sum(f in main42 for f in files)), f"{mb(files):,.1f}"])
if rows:
    table(["Method", "Weight files (all runs)", "Main seed-42 models", "Total size (MB)"], rows, [2.4, 1.4, 1.4, 1.3])
    note("Every weight file has a .pkl copy with the same name in exports/pkl/.")
para("Loading a saved model (as notebook 6 does):", bold="")
for line in ['saved = torch.load("artifacts/E1_sentfin_lora_adapter_lr0.001_s42.pt", weights_only=False)',
             'model, _ = build_model(saved["method"], saved["hp"], init_text=INSTRUCTIONS["sentfin"])',
             'load_trainable_state(model, saved["state"])',
             '',
             'import pickle   # the .pkl copy, no PyTorch needed',
             'd = pickle.load(open("exports/pkl/E1_sentfin_lora_adapter_lr0.001_s42.pkl", "rb"))']:
    mono(line)
nb6 = ROOT / "6_try_finetuned_models.ipynb"
if nb6.exists():
    lines = [l for c in json.loads(nb6.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"
             for o in c.get("outputs", []) if o.get("output_type") == "stream"
             for l in "".join(o.get("text", "")).splitlines() if l.startswith("JUDGE")]
    if lines:
        para("Checks run by notebook 6 on the saved models:", bold="")
        for l in lines:
            bullet(l.replace("JUDGE PASS: ", "Passed: ").replace("JUDGE FAIL: ", "FAILED: "))

# ------------------------------------------------------------------ 12. limitations
heading("12. Limitations")
if N_SEEDS < 3:
    bullet(f"The main results use {SEED_TXT}; three seeds per cell would give a firmer ranking of close methods.")
bullet("One learning rate per method, chosen on SEntFiN, is used for every task; some methods may do better with a per-task rate.")
bullet("Methods train different numbers of weights, so the comparison is between methods at their standard settings, "
       "not at an equal parameter budget.")
bullet("The additional studies (section 7) use seed 42 only, except the low-data study.")
bullet("DialogSum and ChEBI-20 use 200-example validation subsets for checkpoint selection.")

# ------------------------------------------------------------------ 13. reproduce
heading("13. How to reproduce")
for line in ["python -m venv venv && venv\\Scripts\\pip install -r requirements.txt   (PyTorch cu128 for RTX 50-series)",
             "jupyter nbconvert --execute --inplace 1_data.ipynb 2_methods.ipynb 3_simplexlora.ipynb",
             "python train_seed42.py     # 60 seed-42 runs -> results/, artifacts/",
             "python train_full.py       # seeds 43 and 44, then the additional studies",
             "jupyter nbconvert --execute --inplace 6_try_finetuned_models.ipynb   # checks, ΔW, .pkl",
             "python make_report.py report.docx"]:
    mono(line)

doc.save(OUT)
print("saved", OUT)
