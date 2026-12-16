#!/usr/bin/env python3
"""Shareable F1-based score table (v4: Sentiment = SEntFiN). Same layout as mk.py, but every number is read from
notebook 5's tables (main_<dataset>.csv). usage: python3 mk_v4.py TABLES_DIR  -> peft_f1_scores_v4.html / .png"""
import csv, sys, subprocess, os
T = sys.argv[1] if len(sys.argv) > 1 else "/workspace/nb5run/results_v4/tables"
OUT = os.path.dirname(os.path.abspath(__file__))
DS = ["sentfin", "dolly", "dialogsum", "chebi"]
ORDER = [("zero_shot", "Zero-shot (no training)"), ("full_ft", "Full fine-tuning"), ("adapter", "Bottleneck adapter"),
         ("lora_adapter", "LoRA + Adapter"), ("simplexlora", "SimplexLoRA"), ("ia3", "(IA)³"), ("qlora", "QLoRA"),
         ("dora", "DoRA"), ("lora", "LoRA"), ("lora_ah", "LoRA (AdapterHub control)"), ("ptuning", "P-Tuning"),
         ("prefix", "Prefix-Tuning"), ("lora_prefix", "LoRA + Prefix"), ("prefix_ah", "Prefix (AdapterHub control)"),
         ("prompt", "Prompt-Tuning")]
tab = {d: {r["key"]: r for r in csv.DictReader(open(f"{T}/main_{d}.csv"))} for d in DS}
best = {d: max((k for k in tab[d] if k != "zero_shot"), key=lambda k: float(tab[d][k]["score"])) for d in DS}
problems = []
def cell(d, k):
    r = tab[d].get(k)
    if r is None:
        problems.append((d, k, "missing")); return '<td class="muted">missing</td>'
    s = float(r["score"])
    if k == "zero_shot":
        return f"<td>{s:.2f}</td>"
    if int(float(r["seeds"])) != 3:
        problems.append((d, k, f"{r['seeds']} seeds"))
    txt = f"{s:.2f} ± {float(r['std']):.2f}" if r["std"] else f"{s:.2f} (1 seed)"
    return f'<td class="best">{txt}</td>' if best[d] == k else f"<td>{txt}</td>"
trs = "".join("<tr" + (' class="zs"' if k == "zero_shot" else "") + ">" + f"<th>{name}</th>" + "".join(cell(d, k) for d in DS) + "</tr>"
              for k, name in ORDER)
hdr = ["Method", "Sentiment (SEntFiN)<br><small>Macro-F1</small>", "Extraction (Dolly)<br><small>Token F1</small>",
       "Summaries (DialogSum)<br><small>ROUGE-L F1</small>", "Molecules (ChEBI-20)<br><small>ROUGE-L F1</small>"]
html = f"""<!doctype html><html><head><meta charset="utf-8"><title>PEFT results: F1-based test scores</title><style>
body{{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;background:#fff;color:#1f2937;margin:0;padding:32px}}
.wrap{{display:inline-block}}
h1{{font-size:22px;margin:0 0 4px}} p.sub{{margin:0 0 16px;color:#6b7280;font-size:14px}}
table{{border-collapse:collapse;font-size:14px}} th,td{{padding:8px 14px;border-bottom:1px solid #e5e7eb;text-align:center;white-space:nowrap}}
thead th{{background:#1e3a8a;color:#fff;font-weight:600}} thead small{{font-weight:400;opacity:.85}}
tbody th{{text-align:left;font-weight:600}} tbody tr:nth-child(even){{background:#f8fafc}}
tr.zs{{color:#6b7280;font-style:italic}} td.best{{background:#dcfce7;font-weight:700;color:#166534}} td.muted{{color:#9ca3af}}
.foot{{margin-top:12px;font-size:12px;color:#6b7280;max-width:900px}}
</style></head><body><div class="wrap"><h1>Fine-tuning methods on FLAN-T5-small: F1-based test scores</h1>
<p class="sub">Mean ± std over 3 seeds (42, 43, 44), 0–100 scale, higher is better. Green = best trained method per dataset.</p>
<table><thead><tr>{''.join(f'<th>{h}</th>' for h in hdr)}</tr></thead><tbody>{trs}</tbody></table>
<div class="foot">Macro-F1 averages per-label F1 (SEntFiN 1.0: sentiment toward a named entity in a financial news headline; 1,436 test pairs). Token F1 measures word overlap with the reference. ROUGE-L F1 measures the longest shared word sequence. Every method was run with 3 seeds on every dataset.</div></div></body></html>"""
open(f"{OUT}/peft_f1_scores_v4.html", "w").write(html)
subprocess.run(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                "--window-size=1180,860", f"--screenshot={OUT}/raw_v4.png", f"file://{OUT}/peft_f1_scores_v4.html"],
               check=True, capture_output=True, timeout=120)
from PIL import Image, ImageChops
im = Image.open(f"{OUT}/raw_v4.png").convert("RGB")
bbox = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
pad = 48
im.crop((max(0, bbox[0] - pad), max(0, bbox[1] - pad), min(im.width, bbox[2] + pad), min(im.height, bbox[3] + pad))).save(f"{OUT}/peft_f1_scores_v4.png")
print("best:", best, "problems:", problems)
