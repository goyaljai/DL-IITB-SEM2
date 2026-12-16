#!/usr/bin/env python3
"""Common metric on every dataset (Token F1 from saved predictions) + gain recovered %, same style as mk.py.
usage: python3 mk_common_v4.py TABLES_DIR [SLIDE_PNG]  -> peft_common_metric_v4.html/.png (+ optional slide image)"""
import csv, sys, subprocess, os, math
T = sys.argv[1]; SLIDE = sys.argv[2] if len(sys.argv) > 2 else None
OUT = os.path.dirname(os.path.abspath(__file__))
DS = ["sentfin", "dolly", "dialogsum", "chebi"]
HD = ["Sentiment (SEntFiN)", "Extraction (Dolly)", "Summaries (DialogSum)", "Molecules (ChEBI-20)"]
NAME = {"zero_shot": "Zero-shot (no training)", "full_ft": "Full fine-tuning", "adapter": "Bottleneck adapter", "lora_adapter": "LoRA + Adapter",
        "simplexlora": "SimplexLoRA", "ia3": "(IA)³", "qlora": "QLoRA", "dora": "DoRA", "lora": "LoRA", "lora_ah": "LoRA (AdapterHub control)",
        "ptuning": "P-Tuning", "prefix": "Prefix-Tuning", "lora_prefix": "LoRA + Prefix", "prefix_ah": "Prefix (AdapterHub control)", "prompt": "Prompt-Tuning"}
tf = {r["key"]: r for r in csv.DictReader(open(f"{T}/common_token_f1.csv"))}
gr = {r["key"]: r for r in csv.DictReader(open(f"{T}/common_gain_recovered.csv"))}
order = ["zero_shot"] + sorted([k for k in tf if k != "zero_shot"], key=lambda k: -float(gr[k]["average"]))
best = {d: max((k for k in tf if k != "zero_shot"), key=lambda k: float(tf[k][f"{d}_mean"])) for d in DS}
bestg = {c: max(gr, key=lambda k: float(gr[k][c]) if k != "full_ft" else -1e9) for c in DS + ["average"]}
bad = [(k, d) for k in tf for d in DS if k != "zero_shot" and int(float(tf[k][f"{d}_seeds"])) != 3]
def tcell(k, d):
    m, s = float(tf[k][f"{d}_mean"]), tf[k][f"{d}_std"]
    txt = f"{m:.2f}" if k == "zero_shot" or s in ("", "nan") else f"{m:.2f} ± {float(s):.2f}"
    return f'<td class="best">{txt}</td>' if best[d] == k else f"<td>{txt}</td>"
def gcell(k, c):
    v = float(gr[k][c]); txt = f"{v:.0f}%"
    cls = "best" if bestg[c] == k else ("neg" if v < 0 else "")
    return f'<td class="{cls}">{txt}</td>' if cls else f"<td>{txt}</td>"
STYLE = """body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;background:#fff;color:#1f2937;margin:0;padding:32px}
.wrap{display:inline-block} h1{font-size:22px;margin:0 0 4px} h2{font-size:17px;margin:26px 0 6px} p.sub{margin:0 0 14px;color:#6b7280;font-size:14px}
table{border-collapse:collapse;font-size:14px} th,td{padding:7px 14px;border-bottom:1px solid #e5e7eb;text-align:center;white-space:nowrap}
thead th{background:#1e3a8a;color:#fff;font-weight:600} thead small{font-weight:400;opacity:.85}
tbody th{text-align:left;font-weight:600} tbody tr:nth-child(even){background:#f8fafc}
tr.zs{color:#6b7280;font-style:italic} td.best{background:#dcfce7;font-weight:700;color:#166534} td.neg{color:#b91c1c}
.foot{margin-top:12px;font-size:12px;color:#6b7280;max-width:980px}"""
t1 = "".join("<tr" + (' class="zs"' if k == "zero_shot" else "") + f"><th>{NAME[k]}</th>" + "".join(tcell(k, d) for d in DS) + "</tr>" for k in order)
t2 = "".join(f"<tr><th>{NAME[k]}</th>" + "".join(gcell(k, c) for c in DS + ["average"]) + "</tr>" for k in order if k != "zero_shot")
h1 = "".join(f"<th>{h}<br><small>Token F1</small></th>" for h in HD)
h2 = "".join(f"<th>{h}</th>" for h in HD) + "<th>Average<br><small>4 datasets</small></th>"
html = f"""<!doctype html><html><head><meta charset="utf-8"><title>PEFT results: same metric on every dataset</title><style>{STYLE}</style></head><body><div class="wrap">
<h1>Same metric on every dataset: Token F1</h1>
<p class="sub">FLAN-T5-small. Token F1 (the Dolly metric: word overlap with the reference answer, 0–100) recomputed from the saved test predictions; mean ± std over 3 seeds. Green = best per dataset.</p>
<table><thead><tr><th>Method</th>{h1}</tr></thead><tbody>{t1}</tbody></table>
<h2>Gain recovered: % of full fine-tuning's Token-F1 improvement over zero-shot</h2>
<table><thead><tr><th>Method</th>{h2}</tr></thead><tbody>{t2}</tbody></table>
<div class="foot">Rows sorted by average gain recovered. 100% = as good as full fine-tuning, 0% = no better than zero-shot, negative = worse than zero-shot (red). Token F1 on sentiment is close to accuracy (the answer is one word). The per-dataset metrics in the main table (Macro-F1, Token F1, ROUGE-L) are unchanged; this table only adds one common scale. No retraining.</div></div></body></html>"""
def shot(path_html, png, w, h, scale=2):
    raw = png + ".raw.png"
    subprocess.run(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", f"--force-device-scale-factor={scale}",
                    f"--window-size={w},{h}", f"--screenshot={raw}", f"file://{path_html}"], check=True, capture_output=True, timeout=120)
    from PIL import Image, ImageChops
    im = Image.open(raw).convert("RGB")
    bb = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox(); p = 40
    im.crop((max(0, bb[0] - p), max(0, bb[1] - p), min(im.width, bb[2] + p), min(im.height, bb[3] + p))).save(png); os.remove(raw)
open(f"{OUT}/peft_common_metric_v4.html", "w").write(html)
shot(f"{OUT}/peft_common_metric_v4.html", f"{OUT}/peft_common_metric_v4.png", 1180, 1500)
if SLIDE:   # compact one-table version for the deck: Token F1 per dataset + average gain recovered
    rows = "".join("<tr" + (' class="zs"' if k == "zero_shot" else "") + f"><th>{NAME[k]}</th>" + "".join(tcell(k, d) for d in DS) +
                   ("<td>–</td>" if k == "zero_shot" else gcell(k, "average")) + "</tr>" for k in order)
    sh = f"""<!doctype html><html><head><meta charset="utf-8"><style>{STYLE}
body{{padding:4px;background:#fff}} table{{font-size:15px}} th,td{{padding:4px 16px}} tbody tr:nth-child(even){{background:#F4F7F9}} tbody tr{{background:#fff}}
thead th{{background:#DDF3F7;color:#0F1B2D}}</style></head><body><table><thead><tr><th>Technique</th>{h1}<th>Average gain<br><small>% of full FT</small></th></tr></thead><tbody>{rows}</tbody></table></body></html>"""
    sp = SLIDE.replace(".png", ".html"); open(sp, "w").write(sh)
    shot(sp, SLIDE, 1200, 900)
print("best:", best, "seed problems:", bad)
