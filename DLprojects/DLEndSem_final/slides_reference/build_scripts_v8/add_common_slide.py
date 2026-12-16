#!/usr/bin/env python3
"""v8: add the slide "Same metric on every dataset" right after the scorecard (slide 22), built from a copy of the
quality-vs-cost slide (same kicker/title/caption styles), then renumber the page numbers.
usage: add_common_slide.py IN.pptx OUT.pptx SLIDE_PNG TABLES_DIR"""
import copy, csv, sys
from pptx import Presentation
from pptx.util import Inches
src, dst, png, T = sys.argv[1:5]
prs = Presentation(src)
tmpl = next(s for s in prs.slides if any(sh.name == "chart:final_tradeoff.png" for sh in s.shapes))
new = prs.slides.add_slide(tmpl.slide_layout)
for sh in list(new.shapes):
    sh._element.getparent().remove(sh._element)
for sh in tmpl.shapes:
    if sh.shape_type != 13:
        new.shapes._spTree.append(copy.deepcopy(sh._element))
gr = {r["key"]: r for r in csv.DictReader(open(f"{T}/common_gain_recovered.csv"))}
tf = {r["key"]: r for r in csv.DictReader(open(f"{T}/common_token_f1.csv"))}
peft = [k for k in gr if k != "full_ft"]
top = max(peft, key=lambda k: float(gr[k]["average"]))
NAME = {k: r["method"] for k, r in gr.items()}
def set_text(name, text):
    sh = next(s for s in new.shapes if s.name == name)
    p = sh.text_frame.paragraphs[0]
    for extra in sh.text_frame.paragraphs[1:]:
        extra._p.getparent().remove(extra._p)
    runs = p.runs
    runs[0].text = text
    for r in runs[1:]:
        r._r.getparent().remove(r._r)
set_text("Kicker", "COMPARISON · ONE COMMON METRIC · ALL 4 DATASETS")
set_text("Slide title", f"Same metric on every dataset: with Token F1 everywhere, {NAME[top]} keeps {float(gr[top]['average']):.0f}% of full fine-tuning's gain")
set_text("Figure citation", "How to read: every cell is Token F1 (word overlap with the reference answer, 0–100; the Extraction (Dolly) metric), recomputed from the saved test "
         "predictions; mean ± std over 3 seeds; green = best per dataset. Average gain = % of full fine-tuning's Token-F1 improvement over zero-shot, averaged over the 4 datasets. "
         "The main per-dataset metrics are unchanged.")
cap = next(s for s in new.shapes if s.name == "Figure citation")
cap.left, cap.top, cap.width = Inches(0.85), Inches(6.48), Inches(11.6)
pic = new.shapes.add_picture(png, Inches(0.85), Inches(1.9), width=Inches(11.6))
pic.name = "chart:common_metric.png"
if pic.top + pic.height > Inches(6.45):
    h = Inches(6.45) - pic.top; ratio = h / pic.height
    pic.height = int(h); pic.width = int(pic.width * ratio); pic.left = int(Inches(0.85) + (Inches(11.6) - pic.width) / 2)
new.notes_slide.notes_text_frame.text = ("Source: common_token_f1.csv and common_gain_recovered.csv (results_v4/tables), made by common_metric.py from the saved test "
    "predictions with the project's token_f1 (no retraining). Average gain per technique: " +
    "; ".join(f"{NAME[k]} {float(gr[k]['average']):.1f}%" for k in sorted(gr, key=lambda k: -float(gr[k]['average']))) + ".")
# move to position 23 (after the scorecard)
lst = prs.slides._sldIdLst; el = lst[-1]; lst.remove(el); lst.insert(22, el)
# renumber page numbers and section ranges
n = len(prs.slides)
for i, s in enumerate(prs.slides, 1):
    for sh in s.shapes:
        if sh.has_text_frame:
            if sh.name == "Slide number" and sh.text_frame.text.strip().isdigit():
                sh.text_frame.paragraphs[0].runs[0].text = str(i)
            for p in sh.text_frame.paragraphs:
                for r in p.runs:
                    if "Slides 21–43" in r.text: r.text = r.text.replace("Slides 21–43", f"Slides 21–{n}")
                    if "(slides 22–28)" in r.text: r.text = r.text.replace("(slides 22–28)", "(slides 22–29)")
prs.save(dst)
print("added common-metric slide at 23; slides:", n)
