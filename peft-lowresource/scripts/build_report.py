"""Build report/Project_Report.docx from report/REPORT.md (headings, lists, tables,
images, **bold**/*italic*/`code`, and $$display maths$$ rendered to PNG via matplotlib).

    python scripts/build_report.py
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "report" / "REPORT.md"
OUT = ROOT / "report" / "Project_Report.docx"
EQ_DIR = ROOT / "report" / "_eq"
EQ_DIR.mkdir(exist_ok=True)

SYM = {r"\alpha": "α", r"\omega": "ω", r"\Delta": "Δ", r"\lambda": "λ", r"\theta": "θ",
       r"\sigma": "σ", r"\cdot": "·", r"\ll": "≪", r"\le": "≤", r"\ge": "≥", r"\times": "×",
       r"\in": "∈", r"\odot": "⊙", r"\mathbb R": "ℝ", r"\top": "ᵀ", r"\approx": "≈",
       r"\rightarrow": "→", r"\to": "→", r"\sum": "Σ", r"\mathcal": "", r"\lfloor": "⌊",
       r"\rfloor": "⌋"}


def inline_math(s):
    for k, v in sorted(SYM.items(), key=lambda kv: -len(kv[0])):
        s = s.replace(k, v)
    return s.replace("{", "").replace("}", "").replace("\\", "")


def mathtext_clean(tex):
    rep = [(r"\text{", r"\mathrm{"), (r"\Big", ""), (r"\big", ""), (r"\!", ""),
           (r"\textstyle", ""), (r"\lVert", r"\Vert "), (r"\rVert", r"\Vert "), (r"\;", r"\ "),
           (r"\operatorname", r"\mathrm")]
    for a, b in rep:
        tex = tex.replace(a, b)
    tex = re.sub(r"\\(ge|le)(?![a-z])", r"\\\1q", tex)
    # mathtext needs braces: "\mathbb R" -> "\mathbb{R}"
    return re.sub(r"\\(mathcal|mathbf|mathbb|mathrm)\s+([A-Za-z0-9])", r"\\\1{\2}", tex)


_eq_n = [0]


def render_eq(tex):
    _eq_n[0] += 1
    path = EQ_DIR / f"eq{_eq_n[0]}.png"
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${mathtext_clean(tex)}$", fontsize=15)
    fig.savefig(path, dpi=220, bbox_inches="tight", pad_inches=0.04, transparent=False,
                facecolor="white")
    plt.close(fig)
    return path


TOKEN = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\$[^$]+\$|(?<![\w*])\*[^*\s][^*]*\*(?!\w)|\[[^\]]+\]\([^)]+\))")


def add_runs(par, text, bold=False, size=None):
    for part in TOKEN.split(text):
        if not part:
            continue
        b, i, mono = bold, False, False
        if part.startswith("**") and part.endswith("**"):
            part, b = part[2:-2], True
        elif part.startswith("`") and part.endswith("`"):
            part, mono = part[1:-1], True
        elif part.startswith("$") and part.endswith("$") and len(part) > 2:
            part, i = inline_math(part[1:-1]), True
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            part, i = part[1:-1], True
        elif part.startswith("[") and "](" in part:
            label, url = re.match(r"\[([^\]]+)\]\(([^)]+)\)", part).groups()
            part = f"{label} ({url})" if url.startswith("http") and url not in label else label
        part = part.replace("\\*", "*")
        r = par.add_run(part)
        r.bold, r.italic = b, i
        if mono:
            r.font.name = "Consolas"
            r.font.size = Pt(9.5)
            r.font.color.rgb = RGBColor(0x8B, 0x1A, 0x1A)
        elif size:
            r.font.size = size


def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def add_table(doc, lines):
    rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines]
    rows = [r for r in rows if not all(re.fullmatch(r":?-{2,}:?", c) for c in r if c)]
    ncol = max(len(r) for r in rows)
    t = doc.add_table(rows=len(rows), cols=ncol)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    small = Pt(8) if ncol >= 7 else Pt(9)
    for i, r in enumerate(rows):
        for j in range(ncol):
            cell = t.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            add_runs(p, r[j] if j < len(r) else "", bold=(i == 0), size=small)
            if i == 0:
                shade(cell, "DCE6F2")
    doc.add_paragraph()


def build():
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(11)
    for s in doc.sections:
        s.left_margin = s.right_margin = Inches(0.9)
        s.top_margin = s.bottom_margin = Inches(0.8)
    lines = SRC.read_text(encoding="utf-8").splitlines()
    i, first_h1 = 0, True
    list_style = None
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if not s:
            i += 1
            continue
        if s.startswith("$$"):
            tex = s[2:]
            while not tex.rstrip().endswith("$$"):
                i += 1
                tex += " " + lines[i].strip()
            tex = tex.rstrip()[:-2].strip()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            try:
                img = render_eq(tex)
                from PIL import Image
                w_in = Image.open(img).size[0] / 220 * 0.72
                p.add_run().add_picture(str(img), width=Inches(min(w_in, 6.4)))
            except Exception as e:  # fall back to plain text
                print("eq fallback:", e)
                add_runs(p, inline_math(tex))
            i += 1
            continue
        if s.startswith("|"):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i])
                i += 1
            add_table(doc, block)
            continue
        m = re.match(r"!\[(.*)\]\((.+)\)", s)
        if m:
            cap, path = m.groups()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(str((SRC.parent / path).resolve()), width=Inches(6.6))
            c = doc.add_paragraph()
            c.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_runs(c, cap, size=Pt(9))
            c.runs[0].italic = True if c.runs else None
            i += 1
            continue
        m = re.match(r"(#{1,4})\s+(.*)", s)
        if m:
            level = len(m.group(1))
            if level == 1 and first_h1:
                h = doc.add_heading(level=0)
                add_runs(h, m.group(2))
                first_h1 = False
            else:
                h = doc.add_heading(level=min(level, 3))
                add_runs(h, m.group(2))
            i += 1
            continue
        if s == "---":
            i += 1
            continue
        m = re.match(r"^(\s*)([*-]|\d+\.)\s+(.*)", line)
        if m:
            indent = len(m.group(1)) // 2
            numbered = m.group(2)[0].isdigit()
            if numbered:  # literal numbers: Word's shared numbering would continue across lists
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Inches(0.3 + 0.3 * indent)
                p.paragraph_format.first_line_indent = Inches(-0.25)
                add_runs(p, m.group(2) + "  " + m.group(3))
            else:
                p = doc.add_paragraph(style="List Bullet" + (" 2" if indent else ""))
                add_runs(p, m.group(3))
            p.paragraph_format.space_after = Pt(2)
            i += 1
            continue
        if s.startswith(">"):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.3)
            add_runs(p, s.lstrip("> "))
            for r in p.runs:
                r.italic = True
            i += 1
            continue
        # paragraph (join soft-wrapped lines)
        buf = [s]
        while i + 1 < len(lines) and lines[i + 1].strip() and not re.match(
                r"^\s*(#|\||!\[|\$\$|[*-]\s|\d+\.\s|>|---)", lines[i + 1]):
            i += 1
            buf.append(lines[i].strip())
        p = doc.add_paragraph()
        add_runs(p, " ".join(buf))
        i += 1
    doc.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    build()
