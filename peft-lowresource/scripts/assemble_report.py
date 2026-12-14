"""Assemble report/REPORT.md from the hand-written parts + auto-generated tables.

    part1 (intro, theory, papers, datasets)  +  part2 (architecture, results)  +
    part3 (contributions, references, AI links)  +  Appendix A (AG News / CNN-DM)

Markers in the parts:
    {{T:<heading prefix>}}  -> that table from report/tables.md (or tables_appendix.md with {{TA:...}})
    {{SECTION:<name>}}      -> report/sections/<name>.md (dropped if the file does not exist)

    python scripts/assemble_report.py && python scripts/build_report.py
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "report"


def table_sections(path):
    """'### heading' -> body (until the next heading)"""
    if not path.exists():
        return {}
    out, cur, buf = {}, None, []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## ") or line.startswith("### ") or line.startswith("# "):
            if cur:
                out[cur] = "\n".join(buf).strip()
            cur, buf = (line.lstrip("#").strip() if line.startswith("### ") else None), []
        elif cur:
            buf.append(line)
    if cur:
        out[cur] = "\n".join(buf).strip()
    return out


def fill(text, tables, tables_app):
    def t(m, src):
        key = m.group(1)
        for k, v in src.items():
            if k.startswith(key):
                return v
        print(f"  ! missing table: {key}")
        return f"*(table '{key}' not available)*"

    def sec(m):
        f = R / "sections" / f"{m.group(1)}.md"
        if f.exists():
            return f.read_text(encoding="utf-8").strip()
        print(f"  ! missing section: {m.group(1)}")
        return ""

    for _ in range(3):  # sections may contain further section markers
        text = re.sub(r"\{\{SECTION:([\w-]+)\}\}", sec, text)
    text = re.sub(r"\{\{TA:([^}]+)\}\}", lambda m: t(m, tables_app), text)
    text = re.sub(r"\{\{T:([^}]+)\}\}", lambda m: t(m, tables), text)
    return text


def main():
    tables = table_sections(R / "tables.md")
    tables_app = table_sections(R / "tables_appendix.md")
    parts = [R / "REPORT_part1_theory.md", R / "REPORT_part2_results.md",
             R / "REPORT_part3_end.md"]  # Appendix A (AG News / CNN-DM) dropped: not required
    body = "\n\n".join(p.read_text(encoding="utf-8").strip() for p in parts if p.exists())
    body = fill(body, tables, tables_app)
    body = re.sub(r"\n{3,}", "\n\n", body)
    (R / "REPORT.md").write_text(body + "\n", encoding="utf-8")
    print("wrote report/REPORT.md", len(body.split()), "words")


if __name__ == "__main__":
    main()
