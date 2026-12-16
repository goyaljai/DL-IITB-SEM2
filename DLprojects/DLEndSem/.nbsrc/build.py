"""Build DLEndSem/*.ipynb from the cell sources in this folder.

Source format: a line `#%% md` starts a markdown cell, `#%% code` starts a code cell.
Usage: python build.py [name ...]   (default: every *.nbsrc file)
"""

import sys
from pathlib import Path

import nbformat

HERE = Path(__file__).parent
OUT = HERE.parent


def parse(text):
    cells, kind, lines = [], None, []

    def flush():
        if kind is not None:
            body = "\n".join(lines).strip("\n")
            if kind == "md":
                cells.append(nbformat.v4.new_markdown_cell(body))
            else:
                cells.append(nbformat.v4.new_code_cell(body))

    for line in text.splitlines():
        if line.strip() in ("#%% md", "#%% code"):
            flush()
            kind, lines = line.strip().split()[1], []
        else:
            lines.append(line)
    flush()
    return cells


def build(src):
    nb = nbformat.v4.new_notebook()
    nb.cells = parse(src.read_text())
    nb.metadata = {
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
    }
    out = OUT / (src.stem + ".ipynb")
    nbformat.write(nb, out)
    print(f"wrote {out.name}: {len(nb.cells)} cells")


if __name__ == "__main__":
    names = sys.argv[1:]
    sources = [HERE / f"{n}.nbsrc" for n in names] if names else sorted(HERE.glob("*.nbsrc"))
    for s in sources:
        build(s)
