import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = ("1_data.ipynb", "2_methods.ipynb", "3_simplexlora.ipynb", "4_experiments.ipynb")


def load_shared(namespace, count):
    for name in NOTEBOOKS[:count]:
        notebook = json.loads((ROOT / name).read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code" and "shared" in cell["metadata"].get("tags", []):
                code = compile("".join(cell["source"]), f"{name}:{cell['id']}", "exec")
                exec(code, namespace)
