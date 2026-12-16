"""Execute a built notebook locally (Mac) and print its judge lines and any error.

Usage: python run_local.py 1_data [--all] [--until TEXT]
  --all         print every output line, not only JUDGE / WARNING lines
  --until TEXT  stop before the first code cell containing TEXT (used to run notebook 4 only up to the real experiments)
  --outputs DIR use an existing results folder instead of a fresh one (notebook 5 with fake_results.py)

Results and artifacts go to .nbsrc/local_outputs/, so local test runs never mix with the Colab results.
"""

import os
import shutil
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

HERE = Path(__file__).parent
OUT = HERE.parent

name = sys.argv[1]
show_all = "--all" in sys.argv
until = sys.argv[sys.argv.index("--until") + 1] if "--until" in sys.argv else None

if "--outputs" in sys.argv:   # read an existing folder, e.g. the fake results from fake_results.py
    os.environ["PEFT_OUTPUT_DIR"] = str(Path(sys.argv[sys.argv.index("--outputs") + 1]).resolve())
else:
    local_outputs = HERE / "local_outputs"
    shutil.rmtree(local_outputs, ignore_errors=True)
    os.environ["PEFT_OUTPUT_DIR"] = str(local_outputs)

nb = nbformat.read(OUT / f"{name}.ipynb", as_version=4)
client = NotebookClient(nb, timeout=7200, kernel_name="peft-study", resources={"metadata": {"path": str(OUT)}})
error = None
try:
    with client.setup_kernel():
        for index, cell in enumerate(nb.cells):
            if until and cell.cell_type == "code" and until in cell.source:
                print(f"Stopped before cell {index} (contains {until!r})")
                break
            client.execute_cell(cell, index)
except CellExecutionError as err:
    error = err
finally:
    (HERE / "executed").mkdir(exist_ok=True)
    nbformat.write(nb, HERE / "executed" / f"{name}.ipynb")

for i, cell in enumerate(nb.cells):
    if cell.cell_type != "code":
        continue
    for out in cell.get("outputs", []):
        if out.get("output_type") == "stream":
            for line in out["text"].splitlines():
                if show_all or "JUDGE" in line or "WARNING" in line:
                    print(f"[{i}] {line[:300]}")
        elif out.get("output_type") == "error":
            print(f"[{i}] ERROR {out['ename']}: {out['evalue'][:2000]}")
print("FINISHED WITH ERROR" if error else "FINISHED OK")
