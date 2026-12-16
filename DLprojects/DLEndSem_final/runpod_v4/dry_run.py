
import json, os, sys, shutil, builtins
P = "/workspace/sentfin/dry"
os.makedirs(P + "/data_cache", exist_ok=True)
for n in ("dolly", "dialogsum", "chebi", "sst2"):
    shutil.copy(f"/workspace/kaggle/code_dataset/{n}.json", f"{P}/data_cache/{n}.json")
os.chdir(P)
os.environ["PEFT_OUTPUT_DIR"] = P + "/out"
builtins.display = lambda *a, **k: None
G = globals()
def cells(nb): return json.load(open(f"/workspace/sentfin/code/{nb}.ipynb"))["cells"]
for nb in ("1_data", "2_methods", "3_simplexlora", "4_experiments"):
    for c in cells(nb):
        s = "".join(c["source"])
        if c["cell_type"] == "code" and s.startswith("# [shared]"):
            exec(compile(s, nb, "exec"), G)
C1 = cells("1_data")
for i in (11, 14, 23, 26, 29):
    exec(compile("".join(C1[i]["source"]), f"1_data[{i}]", "exec"), G)
C4 = cells("4_experiments")
exec(compile("".join(C4[7]["source"]), "4_experiments[7]", "exec"), G)
print("DRY OK")
