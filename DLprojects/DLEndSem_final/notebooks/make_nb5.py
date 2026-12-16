
import json, os, shutil, glob
P = "/workspace/nb5run/project_v4"
os.makedirs(P + "/results/predictions", exist_ok=True); os.makedirs(P + "/data_cache", exist_ok=True); os.makedirs(P + "/artifacts", exist_ok=True)
for f in glob.glob("/workspace/sentfin/code/*"):
    shutil.copy(f, (P + "/data_cache/" if f.endswith(".json") else P + "/") + os.path.basename(f))
nb = json.load(open("/workspace/nb5run/project_v3/5_results_local_v3.ipynb"))
def src(c): return "".join(c["source"])
def setsrc(c, s):
    lines = s.split("\n")
    c["source"] = [l + "\n" for l in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
    if c["cell_type"] == "code":
        c["outputs"] = []; c["execution_count"] = None
for c in nb["cells"]:
    s = src(c)
    s = s.replace('"phrasebank": "PhraseBank (sentiment)"', '"sentfin": "SEntFiN (sentiment)"')
    s = s.replace("Financial PhraseBank", "SEntFiN").replace("PhraseBank", "SEntFiN").replace("phrasebank", "sentfin")
    s = s.replace('# LOCAL RUN v3 (box, 15 Dec 2026): project copy with results/runs.jsonl = runs_final_v3.jsonl', '# LOCAL RUN v4 (box, 15 Dec 2026): SEntFiN project copy with results/runs.jsonl = runs_final_v4.jsonl')
    s = s.replace('PROJECT_DIR = "/workspace/nb5run/project_v3"', 'PROJECT_DIR = "/workspace/nb5run/project_v4"')
    s = s.replace("Training sentences (log scale)", "Training pairs (log scale)")
    setsrc(c, s)
json.dump(nb, open(P + "/5_results_local_v4.ipynb", "w"), indent=1)
print("labels line:", [l for c in nb["cells"] for l in c["source"] if "DATASET_LABELS = " in l or '"dolly": "Extraction' in l][:3])
print("remaining pb:", sum(src(c).lower().count("phrase") for c in nb["cells"]))
