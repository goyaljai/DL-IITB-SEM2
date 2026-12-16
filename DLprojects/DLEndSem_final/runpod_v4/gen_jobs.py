
import json, os, shutil
V = "/workspace/sentfin/jobs"; os.makedirs(V, exist_ok=True)
for n in ("sentfin", "tweets", "sst2"):
    shutil.copy(f"/workspace/sentfin/dry/data_cache/{n}.json", f"/workspace/sentfin/code/{n}.json")
for n in ("dolly", "dialogsum", "chebi"):
    shutil.copy(f"/workspace/kaggle/code_dataset/{n}.json", f"/workspace/sentfin/code/{n}.json")
TRAINED = ["full_ft","lora","dora","qlora","simplexlora","prefix","prompt","ptuning","adapter","ia3","lora_prefix","lora_adapter","lora_ah","prefix_ah"]
CORE = ["full_ft","lora","dora","qlora","prefix","prompt","adapter","ia3","simplexlora"]
EXTRA = ["ptuning","lora_prefix","lora_adapter","lora_ah","prefix_ah"]
E = lambda **k: k
pods = {}
pods["v4-sfa"] = dict(plans=["SF42", "SFSPEED", "SFFORGET"], custom={
  "SF42": [E(experiment="E1", dataset="sentfin", method="zero_shot")] + [E(experiment="E1", dataset="sentfin", method=m, seed=42) for m in TRAINED],
  "SFSPEED": [E(experiment="E8", dataset="sentfin", method=m, kind="speed") for m in ["zero_shot"] + TRAINED],
  "SFFORGET": [E(experiment="E6", dataset="sentfin", method=m, kind="forgetting") for m in CORE]})
for s, k in ((43, "v4-sfb"), (44, "v4-sfc")):
    pods[k] = dict(plans=[f"SF{s}"], custom={f"SF{s}": [E(experiment="E1", dataset="sentfin", method=m, seed=s) for m in TRAINED]})
pods["v4-ch1"] = dict(plans=["CH42", "H9d"], custom={"CH42": [E(experiment="E1", dataset="chebi", method=m, seed=42) for m in EXTRA]})
for s, k in ((43, "v4-ch2"), (44, "v4-ch3")):
    pods[k] = dict(plans=[f"DS{s}", f"CH{s}"], custom={f"DS{s}": [E(experiment="E1", dataset="dialogsum", method=m, seed=s) for m in EXTRA],
                                                    f"CH{s}": [E(experiment="E1", dataset="chebi", method=m, seed=s) for m in EXTRA]})
pods["v4-fg"] = dict(plans=["FGFT", "FGOTHER", "H9b", "H9c"], custom={
  "FGFT": [E(experiment="E1", dataset=d, method="full_ft", seed=42, _force=True) for d in ("dolly", "dialogsum", "chebi")],
  "FGOTHER": [E(experiment="E6", dataset="all", method="zero_shot", kind="forgetting")] +
             [E(experiment="E6", dataset=d, method=m, kind="forgetting") for d in ("dolly", "dialogsum", "chebi") for m in CORE]})
FG_ART = [f"E1_{d}_{m}_lr{lr}_s42.pt" for d in ("dolly","dialogsum","chebi") for m, lr in
          [("lora","0.001"),("dora","0.001"),("qlora","0.001"),("prefix","0.003"),("prompt","0.003"),("adapter","0.0005"),("ia3","0.01"),("simplexlora","0.002")]]
json.dump(pods, open(f"{V}/pods.json", "w"), indent=1)
json.dump(FG_ART, open(f"{V}/fg_artifacts.json", "w"))
# start runs: v3 final minus forgetting records
rs = [json.loads(l) for l in open("/workspace/nb5run/results_v3/runs_final_v3.jsonl") if l.strip()]
keep = [r for r in rs if r.get("kind") != "forgetting"]
open(f"{V}/start_runs.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in keep))
print(len(rs), len(keep), {k: sum(len(v) for v in p["custom"].values()) for k, p in pods.items()})
