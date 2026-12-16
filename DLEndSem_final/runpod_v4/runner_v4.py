#!/usr/bin/env python3
# Headless RunPod runner for DLEndSem PEFT (same logic as /workspace/kaggle/kernel/kaggle_runner.ipynb, project code unchanged).
import os, sys, json, glob, shutil, time, traceback, builtins
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["WANDB_DISABLED"] = "true"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.pop("PEFT_OUTPUT_DIR", None)
JOB = "/workspace/job"
T0 = time.time()
PROJECT_DIR = "/workspace/DLEndSem"
os.makedirs(f"{PROJECT_DIR}/results/predictions", exist_ok=True)
os.makedirs(f"{PROJECT_DIR}/data_cache", exist_ok=True)
os.makedirs(f"{PROJECT_DIR}/artifacts", exist_ok=True)
for nb in ("1_data.ipynb", "2_methods.ipynb", "3_simplexlora.ipynb", "4_experiments.ipynb"):
    shutil.copy(f"{JOB}/code/{nb}", f"{PROJECT_DIR}/{nb}")
for name in ("sentfin", "dolly", "dialogsum", "chebi", "tweets", "sst2"):
    shutil.copy(f"{JOB}/code/{name}.json", f"{PROJECT_DIR}/data_cache/{name}.json")
if not os.path.exists(f"{PROJECT_DIR}/results/runs.jsonl"):   # a restart keeps the pod's own log
    shutil.copy(f"{JOB}/runs.jsonl", f"{PROJECT_DIR}/results/runs.jsonl")
for pt in glob.glob(f"{JOB}/artifacts/*.pt"):
    dst = f"{PROJECT_DIR}/artifacts/{os.path.basename(pt)}"
    if not os.path.exists(dst):
        os.symlink(pt, dst)
START_ARTIFACTS = set(os.listdir(f"{PROJECT_DIR}/artifacts"))
os.chdir(PROJECT_DIR)
SETTINGS = json.load(open(f"{JOB}/plans.json"))
PLAN_ORDER = list(SETTINGS["plans"])
START_LINES = sum(1 for l in open(f"{JOB}/runs.jsonl") if l.strip())
print("plans", PLAN_ORDER, "start lines", START_LINES, "artifacts in", len(START_ARTIFACTS), flush=True)
if not hasattr(builtins, "display"):
    def display(*a, **k):
        for x in a: print(x)

def load_shared(notebook):
    for cell in json.load(open(notebook))["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and source.startswith("# [shared]"):
            exec(compile(source, notebook, "exec"), globals())
    print("Loaded shared code from", notebook, flush=True)

for nb in ("1_data.ipynb", "2_methods.ipynb", "3_simplexlora.ipynb", "4_experiments.ipynb"):
    load_shared(nb)
assert torch.cuda.is_available(), "No GPU"
print("GPU:", torch.cuda.get_device_name(0), "| visible GPUs:", torch.cuda.device_count(), flush=True)

# H8 only: stand-ins for saved models that are not available here (speed timing only; architecture/size identical)
if SETTINGS.get("standin_all"):
    _runs = latest_runs()
    for _d in ("phrasebank", "dialogsum"):
        for _m in TRAINED_METHODS:
            _src = find_source(_d, _m, _runs)
            if _src and not (ARTIFACTS_DIR / _src["artifact"]).exists():
                _hp = resolve_hp({**(_src.get("overrides") or {}), "lr": _src["lr"], "seed": _src["seed"]})
                _model, _ = build_model(_m, _hp, init_text=INSTRUCTIONS[_d])
                torch.save(dict(method=_m, hp=dict(_hp, simplex_ranks=None), state=trainable_state(_model)),
                           ARTIFACTS_DIR / _src["artifact"])
                START_ARTIFACTS.add(_src["artifact"])
                print(f"STAND-IN: {_src['artifact']} = untrained weights (speed only)", flush=True)
                del _model
                torch.cuda.empty_cache()

_nb4 = json.load(open("4_experiments.ipynb"))["cells"]
_judge_src = next("".join(c["source"]) for c in _nb4 if c["cell_type"] == "code" and "".join(c["source"]).startswith("import tempfile"))
exec(compile(_judge_src, "4_experiments.ipynb (judge cell)", "exec"), globals())

# Split one plan across pods: same specs and run IDs, every n-th spec only (runner-level, project code unchanged)
for _p, (_k, _n) in (SETTINGS.get("split") or {}).items():
    _orig = PLANS[_p]
    PLANS[_p] = ((lambda f=_orig[0], k=_k, n=_n: f()[k::n]), _orig[1], _orig[2])
    print(f"plan {_p}: this pod runs specs {_k}::{_n}", flush=True)

# Reverse the spec order of some plans (so this pod avoids the run another machine is working on)
for _p in (SETTINGS.get("reverse") or []):
    _o = PLANS[_p]
    PLANS[_p] = ((lambda f=_o[0]: f()[::-1]), _o[1], _o[2])
    print(f"plan {_p}: runs in REVERSE order", flush=True)

# v2 (15 Dec): explicit run lists from plans.json "custom" {name: [spec kwargs]}; runner-level, project code unchanged.
CUSTOM = SETTINGS.get("custom") or {}
def run_custom(name):
    out = []
    for kw in CUSTOM[name]:
        kw = dict(kw); force = kw.pop("_force", False)
        spec = dict(resolve(_spec(**kw), latest_runs()), plan=name)
        if not force and spec["run_id"] in finished_ids():
            print("already finished:", spec["run_id"], flush=True)
            continue
        print(f"\n[{name}] {spec['run_id']}", flush=True)
        rec = execute(spec, print)
        append_run(rec)
        out.append(rec)
    return out

def _skip_ids():
    try:
        return {l.strip() for l in open(f"{JOB}/skip.txt") if l.strip()}
    except Exception:
        return set()

def skipping_execute(spec, log=print):
    # Run already finished on another machine (the box refreshes skip.txt): record a marker instead of training.
    if spec["run_id"] in _skip_ids():
        print(f"SKIP (already finished elsewhere): {spec['run_id']}", flush=True)
        return dict(run_id=spec["run_id"], status="ok", skipped_dup=True, dataset=spec.get("dataset"), wall_seconds=0)
    return execute(spec, log)

_project_append_run = append_run
def append_run(record, path=None):
    _project_append_run(record, path)
    if path is None:
        print("@@RUNPOD_RUN@@ " + json.dumps(record, default=float), flush=True)

notes = {}
try:
    for p in PLAN_ORDER:
        print("=" * 20, p, "=" * 20, flush=True)
        try:
            new_records = run_custom(p) if p in CUSTOM else (run_plan(p, executor=skipping_execute) if SETTINGS.get('skip_check') else run_plan(p))
            notes[p] = f"done ({len(new_records)} new records)"
        except Exception as err:
            notes[p] = f"stopped: {type(err).__name__}: {err}"
            print(f"PLAN {p} STOPPED: {type(err).__name__}: {err}", flush=True)
            traceback.print_exc()
finally:
    new_art = sorted(n for n in os.listdir("artifacts") if n not in START_ARTIFACTS)
    json.dump(dict(plans=PLAN_ORDER, notes=notes, new_artifacts=new_art, hours=round((time.time() - T0) / 3600, 2)),
              open(f"{JOB}/DONE.json", "w"), indent=1)
    print("SUMMARY", json.dumps(notes), flush=True)
