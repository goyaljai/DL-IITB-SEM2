
import json, re, copy, os, sys
SRC = "/workspace/kaggle/code_dataset"
OUT = "/workspace/sentfin/code"
os.makedirs(OUT, exist_ok=True)

def load(nb): return json.load(open(f"{SRC}/{nb}.ipynb"))
def src(c): return "".join(c["source"])
def setsrc(c, s):
    lines = s.split("\n")
    c["source"] = [l + "\n" for l in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
    if c["cell_type"] == "code":
        c["outputs"] = []; c["execution_count"] = None

def generic(s):
    s = s.replace("Financial PhraseBank", "SEntFiN").replace("PhraseBank", "SEntFiN").replace("phrasebank", "sentfin")
    return s

def must_replace(s, old, new, count=1):
    assert s.count(old) >= 1, ("missing", old[:80])
    return s.replace(old, new)

# ---------------- 1_data ----------------
nb = load("1_data")
C = nb["cells"]
for c in C:
    setsrc(c, generic(src(c)))

s = src(C[3])
s = must_replace(s, 'CHEBI_TRAIN_SIZE, CHEBI_TEST_SIZE = 10_000, 1_000',
 'CHEBI_TRAIN_SIZE, CHEBI_TEST_SIZE = 10_000, 1_000\n'
 '# SEntFiN 1.0 (Sinha et al. 2022), Hugging Face copy tasksource/sentfin pinned to one revision.\n'
 '# One example per (headline, entity) pair. Train is capped to a fixed stratified sample so every run has the\n'
 '# same training budget as before (~PhraseBank size) and the per-method learning rates stay comparable.\n'
 'SENTFIN_REPO, SENTFIN_REVISION = "tasksource/sentfin", "d6294b768091ae7198051294c7fdeee2fbfbd224"\n'
 'SENTFIN_TRAIN_CAP = 4_000')
setsrc(C[3], s)

s = src(C[8])
s = must_replace(s, '"sentfin": "Classify the sentiment of this financial news sentence as positive, neutral, or negative.",',
 '"sentfin": "Classify the sentiment of this financial news headline toward the named entity as positive, neutral, or negative.",')
s = must_replace(s, '"tweets": "Classify the sentiment of this financial news sentence as positive, neutral, or negative.",',
 '"tweets": "Classify the sentiment of this financial news headline toward the named entity as positive, neutral, or negative.",')
s = must_replace(s, 'def sentfin_prompt(sentence):\n    return f"{INSTRUCTIONS[\'sentfin\']}\\nSentence: {sentence}\\nSentiment:"',
 'def sentfin_prompt(headline, entity):\n    return f"{INSTRUCTIONS[\'sentfin\']}\\nHeadline: {headline}\\nEntity: {entity}\\nSentiment:"')
setsrc(C[8], s)

setsrc(C[9], """**B1. SEntFiN 1.0 (sentiment).** Financial news headlines where each named entity (company, index, market ...) has its own label: positive / neutral / negative. We use it instead of Financial PhraseBank because Flan-T5 was trained on PhraseBank, so PhraseBank scores would not be a fair test.

- Source: SEntFiN 1.0 (Sinha et al., 2022), the Hugging Face copy **tasksource/sentfin** (pinned revision; it repairs 13 badly quoted rows of the original CSV, removes duplicate pairs and drops contradictory ones): **14,318 (headline, entity) pairs from 10,679 headlines**.
- One example per **(headline, entity)** pair. The prompt gives the headline and the entity and asks for that entity's sentiment.
- Our own **80 / 10 / 10 split, made by headline** (seed 42, stratified by each headline's majority label), so no headline appears in two splits.
- Training is capped at a fixed, label-stratified sample of **4,000 pairs** (seed 42) so every run has about the same training budget as the original plan; validation and test keep every pair of their headlines.""")

setsrc(C[10], '''# [shared]
def build_sentfin():
    from huggingface_hub import hf_hub_download
    from sklearn.model_selection import train_test_split
    parts = []
    for split in ("train", "validation", "test"):
        path = hf_hub_download(SENTFIN_REPO, f"data/{split}-00000-of-00001.parquet", repo_type="dataset",
                               revision=SENTFIN_REVISION)
        parts.append(pd.read_parquet(path))
    df = pd.concat(parts, ignore_index=True)
    rows = []
    for r in df.itertuples():
        meta = json.loads(r.metadata)
        rows.append(dict(id="sf" + meta["id"], headline=r.sentence1.strip(), entity=r.sentence2.strip(),
                         label=r.labels.strip(), group=" ".join(r.sentence1.lower().split())))
    # Split by headline: every pair of one headline goes to the same split.
    by_group = {}
    for r in rows:
        by_group.setdefault(r["group"], []).append(r)
    groups = sorted(by_group)
    def majority(g):
        counts = Counter(r["label"] for r in by_group[g])
        return max(sorted(counts), key=lambda l: counts[l])
    strat = [majority(g) for g in groups]
    g_train, g_rest, _, s_rest = train_test_split(groups, strat, test_size=0.2, random_state=SPLIT_SEED, stratify=strat)
    g_val, g_test = train_test_split(g_rest, test_size=0.5, random_state=SPLIT_SEED, stratify=s_rest)
    pick = lambda gs: [r for g in sorted(gs) for r in by_group[g]]
    train_all, val, test = pick(g_train), pick(g_val), pick(g_test)
    train = train_all
    if len(train_all) > SENTFIN_TRAIN_CAP:
        train, _ = train_test_split(train_all, train_size=SENTFIN_TRAIN_CAP, random_state=SPLIT_SEED,
                                    stratify=[r["label"] for r in train_all])
    def to_ex(r):
        ex = make_example(r["id"], sentfin_prompt(r["headline"], r["entity"]), r["label"], label=r["label"])
        ex["group"] = r["group"]
        return ex
    return dict(train=[to_ex(r) for r in train], val=[to_ex(r) for r in val], test=[to_ex(r) for r in test],
                info=dict(total=len(rows), headlines=len(groups), train_before_cap=len(train_all),
                          train_cap=SENTFIN_TRAIN_CAP, source=f"{SENTFIN_REPO}@{SENTFIN_REVISION}"))''')

setsrc(C[11], '''pb = cached("sentfin", build_sentfin)
sizes = {s: len(pb[s]) for s in ("train", "val", "test")}
print("Info:", pb["info"])
print("Split sizes:", sizes)
for s in ("train", "val", "test"):
    print(f"Label counts ({s}):", Counter(e["label"] for e in pb[s]))

judge(pb["info"]["total"] == 14318 and pb["info"]["headlines"] == 10679,
      "SEntFiN has 14,318 (headline, entity) pairs from 10,679 headlines", f"got {pb['info']}")
judge(sizes["train"] == SENTFIN_TRAIN_CAP, f"training uses the fixed {SENTFIN_TRAIN_CAP:,}-pair sample", f"got {sizes}")
judge(abs(sizes["val"] - sizes["test"]) < 0.15 * sizes["test"] and sizes["test"] > 1000,
      "validation and test are each about 10% of the pairs", f"got {sizes}")
judge(all(set(e["label"] for e in pb[s]) == {"positive", "neutral", "negative"} for s in ("train", "val", "test")),
      "every split contains all three labels")
heads = {s: {e["group"] for e in pb[s]} for s in ("train", "val", "test")}
judge(not (heads["train"] & heads["val"]) and not (heads["train"] & heads["test"]) and not (heads["val"] & heads["test"]),
      "no headline appears in two splits")
judge(no_overlap(pb), "no prompt appears in two splits")''')

s = src(C[21])
s = s.replace("same sentiment question as SEntFiN, different writing style.", "same sentiment question as SEntFiN (the entity is given as \"overall\"), different source and writing style.")
setsrc(C[21], s)
s = src(C[22])
s = must_replace(s, 'sentfin_prompt(r.text)', 'sentfin_prompt(r.text, "overall")')
setsrc(C[22], s)
json.dump(nb, open(f"{OUT}/1_data.ipynb", "w"), indent=1)

for name in ("2_methods", "3_simplexlora"):
    nb = load(name)
    for c in nb["cells"]:
        setsrc(c, generic(src(c)))
    json.dump(nb, open(f"{OUT}/{name}.ipynb", "w"), indent=1)

nb = load("4_experiments")
C = nb["cells"]
for c in C:
    setsrc(c, generic(src(c)))
s = src(C[5])
s = must_replace(s, '''def plan_h1():
    specs = [_spec("E1", "sentfin", "zero_shot")]
    for m in available(TRAINED_METHODS):
        specs += [_spec("E1", "sentfin", m, lr=lr) for lr in METHODS[m]["lr_grid"]]
    return specs''', '''def plan_h1():
    """SEntFiN, seed 42, every method at its chosen learning rate (no new learning-rate search)."""
    return [_spec("E1", "sentfin", "zero_shot")] + [_spec("E1", "sentfin", m) for m in available(TRAINED_METHODS)]''')
s = must_replace(s, '("H1", (plan_h1, "3 learning rates for every method on SEntFiN", "~2 h")),',
                    '("H1", (plan_h1, "Every method on SEntFiN, seed 42, chosen learning rate", "~40 min")),')
old_best = s[s.index("def best_lr("):s.index("def find_source(")]
s = s.replace(old_best, '''# The learning rate of every method is FIXED: it is the one chosen by the original H1 search (3 learning rates per
# method, best validation score, seed 42) on Financial PhraseBank, and it is used unchanged on every dataset.
# Prefix-Tuning uses 3e-3: its 1e-2 runs were unstable on the generation tasks and were excluded.
CHOSEN_LR = dict(full_ft=3e-4, lora=1e-3, dora=1e-3, qlora=1e-3, simplexlora=2e-3, prefix=3e-3, prompt=3e-3,
                 ptuning=3e-2, adapter=5e-4, ia3=1e-2, lora_prefix=1e-3, lora_adapter=1e-3, lora_ah=2e-3,
                 prefix_ah=1e-3)


def best_lr(method, runs=None, dataset="sentfin"):
    """The fixed learning rate of a method (see CHOSEN_LR)."""
    return CHOSEN_LR.get(method)


''')
setsrc(C[5], s)

s = src(C[7])
s = must_replace(s, '"H1": 1 + 3 * T,', '"H1": 1 + T,')
a = s.index('g0, g1, g2 = METHODS["lora"]["lr_grid"]'); b = s.index('tmp_log = Path(tempfile.mkdtemp())')
s = s[:a] + '''judge(all(best_lr(m) in METHODS[m]["lr_grid"] for m in TRAINED_METHODS),
      "every method's fixed learning rate is one of the 3 it was searched over")
judge(best_lr("prefix") == 3e-3 and best_lr("lora") == 1e-3 and best_lr("full_ft") == 3e-4,
      "fixed learning rates: Prefix 3e-3, LoRA 1e-3, full fine-tuning 3e-4")
specs, waiting = resolve_plan("H3", [])
judge(len(specs) == 2 * T and not waiting, "H3 resolves straight away with the fixed learning rates")

''' + s[b:]
setsrc(C[7], s)
json.dump(nb, open(f"{OUT}/4_experiments.ipynb", "w"), indent=1)
print("ok")
