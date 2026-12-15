"""Dataset loaders. Every loader returns (DatasetDict, task) with columns
input_text / target_text, ready for T5 text-to-text tokenization."""
from datasets import load_dataset, DatasetDict

PHRASEBANK_LABELS = ["negative", "neutral", "positive"]


def load_phrasebank(seed=42):
    """Financial PhraseBank sentences_50agree. The takala hub repo is script-based
    (modern `datasets` won't run scripts), so read the source zip directly.
    No official split: stratified 80/10/10."""
    import io, zipfile, urllib.request
    from datasets import Dataset
    url = ("https://huggingface.co/datasets/takala/financial_phrasebank/"
           "resolve/main/data/FinancialPhraseBank-v1.0.zip")
    with zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url).read())) as z:
        name = [n for n in z.namelist() if "50Agree" in n][0]
        raw = z.read(name).decode("latin-1")
    rows = []
    for line in raw.splitlines():
        if "@" in line:
            sent, lab = line.rsplit("@", 1)
            lab = lab.strip().lower()
            if lab in PHRASEBANK_LABELS:
                rows.append({"sentence": sent.strip(), "label": lab})
    ds = Dataset.from_list(rows).class_encode_column("label")
    names = ds.features["label"].names  # authoritative ordering, not a hardcoded list
    s1 = ds.train_test_split(test_size=0.2, seed=seed, stratify_by_column="label")
    s2 = s1["test"].train_test_split(test_size=0.5, seed=seed, stratify_by_column="label")

    def fmt(ex):
        return {"input_text": "classify sentiment: " + ex["sentence"],
                "target_text": names[ex["label"]]}
    out = DatasetDict({k: v.map(fmt, remove_columns=["sentence", "label"])
                       for k, v in [("train", s1["train"]), ("validation", s2["train"]),
                                    ("test", s2["test"])]})
    return out, "classification"


def load_dolly_ie(seed=42):
    ds = load_dataset("databricks/databricks-dolly-15k")["train"]
    ds = ds.filter(lambda ex: ex["category"] == "information_extraction")
    s1 = ds.train_test_split(test_size=0.2, seed=seed)
    s2 = s1["test"].train_test_split(test_size=0.5, seed=seed)

    def fmt(ex):
        inp = ex["instruction"] + (("\n" + ex["context"]) if ex["context"].strip() else "")
        return {"input_text": inp, "target_text": ex["response"]}
    out = DatasetDict({"train": s1["train"].map(fmt, remove_columns=s1["train"].column_names),
                       "validation": s2["train"].map(fmt, remove_columns=s2["train"].column_names),
                       "test": s2["test"].map(fmt, remove_columns=s2["test"].column_names)})
    return out, "extraction"


def load_dialogsum():
    ds = load_dataset("knkarthick/dialogsum")

    def fmt(ex):
        return {"input_text": "Summarize this conversation:\n" + ex["dialogue"],
                "target_text": ex["summary"]}
    cols = {k: v.column_names for k, v in ds.items()}
    return ds.map(fmt, remove_columns=cols["train"]), "summarization"


def load_chebi20(cache_dir="data/chebi20"):
    """ChEBI-20 from the MolT5 repo (text -> SMILES direction)."""
    import os, urllib.request
    base = "https://raw.githubusercontent.com/blender-nlp/MolT5/main/ChEBI-20_data"
    os.makedirs(cache_dir, exist_ok=True)
    files = {}
    for split, fname in [("train", "train.txt"), ("validation", "validation.txt"),
                         ("test", "test.txt")]:
        path = os.path.join(cache_dir, fname)
        if not os.path.exists(path):
            urllib.request.urlretrieve(f"{base}/{fname}", path)
        rows = []
        with open(path) as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                # Format: CID \t SMILES \t description, with a header row
                if len(parts) < 3 or parts[0] == "CID":
                    continue
                _, smiles, desc = parts[0], parts[1], parts[2]
                # Canonicalize targets so refs and preds are judged identically
                try:
                    from rdkit import Chem
                    mol = Chem.MolFromSmiles(smiles)
                    if mol is not None:
                        smiles = Chem.MolToSmiles(mol)
                except Exception:
                    pass
                rows.append({"input_text": "Generate the molecule: " + desc,
                             "target_text": smiles})
        files[split] = rows
    from datasets import Dataset
    out = DatasetDict({k: Dataset.from_list(v) for k, v in files.items()})
    return out, "text2smiles"


def load_sentfin(seed=42):
    """SEntFiN 1.0 (Sinha et al., arXiv:2010.03077) — 10,753 financial-news
    headlines with per-entity sentiment. Added 2026-12-15 as the UNCONTAMINATED
    replacement check for Financial PhraseBank: PhraseBank is task843/844 in
    NIv2's English *training* split, which is inside Flan-T5's mixture —
    SEntFiN (2022) is not in any documented Flan bucket. Kept rows whose
    entities all share one sentiment -> headline-level 3-class task, same shape
    as phrasebank. No official split: stratified 80/10/10."""
    import ast, os, urllib.request
    from datasets import Dataset
    url = "https://raw.githubusercontent.com/pyRis/SEntFiN/master/SEntFiN.csv"
    path = os.path.join("data", "SEntFiN.csv")
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path)
    import csv
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            try:
                dec = ast.literal_eval(r["Decisions"])
            except (ValueError, SyntaxError):
                continue
            labels = set(dec.values())
            if len(labels) == 1:  # unanimous (incl. single-entity) rows only
                rows.append({"sentence": r["Title"].strip(),
                             "label": labels.pop().strip().lower()})
    ds = Dataset.from_list(rows).class_encode_column("label")
    names = ds.features["label"].names
    s1 = ds.train_test_split(test_size=0.2, seed=seed, stratify_by_column="label")
    s2 = s1["test"].train_test_split(test_size=0.5, seed=seed, stratify_by_column="label")

    def fmt(ex):
        return {"input_text": "classify sentiment: " + ex["sentence"],
                "target_text": names[ex["label"]]}
    out = DatasetDict({k: v.map(fmt, remove_columns=["sentence", "label"])
                       for k, v in [("train", s1["train"]), ("validation", s2["train"]),
                                    ("test", s2["test"])]})
    return out, "classification"


LOADERS = {"phrasebank": load_phrasebank, "dolly_ie": load_dolly_ie,
           "dialogsum": load_dialogsum, "chebi20": load_chebi20,
           "sentfin": load_sentfin}
