"""Dataset loading + preprocessing.

Every task is cast as text-to-text so a single seq2seq model (Flan-T5) and a
single training loop can be shared by all adaptation methods.

Main tasks (as presented at the initial evaluation, 21 Nov)
----------------------------------------------------------
phrasebank : Financial PhraseBank sentiment (negative / neutral / positive), Macro-F1
dolly      : Dolly-15K "information_extraction" subset (instruction + context -> answer),
             exact match / token F1
dialogsum  : DialogSum dialogue summarization, multi-reference ROUGE-L

Extra
-----
tfns       : Twitter Financial News Sentiment - out-of-domain test set for PhraseBank models
agnews, cnndm, bbc : appendix experiments (topic classification / news summarization)
"""
from __future__ import annotations

import random

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader

LABELS = {"phrasebank": ["negative", "neutral", "positive"],
          "tfns": ["negative", "neutral", "positive"],
          "agnews": ["World", "Sports", "Business", "Sci/Tech"],
          "bbc": ["World", "Sports", "Business", "Sci/Tech"]}
AG_LABELS = LABELS["agnews"]

PB_PROMPT = ("What is the sentiment of this financial news sentence? "
             "Answer negative, neutral, or positive.\n\nSentence: {text}")
DOLLY_PROMPT = "{instruction}\n\nContext: {context}"
DS_PROMPT = "Summarize the following dialogue.\n\n{text}"
CLS_PROMPT = ("Classify the topic of this news article as World, Sports, Business, "
              "or Sci/Tech.\n\nArticle: {text}")
SUM_PROMPT = "summarize: {text}"

BBC_TO_AG = {"business": "Business", "sport": "Sports", "tech": "Sci/Tech", "politics": "World"}
TFNS_TO_PB = {0: "negative", 1: "positive", 2: "neutral"}  # Bearish / Bullish / Neutral

TASK_TYPE = {"phrasebank": "cls", "tfns": "cls", "dolly": "ext", "dialogsum": "sum",
             "agnews": "cls", "bbc": "cls", "cnndm": "sum", "facts": "ext",
             "chebi_gen": "mol", "chebi_cap": "ext"}
MAX_SRC = {"phrasebank": 128, "tfns": 128, "dolly": 512, "dialogsum": 512,
           "agnews": 128, "cnndm": 512, "bbc": 256, "facts": 32,
           "chebi_gen": 256, "chebi_cap": 256}
MAX_TGT = {"phrasebank": 4, "tfns": 4, "dolly": 192, "dialogsum": 96,
           "agnews": 8, "cnndm": 128, "bbc": 8, "facts": 8,
           "chebi_gen": 256, "chebi_cap": 256}

FACTS_PROMPT = "What is the secret passcode of agent {name}?"

# ChEBI-20 (MolT5, Edwards et al. 2022): molecule <-> text. T5's vocabulary has no backslash
# (SMILES bond direction), so "\" is mapped to the unused character "!" and back for scoring.
CHEBI_GEN_PROMPT = "Write the SMILES string of the molecule described below.\n\n{text}"
CHEBI_CAP_PROMPT = "Describe this molecule: {smiles}"
SMILES_BS = "!"


def _chebi_rows(split, n, max_tgt_tokens=256):
    import csv
    from pathlib import Path
    from transformers import AutoTokenizer
    path = Path(__file__).resolve().parent.parent / "data" / "chebi20" / f"{split}.txt"
    tok = AutoTokenizer.from_pretrained("google/flan-t5-small")
    out = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            smi = r["SMILES"].replace("\\\\", "\\").replace("\\", SMILES_BS)
            if len(tok(smi).input_ids) > max_tgt_tokens:  # drop the 3% longest molecules
                continue
            out.append({"smiles": smi, "desc": r["description"]})
            if n and len(out) >= n:
                break
    return out
_SYL = ["ka", "lo", "mi", "ru", "te", "zo", "ba", "ne", "shi", "vo", "da", "pe", "gu", "ri",
        "xo", "fa", "le", "mu", "yi", "co"]


def make_facts(n: int):
    """Knowledge-injection stress test: n random (agent name -> 4-digit passcode) facts.
    The facts are arbitrary, so nothing can be reused from pre-training: the model must
    *store* n new associations in its trainable parameters (a pure capacity test)."""
    rng = random.Random(0)
    facts, seen = [], set()
    while len(facts) < n:  # name and code drawn together -> the first k facts never change
        nm = "".join(rng.choice(_SYL) for _ in range(3)).capitalize() + " " +              "".join(rng.choice(_SYL) for _ in range(3)).capitalize()
        code = f"{rng.randint(1000, 9999)}"
        if nm not in seen:
            seen.add(nm)
            facts.append({"source": FACTS_PROMPT.format(name=nm), "target": code})
    return facts


def _subsample(ds, n, seed):
    if n is None or n >= len(ds):
        return ds
    return ds.shuffle(seed=seed).select(range(n))


def _dolly_splits():
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    ds = ds.filter(lambda r: r["category"] == "information_extraction").shuffle(seed=1234)
    n = len(ds)  # 1,506 -> fixed 1,206 / 150 / 150
    return {"train": ds.select(range(0, n - 300)), "validation": ds.select(range(n - 300, n - 150)),
            "test": ds.select(range(n - 150, n))}


def load_raw(task: str, split: str, n: int | None, seed: int = 0):
    """Return a list of {"source", "target"[, "refs"]} dicts.

    The training subset is drawn with `seed`; evaluation subsets are fixed.
    """
    if task in ("chebi_gen", "chebi_cap"):
        rows = _chebi_rows(split, n if split != "train" else None)
        if split == "train" and n and n < len(rows):
            random.Random(seed).shuffle(rows)
            rows = rows[:n]
        if task == "chebi_gen":
            return [{"source": CHEBI_GEN_PROMPT.format(text=r["desc"]), "target": r["smiles"]}
                    for r in rows]
        return [{"source": CHEBI_CAP_PROMPT.format(smiles=r["smiles"]), "target": r["desc"]}
                for r in rows]

    if task == "facts":  # memorisation: the test set IS the set of injected facts
        return make_facts(n or 2000)

    if task == "phrasebank":
        ds = load_dataset("atrost/financial_phrasebank", split=split)
        ds = _subsample(ds, n, seed if split == "train" else 0)
        return [{"source": PB_PROMPT.format(text=r["sentence"]),
                 "target": LABELS["phrasebank"][r["label"]]} for r in ds]

    if task == "tfns":
        ds = load_dataset("zeroshot/twitter-financial-news-sentiment", split="validation")
        ds = _subsample(ds, n, 0)
        return [{"source": PB_PROMPT.format(text=r["text"]), "target": TFNS_TO_PB[r["label"]]}
                for r in ds]

    if task == "dolly":
        ds = _subsample(_dolly_splits()[split], n, seed if split == "train" else 0)
        return [{"source": DOLLY_PROMPT.format(instruction=r["instruction"], context=r["context"]),
                 "target": r["response"]} for r in ds]

    if task == "dialogsum":
        ds = load_dataset("knkarthick/dialogsum", split=split)
        if split == "train":
            ds = _subsample(ds, n, seed)
            return [{"source": DS_PROMPT.format(text=r["dialogue"]), "target": r["summary"]}
                    for r in ds]
        # test / validation: group the (up to 3) human references per dialogue
        groups = {}
        for r in ds:
            key = r["id"].rsplit("_", 1)[0] if split == "test" else r["id"]
            g = groups.setdefault(key, {"source": DS_PROMPT.format(text=r["dialogue"]),
                                        "target": r["summary"], "refs": []})
            g["refs"].append(r["summary"])
        rows = list(groups.values())
        return rows[:n] if n else rows

    if task == "agnews":
        if split in ("train", "validation"):
            full = load_dataset("fancyzhx/ag_news", split="train").shuffle(seed=1234)
            val, pool = full.select(range(1000)), full.select(range(1000, len(full)))
            ds = _subsample(val, n, seed) if split == "validation" else _subsample(pool, n, seed)
        else:
            ds = _subsample(load_dataset("fancyzhx/ag_news", split="test"), n, seed=0)
        return [{"source": CLS_PROMPT.format(text=r["text"]), "target": AG_LABELS[r["label"]]}
                for r in ds]

    if task == "cnndm":
        ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split=split)
        ds = _subsample(ds, n, seed if split == "train" else 0)
        return [{"source": SUM_PROMPT.format(text=r["article"]), "target": r["highlights"]}
                for r in ds]

    if task == "bbc":
        ds = load_dataset("SetFit/bbc-news", split="test")
        rows = [r for r in ds if r["label_text"] in BBC_TO_AG]
        random.Random(0).shuffle(rows)
        rows = rows[:n] if n else rows
        return [{"source": CLS_PROMPT.format(text=r["text"]), "target": BBC_TO_AG[r["label_text"]]}
                for r in rows]

    raise ValueError(f"unknown task {task}")


class Seq2SeqCollator:
    def __init__(self, tok, max_src, max_tgt):
        self.tok, self.max_src, self.max_tgt = tok, max_src, max_tgt

    def __call__(self, batch):
        enc = self.tok([b["source"] for b in batch], max_length=self.max_src,
                       truncation=True, padding=True, return_tensors="pt")
        lab = self.tok(text_target=[b["target"] for b in batch], max_length=self.max_tgt,
                       truncation=True, padding=True, return_tensors="pt")["input_ids"]
        lab[lab == self.tok.pad_token_id] = -100
        enc["labels"] = lab
        return enc


def make_loader(rows, tok, task, batch_size, shuffle, seed=0):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(rows, batch_size=batch_size, shuffle=shuffle, generator=g,
                      collate_fn=Seq2SeqCollator(tok, MAX_SRC[task], MAX_TGT[task]),
                      num_workers=0)
