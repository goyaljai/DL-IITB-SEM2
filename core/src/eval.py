"""Task metrics: macro-F1 (classification), EM/token-F1 (extraction),
ROUGE-L (summarization), RDKit validity/exact-match (text2smiles)."""
import re
from collections import Counter


def _norm(s):
    return re.sub(r"\s+", " ", s.strip().lower())


def macro_f1(preds, refs, labels=("negative", "neutral", "positive")):
    from sklearn.metrics import f1_score
    def to_label(p):
        p = _norm(p)
        for lab in labels:
            if lab in p:
                return lab
        return "__invalid__"  # unparseable: wrong for every class — never free credit
    y_pred = [to_label(p) for p in preds]
    y_true = [to_label(r) for r in refs]
    return {"macro_f1": f1_score(y_true, y_pred, labels=list(labels),
                                 average="macro", zero_division=0)}


def _f1(pred, ref):
    p, r = _norm(pred).split(), _norm(ref).split()
    common = Counter(p) & Counter(r)
    n = sum(common.values())
    if n == 0:
        return 0.0
    prec, rec = n / max(len(p), 1), n / max(len(r), 1)
    return 2 * prec * rec / (prec + rec)


def em_token_f1(preds, refs):
    em = [float(_norm(p) == _norm(r)) for p, r in zip(preds, refs)]
    f1 = [_f1(p, r) for p, r in zip(preds, refs)]
    return {"exact_match": sum(em) / len(em), "token_f1": sum(f1) / len(f1)}


def rouge_l(preds, refs):
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    vals = [sc.score(r, p)["rougeL"].fmeasure for p, r in zip(preds, refs)]
    return {"rougeL": sum(vals) / len(vals)}


def smiles_metrics(preds, refs):
    """Validity (RDKit-parseable) and exact match after canonicalization."""
    from rdkit import Chem
    valid, exact = 0, 0
    for p, r in zip(preds, refs):
        p = p.strip()
        if not p:
            continue  # empty string parses as a valid empty Mol in RDKit — exclude
        mp = Chem.MolFromSmiles(p)
        if mp is not None and mp.GetNumAtoms() > 0:
            valid += 1
            mr = Chem.MolFromSmiles(r.strip())
            if mr is not None and Chem.MolToSmiles(mp) == Chem.MolToSmiles(mr):
                exact += 1
    n = len(preds)
    return {"validity": valid / n, "exact_match": exact / n}


METRICS = {"classification": macro_f1, "extraction": em_token_f1,
           "summarization": rouge_l, "text2smiles": smiles_metrics}
