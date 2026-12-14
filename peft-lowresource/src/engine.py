"""Training loop + evaluation shared by every method (one loop = fair comparison)."""
from __future__ import annotations

import math
import re
import string
import time
from collections import Counter

import numpy as np
import torch
from rouge_score import rouge_scorer
from sklearn.metrics import accuracy_score, f1_score
from transformers import get_linear_schedule_with_warmup

from .data import LABELS, MAX_SRC, MAX_TGT, TASK_TYPE, make_loader


def _trainable(model):
    return [p for p in model.parameters() if p.requires_grad]


def _make_opt(model, lr, wd, total_steps, warmup_ratio):
    opt = torch.optim.AdamW(_trainable(model), lr=lr, weight_decay=wd)
    sched = get_linear_schedule_with_warmup(opt, int(warmup_ratio * total_steps), total_steps)
    return opt, sched


def _infinite(loader):
    while True:
        for b in loader:
            yield b


def train(model, tok, rows, args, controller=None, log=print):
    """Returns dict with loss curve, wall time, peak memory, throughput."""
    loader = make_loader(rows, tok, args.task, args.batch_size, shuffle=True, seed=args.seed)
    steps = int(max(args.min_steps, math.ceil(len(rows) / args.batch_size) * args.epochs))
    if args.max_steps:
        steps = min(steps, args.max_steps)
    it = _infinite(loader)
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=bool(args.bf16))
    model.train()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()
    curve, seen = [], 0
    out = {}

    def step_on(batch, opts, extra_loss=None):
        batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
        with torch.autocast(**amp):
            loss = model(**batch).loss
        if extra_loss is not None:
            loss = loss + extra_loss()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(_trainable(model), args.max_grad_norm)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        return loss.item(), batch["input_ids"].shape[0]

    # ---------------- SimplexLoRA rank search (phases 1-3, repeated K times)
    if controller is not None:
        for k in range(controller.K):
            opt = torch.optim.AdamW(_trainable(model), lr=args.lr, weight_decay=args.weight_decay)
            w_opt = controller.omega_optimizer()
            for _ in range(controller.T):
                l, n = step_on(next(it), [opt, w_opt], controller.reg_loss)
                seen += n
            ranks = controller.project_and_reallocate()
            log(f"[simplex] round {k + 1}/{controller.K}: ranks min={min(ranks)} "
                f"max={max(ranks)} sum={sum(ranks)} (budget {controller.n * controller.r0})")
        controller.finalize()  # phase 4: omega = 1, re-init adapters, standard LoRA
        out["simplex_history"] = controller.history
        out["simplex_rank_profile"] = controller.rank_profile()
        out["simplex_search_steps"] = controller.K * controller.T

    # ---------------- standard training
    opt, sched = _make_opt(model, args.lr, args.weight_decay, steps, args.warmup_ratio)
    running = []
    for s in range(1, steps + 1):
        l, n = step_on(next(it), [opt])
        sched.step()
        seen += n
        running.append(l)
        if s % args.log_every == 0 or s == steps:
            curve.append((s, float(np.mean(running))))
            log(f"step {s}/{steps} loss {np.mean(running):.4f}")
            running = []
        if not math.isfinite(l):
            log("non-finite loss, stopping")
            out["diverged"] = True
            break
    torch.cuda.synchronize()
    wall = time.time() - t0
    out.update(train_steps=steps, train_time_s=wall, samples_per_s=seen / wall,
               peak_train_mem_mb=torch.cuda.max_memory_allocated() / 2 ** 20, loss_curve=curve)
    return out


# ------------------------------------------------------------------- evaluation
_norm = lambda s: re.sub(r"\s+", " ", s.strip().lower())


def _to_label(pred, labels):
    p = _norm(pred)
    lab_norm = {_norm(l): l for l in labels}
    if p in lab_norm:
        return lab_norm[p]
    for k, v in lab_norm.items():  # lenient prefix match ("sci/tech news" -> Sci/Tech)
        if p.startswith(k) or (len(p) >= 3 and k.startswith(p)):
            return v
    return "INVALID"


def _squad_norm(s):
    """SQuAD answer normalisation: lower, strip punctuation/articles/extra spaces."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _token_f1(pred, ref):
    p, r = _squad_norm(pred).split(), _squad_norm(ref).split()
    common = Counter(p) & Counter(r)
    same = sum(common.values())
    if not p or not r:
        return float(p == r)
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(r)
    return 2 * prec * rec / (prec + rec)


@torch.no_grad()
def generate(model, tok, rows, task, args, n_beams=None):
    model.eval()
    is_cls = TASK_TYPE[task] == "cls"
    bs = args.eval_batch_size
    preds = []
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=bool(args.bf16))
    for i in range(0, len(rows), bs):
        chunk = rows[i:i + bs]
        enc = tok([r["source"] for r in chunk], max_length=MAX_SRC[task], truncation=True,
                  padding=True, return_tensors="pt").to("cuda")
        gen_kw = dict(max_new_tokens=MAX_TGT[task])
        if TASK_TYPE[task] == "sum":
            gen_kw.update(num_beams=n_beams or args.num_beams, no_repeat_ngram_size=3,
                          early_stopping=True)
        with torch.autocast(**amp):
            out = model.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                                 **gen_kw)
        preds += tok.batch_decode(out, skip_special_tokens=True)
    return preds


def _sent_split(t):
    return "\n".join(s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s)


def score(preds, rows, task):
    kind = TASK_TYPE[task]
    if kind == "cls":
        labels = LABELS[task]
        y_true = [r["target"] for r in rows]
        y_pred = [_to_label(p, labels) for p in preds]
        return {"accuracy": accuracy_score(y_true, y_pred),
                "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro"),
                "invalid_rate": float(np.mean([p == "INVALID" for p in y_pred]))}
    if kind == "mol":
        return score_molecules(preds, [r["target"] for r in rows])
    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL", "rougeLsum"], use_stemmer=True)
    if kind == "ext":
        f1 = [_token_f1(p, r["target"]) for p, r in zip(preds, rows)]
        em = [float(_squad_norm(p) == _squad_norm(r["target"])) for p, r in zip(preds, rows)]
        rl = [sc.score(r["target"], p)["rougeL"].fmeasure for p, r in zip(preds, rows)]
        return {"token_f1": 100 * float(np.mean(f1)), "exact_match": 100 * float(np.mean(em)),
                "rougeL": 100 * float(np.mean(rl)),
                "avg_answer_words": float(np.mean([len(p.split()) for p in preds]))}
    keys = ["rouge1", "rouge2", "rougeL", "rougeLsum"]
    agg = {k: [] for k in keys}
    avg = {k: [] for k in keys}
    for p, r in zip(preds, rows):
        refs = r.get("refs") or [r["target"]]
        # multi-reference ROUGE: best match among the human references (DialogSum has 3)
        s = sc.score_multi([_sent_split(x) for x in refs], _sent_split(p))
        for k in agg:
            agg[k].append(s[k].fmeasure)
        # DialogSum paper protocol: score against each reference separately, then average
        per_ref = [sc.score(_sent_split(x), _sent_split(p)) for x in refs]
        for k in avg:
            avg[k].append(float(np.mean([pr[k].fmeasure for pr in per_ref])))
    res = {k: 100 * float(np.mean(v)) for k, v in agg.items()}
    res.update({f"{k}_avgref": 100 * float(np.mean(v)) for k, v in avg.items()})
    res["avg_summary_words"] = float(np.mean([len(p.split()) for p in preds]))
    return res


def score_molecules(preds, targets):
    """Text-to-molecule metrics (as in MolT5): validity, exact match after RDKit
    canonicalisation, and Morgan-fingerprint (r=2) Tanimoto similarity (0 if invalid)."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    valid, exact, sim, exact_str = [], [], [], []
    for p, t in zip(preds, targets):
        p, t = p.strip().replace("!", "\\"), t.replace("!", "\\")  # undo the backslash mapping
        mp, mt = Chem.MolFromSmiles(p) if p else None, Chem.MolFromSmiles(t)
        exact_str.append(float(p == t))
        if mp is None or mt is None or mp.GetNumAtoms() == 0:  # empty output is not a molecule
            valid.append(0.0); exact.append(0.0); sim.append(0.0)
            continue
        valid.append(1.0)
        exact.append(float(Chem.MolToSmiles(mp) == Chem.MolToSmiles(mt)))
        sim.append(DataStructs.TanimotoSimilarity(gen.GetFingerprint(mp), gen.GetFingerprint(mt)))
    return {"exact_match": 100 * float(np.mean(exact)), "validity": 100 * float(np.mean(valid)),
            "morgan_sim": 100 * float(np.mean(sim)), "exact_string": 100 * float(np.mean(exact_str))}


def evaluate(model, tok, rows, task, args):
    t0 = time.time()
    preds = generate(model, tok, rows, task, args)
    res = score(preds, rows, task)
    res["eval_time_s"] = time.time() - t0
    return res, preds


@torch.no_grad()
def latency_ms(model, tok, rows, task, args, n=16):
    """Mean batch-size-1 generation latency (ms / example) - the deployment-time cost."""
    model.eval()
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=bool(args.bf16))
    is_cls = TASK_TYPE[task] == "cls"
    times = []
    for j, r in enumerate(rows[:n + 3]):
        enc = tok([r["source"]], max_length=MAX_SRC[task], truncation=True,
                  return_tensors="pt").to("cuda")
        # fixed-length decode so latency measures model cost, not output length
        kw = dict(max_new_tokens=4 if is_cls else 32, min_new_tokens=4 if is_cls else 32)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast(**amp):
            model.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], **kw)
        torch.cuda.synchronize()
        if j >= 3:  # warm-up
            times.append(time.perf_counter() - t0)
    return 1000 * float(np.mean(times))
