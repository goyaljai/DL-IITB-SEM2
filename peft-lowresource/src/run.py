"""Single experiment: build -> (train) -> evaluate -> write results/<name>.json

Example:
    python -m src.run --method lora --task agnews --r 8 --name agnews_lora_r8_s42
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from .custom_modules import merge_lora
from .data import TASK_TYPE, load_raw
from .engine import evaluate, latency_ms, score, train
from .methods import build_model, count_params

ROOT = Path(__file__).resolve().parent.parent

# Per-task defaults (train_size None = full training split)
TASK_DEFAULTS = {
    "phrasebank": dict(train_size=None, test_size=None, epochs=5, batch_size=32, eval_batch_size=128),
    "dolly": dict(train_size=None, test_size=None, epochs=5, batch_size=8, eval_batch_size=32),
    "dialogsum": dict(train_size=None, test_size=500, epochs=2, batch_size=16, eval_batch_size=32),
    "agnews": dict(train_size=10000, test_size=None, epochs=3, batch_size=32, eval_batch_size=128),
    "cnndm": dict(train_size=10000, test_size=500, epochs=2, batch_size=16, eval_batch_size=32),
    # LoRA stress test: memorise N random facts (test = the same N facts)
    "facts": dict(train_size=2000, test_size=None, epochs=20, batch_size=32, eval_batch_size=256),
    # LoRA failure case on real data: ChEBI-20 (molecule <-> text), 25,674 train / 1,000 test
    "chebi_gen": dict(train_size=None, test_size=1000, epochs=3, batch_size=16, eval_batch_size=64),
    "chebi_cap": dict(train_size=None, test_size=1000, epochs=3, batch_size=16, eval_batch_size=64),
}
OOD_TASK = {"phrasebank": "tfns", "agnews": "bbc"}
# forgetting probe: evaluate the adapted model on a task it was NOT trained on
CROSS_TASK = {"phrasebank": ("dialogsum", 200), "dolly": ("dialogsum", 200),
              "dialogsum": ("phrasebank", None), "agnews": ("cnndm", 200),
              "cnndm": ("agnews", 1000)}

# Learning rates chosen by the validation sweep in scripts/run_all.py (group "lr")
DEFAULT_LR = {"full": 3e-4, "lora": 1e-3, "dora": 1e-3, "lora_custom": 1e-3, "simplex": 1e-3,
              "qlora": 1e-3, "prefix": 1e-1, "prompt": 3e-1, "ptuning": 3e-3, "ia3": 1e-2,
              "adapter": 1e-3, "lora+prefix": 1e-3, "lora+adapter": 1e-3}


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--task", default="phrasebank", choices=list(TASK_DEFAULTS))
    p.add_argument("--model", default="google/flan-t5-small")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train_size", type=int, default=None, help="default: see TASK_DEFAULTS")
    p.add_argument("--test_size", type=int, default=None)
    p.add_argument("--eval_split", default="test", choices=["test", "validation"])
    p.add_argument("--epochs", type=float, default=None)
    p.add_argument("--min_steps", type=int, default=300)
    p.add_argument("--max_steps", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--eval_batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--warmup_ratio", type=float, default=0.06)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--bf16", type=int, default=1)
    p.add_argument("--num_beams", type=int, default=4)
    p.add_argument("--log_every", type=int, default=50)
    # LoRA family
    p.add_argument("--r", type=int, default=8)
    p.add_argument("--alpha", type=float, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--target_modules", default="q,v")
    p.add_argument("--quant", default="nf4", choices=["nf4", "fp4", "int8"])
    p.add_argument("--double_quant", type=int, default=1)
    # SimplexLoRA
    p.add_argument("--simplex_K", type=int, default=5)
    p.add_argument("--simplex_T", type=int, default=10)
    p.add_argument("--simplex_omega_lr", type=float, default=5.0)
    p.add_argument("--simplex_reg", type=float, default=1e-3)
    # prompt family
    p.add_argument("--num_virtual_tokens", type=int, default=20)
    p.add_argument("--prefix_projection", type=int, default=0)
    p.add_argument("--prefix_hidden", type=int, default=512)
    p.add_argument("--prompt_init_text", default="Read the input carefully and produce the answer:")
    # adapters
    p.add_argument("--bottleneck", type=int, default=64)
    p.add_argument("--adapter_placement", default="ffn", choices=["ffn", "attn_ffn"])
    # extra evaluations
    p.add_argument("--ood", type=int, default=1, help="PhraseBank->Twitter fin. news, AG News->BBC")
    p.add_argument("--cross_task", type=int, default=0, help="forgetting: eval on another task")
    p.add_argument("--latency", type=int, default=1)
    p.add_argument("--also_val", type=int, default=0,
                   help="also score the validation split (used to SELECT rank / prefix length)")
    p.add_argument("--save_adapter", type=int, default=0)
    p.add_argument("--out_dir", default=str(ROOT / "results"))
    a = p.parse_args(argv)
    a.target_modules = a.target_modules.split(",")
    if a.seed != 42:
        a.latency = 0  # efficiency is measured once (seed 42 + benchmark_efficiency.py)
    if a.lr is None:
        a.lr = DEFAULT_LR.get(a.method, 1e-3)
    for k, v in TASK_DEFAULTS[a.task].items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    if a.task == "facts":
        a.test_size = a.train_size  # recall is measured on exactly the injected facts
        a.ood = 0
    return a


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def main(argv=None):
    args = get_args(argv)
    out_path = Path(args.out_dir) / f"{args.name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    test_rows = load_raw(args.task, args.eval_split, args.test_size)
    train_rows = load_raw(args.task, "train", args.train_size, seed=args.seed)

    model, extras = build_model(args.method, args, tok)
    trainable, total = count_params(model)
    log(f"{args.method}: trainable {trainable:,} / {total:,} ({100 * trainable / total:.4f}%)")

    res = {"name": args.name, "config": vars(args), "trainable_params": trainable,
           "total_params": total, "trainable_pct": 100 * trainable / total,
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
           "started": time.strftime("%Y-%m-%d %H:%M:%S")}

    if args.method != "zeroshot":
        res["train"] = train(model, tok, train_rows, args, extras["controller"], log)
        if extras["controller"] is not None:  # ranks changed -> recount
            trainable, _ = count_params(model)
            res.update(trainable_params=trainable, trainable_pct=100 * trainable / total)

    res["test"], preds = evaluate(model, tok, test_rows, args.task, args)
    log(f"test: {res['test']}")
    res["examples"] = [{"source": r["source"][:600], "target": r["target"], "pred": p}
                       for r, p in list(zip(test_rows, preds))[:20]]

    if args.also_val and args.eval_split == "test":
        val_n = 500 if args.task == "dialogsum" else None
        res["val"], _ = evaluate(model, tok, load_raw(args.task, "validation", val_n), args.task, args)
        log(f"val: {res['val']}")

    if args.ood and args.task in OOD_TASK:
        ood = OOD_TASK[args.task]
        res["ood"], _ = evaluate(model, tok, load_raw(ood, "test", None), ood, args)
        res["ood"]["task"] = ood
        log(f"ood {ood}: {res['ood']}")

    if args.cross_task:
        other, n = CROSS_TASK[args.task]
        rows = load_raw(other, "test", n)
        bs = args.eval_batch_size
        args.eval_batch_size = TASK_DEFAULTS[other]["eval_batch_size"]
        res["cross_task"], _ = evaluate(model, tok, rows, other, args)
        res["cross_task"]["task"] = other
        args.eval_batch_size = bs
        log(f"cross-task ({other}): {res['cross_task']}")

    if args.save_adapter:
        save_dir = ROOT / "checkpoints" / args.name
        if extras["uses_peft"]:
            model.save_pretrained(save_dir)
        else:
            save_dir.mkdir(parents=True, exist_ok=True)
            # full FT -> whole model; custom PEFT -> only the trainable (adapter) tensors
            keep = {n for n, p in model.named_parameters() if p.requires_grad}
            torch.save({k: v for k, v in model.state_dict().items()
                        if args.method == "full" or k in keep}, save_dir / "model.pt")

    if args.latency:
        res["latency_ms"] = latency_ms(model, tok, test_rows, args.task, args)
        if args.method in ("lora", "dora", "lora_custom", "simplex"):
            if extras["uses_peft"]:
                model = model.merge_and_unload()
            else:
                merge_lora(model)
            res["latency_ms_merged"] = latency_ms(model, tok, test_rows, args.task, args)
            # merged model must give identical predictions
            merged_res, _ = evaluate(model, tok, test_rows[:200], args.task, args)
            res["merged_check"] = merged_res
            res["unmerged_check"] = score(preds[:200], test_rows[:200], args.task)
        log(f"latency {res.get('latency_ms'):.2f} ms, merged {res.get('latency_ms_merged')}")

    res["peak_total_mem_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
    res["log"] = log_lines
    out_path.write_text(json.dumps(res, indent=1))

    log(f"saved {out_path}")


if __name__ == "__main__":
    sys.exit(main())
