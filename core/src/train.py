"""Config-driven training entry point.
Usage: python -m src.train --config configs/smoke_lora_dialogsum.yaml
Appends one row to results/results.csv per run (fixed superset schema).

Seed policy: data splits are FIXED (seed 42 inside the loaders) so every run is
evaluated on identical examples; cfg.seed varies training randomness only
(adapter init, shuffling, dropout).
"""
import argparse, csv, os, time
import yaml
import torch
from transformers import (DataCollatorForSeq2Seq, Seq2SeqTrainer,
                          Seq2SeqTrainingArguments, set_seed)

from src.data.loaders import LOADERS
from src.methods.peft_factory import build_model, build_tokenizer, trainable_param_count
from src.costlog import CostLogger, measure_latency
from src.eval import METRICS

# Fixed superset schema: every run writes the same columns (empty where N/A) —
# per-run fieldnames would silently scramble the CSV once a second dataset lands.
BASE_COLS = ["run_name", "dataset", "task", "method", "rank", "prefix_length",
             "lr", "epochs", "seed", "trainable_params", "total_params",
             "train_min", "latency_ms", "peak_gpu_gb", "sec_per_epoch"]
METRIC_COLS = ["macro_f1", "exact_match", "token_f1", "rougeL", "validity"]
ALL_COLS = BASE_COLS + METRIC_COLS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(open(ap.parse_args().config))

    run_seed = cfg.get("seed", 42)
    set_seed(run_seed)  # torch + numpy + python random
    ds, task = LOADERS[cfg["dataset"]]()
    if cfg.get("max_samples"):
        for split in ds:
            ds[split] = ds[split].select(range(min(cfg["max_samples"], len(ds[split]))))

    tok = build_tokenizer()
    max_in, max_out = cfg.get("max_input", 512), cfg.get("max_output", 128)

    def tokenize(ex):
        inp = tok(ex["input_text"], max_length=max_in, truncation=True)
        lab = tok(text_target=ex["target_text"], max_length=max_out, truncation=True)
        inp["labels"] = lab["input_ids"]
        return inp

    tokenized = ds.map(tokenize, batched=False, remove_columns=ds["train"].column_names)

    model = build_model(cfg)
    if cfg["method"] == "simplexlora":
        from src.methods.simplexlora import run_rank_search, allocate_adapters
        print(f"simplexlora: rank search K={cfg.get('sx_K', 5)} T={cfg.get('sx_T', 10)}")
        ranks, omega, names = run_rank_search(
            model, tokenized["train"], tok,
            K=cfg.get("sx_K", 5), T=cfg.get("sx_T", 10),
            lam=cfg.get("sx_lambda", 1.0), batch_size=cfg.get("batch_size", 16))
        allocate_adapters(model, ranks)
        for nm, r in zip(names, ranks):  # log the APPLIED allocation
            print(f"  rank {r:2d}  {nm}")
    n_train, n_total = trainable_param_count(model)
    print(f"trainable={n_train:,} total={n_total:,} ({100*n_train/n_total:.3f}%)")

    fp16 = cfg.get("fp16", False)
    args = Seq2SeqTrainingArguments(
        output_dir=f"runs/{cfg['run_name']}",
        per_device_train_batch_size=cfg.get("batch_size", 16),
        per_device_eval_batch_size=cfg.get("batch_size", 16),
        learning_rate=float(cfg["lr"]),
        num_train_epochs=cfg.get("epochs", 3),
        eval_strategy="epoch", save_strategy="no", report_to=[],
        fp16=fp16, bf16=(not fp16) and cfg.get("bf16", False),
        use_cpu=cfg.get("use_cpu", False),
        seed=run_seed, logging_steps=20,
    )
    cost = CostLogger()
    trainer = Seq2SeqTrainer(
        model=model, args=args, train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=DataCollatorForSeq2Seq(tok, model=model),
        callbacks=[cost], processing_class=tok)

    t0 = time.time()
    trainer.train()
    train_min = round((time.time() - t0) / 60, 2)

    # Final generation on the test split with the run's fixed decoding settings.
    # (Not trainer.predict: no per-epoch validation generation, full control of beams.)
    model.eval()
    device = next(model.parameters()).device
    gen_kwargs = {"max_new_tokens": max_out, **cfg.get("gen", {})}
    pred_texts, bs = [], cfg.get("batch_size", 16)
    for i in range(0, len(ds["test"]), bs):
        batch = ds["test"][i:i + bs]
        ids = tok(batch["input_text"], return_tensors="pt", padding=True,
                  truncation=True, max_length=max_in).to(device)
        with torch.no_grad():
            out = model.generate(**ids, **gen_kwargs)
        pred_texts.extend(p.strip() for p in tok.batch_decode(out, skip_special_tokens=True))
    ref_texts = ds["test"]["target_text"]
    scores = METRICS[task](pred_texts, ref_texts)

    latency_ms = measure_latency(model, tok, ds["test"]["input_text"][:8],
                                 max_new_tokens=max_out, max_input=max_in)

    row = {c: "" for c in ALL_COLS}
    row.update({"run_name": cfg["run_name"], "dataset": cfg["dataset"], "task": task,
                "method": cfg["method"], "rank": cfg.get("rank", ""),
                "prefix_length": cfg.get("prefix_length", ""), "lr": cfg["lr"],
                "epochs": cfg.get("epochs", 3), "seed": run_seed,
                "trainable_params": n_train, "total_params": n_total,
                "train_min": train_min, "latency_ms": latency_ms})
    row.update(cost.summary())
    row.update(scores)
    os.makedirs("results", exist_ok=True)
    path = "results/results.csv"
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ALL_COLS)
        if write_header:
            w.writeheader()
        w.writerow(row)
    print("RESULT:", row)


if __name__ == "__main__":
    main()
