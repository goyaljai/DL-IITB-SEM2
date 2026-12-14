"""Config-driven training entry point.
Usage: python -m src.train --config configs/smoke_lora_dialogsum.yaml
Appends one row to results/results.csv per run."""
import argparse, csv, os, time
import yaml
import torch
from transformers import (DataCollatorForSeq2Seq, Seq2SeqTrainer,
                          Seq2SeqTrainingArguments)

from src.data.loaders import LOADERS
from src.methods.peft_factory import build_model, build_tokenizer, trainable_param_count
from src.costlog import CostLogger, measure_latency
from src.eval import METRICS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(open(ap.parse_args().config))

    torch.manual_seed(cfg.get("seed", 42))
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
    n_train, n_total = trainable_param_count(model)
    print(f"trainable={n_train:,} total={n_total:,} ({100*n_train/n_total:.3f}%)")

    # Fixed decoding per run config — ROUGE comparisons must use identical generation.
    for k, v in cfg.get("gen", {}).items():
        setattr(model.generation_config, k, v)
    args = Seq2SeqTrainingArguments(
        output_dir=f"runs/{cfg['run_name']}",
        per_device_train_batch_size=cfg.get("batch_size", 16),
        per_device_eval_batch_size=cfg.get("batch_size", 16),
        learning_rate=float(cfg["lr"]),
        num_train_epochs=cfg.get("epochs", 3),
        eval_strategy="epoch", save_strategy="no", report_to=[],
        predict_with_generate=True, generation_max_length=max_out,
        fp16=cfg.get("fp16", False), bf16=cfg.get("bf16", True),
        seed=cfg.get("seed", 42), logging_steps=20,
    )
    cost = CostLogger()
    trainer = Seq2SeqTrainer(
        model=model, args=args, train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=DataCollatorForSeq2Seq(tok, model=model),
        callbacks=[cost])

    t0 = time.time()
    trainer.train()
    train_min = round((time.time() - t0) / 60, 2)

    # Generate on the test split and score
    test = tokenized["test"]
    preds = trainer.predict(test).predictions
    preds[preds == -100] = tok.pad_token_id
    pred_texts = [p.strip() for p in tok.batch_decode(preds, skip_special_tokens=True)]
    ref_texts = ds["test"]["target_text"]
    scores = METRICS[task](pred_texts, ref_texts)

    latency_ms = measure_latency(model, tok, ds["test"]["input_text"][:8],
                                 max_new_tokens=max_out)

    row = {"run_name": cfg["run_name"], "dataset": cfg["dataset"], "task": task,
           "method": cfg["method"], "rank": cfg.get("rank", ""),
           "prefix_length": cfg.get("prefix_length", ""), "lr": cfg["lr"],
           "epochs": cfg.get("epochs", 3), "seed": cfg.get("seed", 42),
           "trainable_params": n_train, "total_params": n_total,
           "train_min": train_min, "latency_ms": latency_ms,
           **cost.summary(), **scores}
    os.makedirs("results", exist_ok=True)
    path = "results/results.csv"
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)
    print("RESULT:", row)


if __name__ == "__main__":
    main()
