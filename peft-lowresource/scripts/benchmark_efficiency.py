"""Clean efficiency benchmark (run ALONE on the GPU, after the experiment grid).

For every method: ms per training step, peak training memory, adapter checkpoint size
and batch-1 inference latency (unmerged and, for LoRA-style methods, merged).
Uses a fixed batch from CNN/DailyMail (bs 16, 512 src / 128 tgt tokens) so that
compute is dominated by the model, not the data.

    python scripts/benchmark_efficiency.py  ->  results_bench/efficiency.json
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src  # noqa: F401
import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.custom_modules import merge_lora
from src.data import Seq2SeqCollator, load_raw
from src.methods import build_model, count_params
from src.run import DEFAULT_LR, get_args

METHODS = [("google/flan-t5-small", m) for m in
           ["full", "lora", "dora", "simplex", "qlora", "prefix", "prompt", "ptuning", "ia3",
            "adapter", "lora+prefix", "lora+adapter"]]
METHODS += [("google/flan-t5-base", m) for m in ["full", "lora", "qlora"]]
METHODS += [("google/flan-t5-base", "qlora_int8")]


def bench(model_name, method, rows, n_steps=30, warm=5):
    quant = "nf4"
    if method == "qlora_int8":
        method, quant = "qlora", "int8"
    args = get_args(["--name", "bench", "--method", method, "--task", "cnndm",
                     "--model", model_name, "--quant", quant])
    tok = AutoTokenizer.from_pretrained(model_name)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model, extras = build_model(method, args, tok)
    # bytes actually stored for weights + adapters (4-bit params are packed 2 per byte)
    weights_mb = (sum(p.numel() * p.element_size() for p in model.parameters()) +
                  sum(b.numel() * b.element_size() for b in model.buffers())) / 2 ** 20
    if extras["controller"] is not None:  # SimplexLoRA: benchmark the phase-4 model
        extras["controller"].finalize()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=DEFAULT_LR.get(method, 1e-3))
    batch = Seq2SeqCollator(tok, 512, 128)(rows[:16])
    batch = {k: v.cuda() for k, v in batch.items()}
    times = []
    for i in range(warm + n_steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**batch).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        if i >= warm:
            times.append(time.perf_counter() - t0)
    trainable, total = count_params(model)
    res = {"model": model_name.split("/")[-1], "method": method + ("_int8" if quant == "int8" else ""),
           "ms_per_step": 1000 * float(np.median(times)),
           "peak_train_mem_mb": torch.cuda.max_memory_allocated() / 2 ** 20,
           "trainable_params": trainable, "trainable_pct": 100 * trainable / total,
           "checkpoint_mb": trainable * 4 / 2 ** 20, "weights_mb": weights_mb}

    model.eval()
    del opt
    torch.cuda.empty_cache()

    @torch.no_grad()
    def lat(m):
        ts = []
        for j, r in enumerate(rows[16:16 + 23]):
            enc = tok([r["source"]], max_length=512, truncation=True, return_tensors="pt").to("cuda")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                m.generate(**enc, max_new_tokens=32, min_new_tokens=32)
            torch.cuda.synchronize()
            if j >= 3:
                ts.append(time.perf_counter() - t0)
        return 1000 * float(np.median(ts))

    # reference: the plain base model, measured right before, under the same GPU conditions
    base = AutoModelForSeq2SeqLM.from_pretrained(model_name).cuda().eval()
    res["latency_base_ms"] = lat(base)
    del base
    torch.cuda.empty_cache()
    res["latency_ms"] = lat(model)
    res["latency_overhead_pct"] = 100 * (res["latency_ms"] / res["latency_base_ms"] - 1)
    if method in ("lora", "dora", "simplex"):
        if extras["uses_peft"]:
            model = model.merge_and_unload()
        else:
            merge_lora(model)
        res["latency_ms_merged"] = lat(model)
        res["latency_merged_overhead_pct"] = 100 * (res["latency_ms_merged"] /
                                                    res["latency_base_ms"] - 1)
    del model
    torch.cuda.empty_cache()
    print(res, flush=True)
    return res


def main():
    rows = load_raw("cnndm", "test", 64)
    out = [bench(mn, m, rows) for mn, m in METHODS]
    d = ROOT / "results_bench"
    d.mkdir(exist_ok=True)
    (d / "efficiency.json").write_text(json.dumps(out, indent=1))
    print("wrote results_bench/efficiency.json")


if __name__ == "__main__":
    main()
