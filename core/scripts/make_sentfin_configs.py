#!/usr/bin/env python3
"""Generate the SEntFiN config family into configs/matrix/. Idempotent.

Names are DATASET-FIRST (sentfin_<method>...) on purpose: the matrix runner
filters on the config name, and the running kernels' ONLY_RE patterns
(^(lora|qlora|fullft|simplexlora)_ etc.) cannot match these — only the
dedicated SEntFiN IPYNB (ONLY_RE="^sentfin_") picks them up, so there is no
cross-kernel duplication.

Grid mirrors make_configs.py exactly (same methods, knobs, seeds, LRs):
  fullft s42; lora/qlora/simplexlora r{1,2} x s{42,43,44} + r{4,8} x s42;
  prefix/prompt/ptuning L{10,20,50,100} s42; adapter m{16,64,256} s42.
  = 40 configs. Dataset settings match phrasebank (short headlines).
"""
import os
import yaml

DS = "sentfin"
DS_SETTINGS = dict(max_input=128, max_output=8, epochs=3)
LR = {"fullft": 1e-4, "lora": 3e-4, "qlora": 3e-4, "simplexlora": 3e-4,
      "prefix": 1e-2, "prompt": 1e-2, "ptuning": 1e-2, "adapter": 1e-4}


def runs():
    yield "fullft", {}, 42
    for r in (1, 2, 4, 8):
        for method in ("lora", "qlora", "simplexlora"):
            seeds = (42, 43, 44) if r in (1, 2) else (42,)
            for s in seeds:
                yield method, {"rank": r}, s
    for L in (10, 20, 50, 100):
        for method in ("prefix", "prompt", "ptuning"):
            yield method, {"prefix_length": L}, 42
    for m in (16, 64, 256):
        yield "adapter", {"bottleneck": m}, 42


def main():
    os.makedirs("configs/matrix", exist_ok=True)
    n = 0
    for method, knob, seed in runs():
        k, v = next(iter(knob.items())) if knob else ("", "")
        name = (f"{DS}_{method}_{k}{v}_s{seed}" if knob
                else f"{DS}_{method}_s{seed}")
        cfg = {"run_name": name, "dataset": DS, "method": method,
               "lr": LR[method], "seed": seed, "batch_size": 16,
               "bf16": False, **DS_SETTINGS, **knob}
        with open(f"configs/matrix/{name}.yaml", "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        n += 1
    print(f"wrote {n} sentfin configs")


if __name__ == "__main__":
    main()
