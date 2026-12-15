"""Generate one yaml per run into configs/matrix/. Idempotent.

LR policy: each method family uses the LR its own literature recommends
(fairness = best practice per arm, not identical hyperparameters):
LoRA family 3e-4, fullft 1e-4, prompt family (prefix/prompt/ptuning) 1e-2,
adapter 1e-4.
"""
import os, yaml

DATASETS = {
    "phrasebank": dict(max_input=128, max_output=8, epochs=3),
    "dolly_ie": dict(max_input=512, max_output=64, epochs=3),
    "dialogsum": dict(max_input=512, max_output=128, epochs=3),
}
LR = {"fullft": 1e-4, "lora": 3e-4, "qlora": 3e-4, "simplexlora": 3e-4,
      "prefix": 1e-2, "prompt": 1e-2, "ptuning": 1e-2, "adapter": 1e-4}


def runs():
    for ds in DATASETS:
        yield ds, "fullft", {}, 42
        for r in (1, 2, 4, 8):
            for method in ("lora", "qlora", "simplexlora"):
                seeds = (42, 43, 44) if r in (1, 2) else (42,)
                for s in seeds:
                    yield ds, method, {"rank": r}, s
        for L in (10, 20, 50, 100):
            for method in ("prefix", "prompt", "ptuning"):
                yield ds, method, {"prefix_length": L}, 42
        for m in (16, 64, 256):
            yield ds, "adapter", {"bottleneck": m}, 42


def main():
    os.makedirs("configs/matrix", exist_ok=True)
    n = 0
    for ds, method, knob, seed in runs():
        k, v = next(iter(knob.items())) if knob else ("", "")
        name = (f"{method}_{k}{v}_{ds}_s{seed}" if knob
                else f"{method}_{ds}_s{seed}")
        cfg = {"run_name": name, "dataset": ds, "method": method, "lr": LR[method],
               "seed": seed, "batch_size": 16, "bf16": False, **DATASETS[ds], **knob}
        with open(f"configs/matrix/{name}.yaml", "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        n += 1
    print(f"wrote {n} configs to configs/matrix/")


if __name__ == "__main__":
    main()
