"""Per-run cost logging: trainable params, peak GPU mem, time/epoch, latency."""
import time
import torch
from transformers import TrainerCallback


class CostLogger(TrainerCallback):
    def __init__(self):
        self.epoch_times = []
        self._t0 = None

    def on_epoch_begin(self, args, state, control, **kw):
        self._t0 = time.time()

    def on_epoch_end(self, args, state, control, **kw):
        if self._t0 is not None:
            self.epoch_times.append(time.time() - self._t0)

    def summary(self):
        peak_gb = (torch.cuda.max_memory_allocated() / 1e9
                   if torch.cuda.is_available() else 0.0)
        return {"peak_gpu_gb": round(peak_gb, 3),
                "sec_per_epoch": [round(t, 1) for t in self.epoch_times]}


def measure_latency(model, tokenizer, samples, max_new_tokens=64, device=None):
    """Mean generation latency (ms/sample) on a handful of inputs."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    times = []
    with torch.no_grad():
        for text in samples:
            ids = tokenizer(text, return_tensors="pt").to(device)
            torch.cuda.synchronize() if device == "cuda" else None
            t0 = time.time()
            model.generate(**ids, max_new_tokens=max_new_tokens)
            torch.cuda.synchronize() if device == "cuda" else None
            times.append((time.time() - t0) * 1000)
    return round(sum(times) / max(len(times), 1), 1)
