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


def measure_latency(model, tokenizer, samples, max_new_tokens=64, max_input=None,
                    device=None):
    """Mean generation latency (ms/sample), same truncation as train/eval,
    with one warm-up call excluded from the timing."""
    if device is None:
        device = next(model.parameters()).device  # follow the model (cuda/mps/cpu)
    device = str(device).split(":")[0] if str(device).startswith("cuda") else device
    model.eval()
    tok_kw = {"return_tensors": "pt"}
    if max_input:
        tok_kw.update({"max_length": max_input, "truncation": True})

    def _gen(text):
        ids = tokenizer(text, **tok_kw).to(device)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        model.generate(**ids, max_new_tokens=max_new_tokens)
        if device == "cuda":
            torch.cuda.synchronize()
        return (time.time() - t0) * 1000

    times = []
    with torch.no_grad():
        for i, text in enumerate(samples):
            t = _gen(text)
            if i > 0:  # first call is CUDA/kernel warm-up — exclude
                times.append(t)
    return round(sum(times) / max(len(times), 1), 1)
