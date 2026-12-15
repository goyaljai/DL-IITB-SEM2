"""Build Flan-T5-small with the requested adaptation method.

Arms: fullft | lora | qlora | prefix | prompt | ptuning | adapter | simplexlora
Knobs (config keys): rank (lora/qlora/simplexlora), prefix_length (prefix/prompt/
ptuning = num virtual tokens), bottleneck (adapter width m), modules_to_save.
"""
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, BitsAndBytesConfig
from peft import (LoraConfig, PrefixTuningConfig, PromptTuningConfig,
                  PromptEncoderConfig, get_peft_model,
                  prepare_model_for_kbit_training)

MODEL_ID = "google/flan-t5-small"


def build_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_ID)


def _freeze_all(model):
    for p in model.parameters():
        p.requires_grad_(False)


class BottleneckAdapter(torch.nn.Module):
    """Houlsby/Pfeiffer bottleneck: down-project -> ReLU -> up-project.
    Up-projection zero-init so the adapter starts as identity."""

    def __init__(self, dim, m):
        super().__init__()
        self.down = torch.nn.Linear(dim, m)
        self.act = torch.nn.ReLU()
        self.up = torch.nn.Linear(m, dim)
        torch.nn.init.zeros_(self.up.weight)
        torch.nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return self.up(self.act(self.down(x)))


def _attach_adapters(model, bottleneck):
    """Pfeiffer configuration: one adapter per T5 block, out + adapter(out),
    attached via forward hooks (no surgery on T5 internals)."""
    dim = model.config.d_model

    def make_hook(adapter):
        def hook(module, args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            out = hidden + adapter(hidden)
            return (out,) + output[1:] if isinstance(output, tuple) else out
        return hook

    blocks = list(model.encoder.block) + list(model.decoder.block)
    adapters = []
    for block in blocks:
        ref = next(block.parameters())
        ad = BottleneckAdapter(dim, bottleneck).to(device=ref.device, dtype=ref.dtype)
        block.register_forward_hook(make_hook(ad))
        adapters.append(ad)
    model._peft_adapters = torch.nn.ModuleList(adapters)  # registers params on model
    return len(adapters)


def build_model(cfg):
    method = cfg["method"]
    kwargs = {}
    if method == "qlora":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
        kwargs["device_map"] = "auto"
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID, **kwargs)

    if method == "fullft":
        return model

    if method == "adapter":
        _freeze_all(model)
        _attach_adapters(model, int(cfg.get("bottleneck", 64)))
        for p in model._peft_adapters.parameters():
            p.requires_grad_(True)
        return model

    if method == "qlora":
        model = prepare_model_for_kbit_training(model)

    if method in ("lora", "qlora"):
        r = int(cfg["rank"])
        lcfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05,
                          target_modules=["q", "v"], task_type="SEQ_2_SEQ_LM",
                          modules_to_save=cfg.get("modules_to_save"))
        return get_peft_model(model, lcfg)

    if method == "prefix":
        # Manual implementation (peft's T5 prefix path is broken) — learned
        # virtual tokens per self-attention layer; see methods/prefix_tuning.py
        from src.methods.prefix_tuning import attach_prefix
        attach_prefix(model, int(cfg["prefix_length"]))
        return model

    if method == "prompt":
        pcfg = PromptTuningConfig(num_virtual_tokens=int(cfg["prefix_length"]),
                                  task_type="SEQ_2_SEQ_LM")
        return get_peft_model(model, pcfg)

    if method == "ptuning":
        pcfg = PromptEncoderConfig(num_virtual_tokens=int(cfg["prefix_length"]),
                                   encoder_hidden_size=128,
                                   task_type="SEQ_2_SEQ_LM")
        return get_peft_model(model, pcfg)

    if method == "simplexlora":
        # Stage 1 model: uniform LoRA at start rank r0. src.methods.simplexlora
        # runs the rank search and reallocates adapters before training (train.py).
        r = int(cfg["rank"])
        lcfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05,
                          target_modules=["q", "v"], task_type="SEQ_2_SEQ_LM",
                          modules_to_save=cfg.get("modules_to_save"))
        return get_peft_model(model, lcfg)
    raise ValueError(f"unknown method: {method}")


def trainable_param_count(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
