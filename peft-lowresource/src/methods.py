"""build_model(method, args) -> (model, extras)

Methods
-------
zeroshot       frozen base model, no training (lower baseline)
full           full fine-tuning (upper baseline)
lora           LoRA (Hu et al., 2021) via HF peft
dora           DoRA (Liu et al., 2024) - weight-decomposed LoRA, via peft
lora_custom    our from-scratch LoRA (sanity check vs peft, and SimplexLoRA baseline)
simplex        SimplexLoRA (Shalygin et al., 2026) - learned per-layer ranks
qlora          LoRA on a 4-bit (NF4/FP4) or 8-bit quantised frozen base (Dettmers et al., 2023)
prefix         Prefix-Tuning (Li & Liang, 2021)
prompt         Prompt-Tuning (Lester et al., 2021)
ptuning        P-Tuning (Liu et al., 2021) - prompt encoder (MLP) re-parameterisation
ia3            (IA)^3 (Liu et al., 2022) - learned activation rescaling vectors
adapter        bottleneck adapters (Houlsby et al., 2019 / Pfeiffer et al., 2021)
lora+prefix    combination: LoRA on attention + trainable prefix
lora+adapter   combination: LoRA on attention + FFN bottleneck adapters
"""
from __future__ import annotations

import torch
from transformers import AutoModelForSeq2SeqLM, BitsAndBytesConfig

from .custom_modules import SimplexLoRAController, inject_adapters, inject_lora

PEFT_PROMPT_METHODS = {"prefix", "prompt", "ptuning"}


def _lora_config(args, **extra):
    from peft import LoraConfig, TaskType
    return LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=args.r, lora_alpha=args.alpha,
                      lora_dropout=args.lora_dropout, target_modules=args.target_modules,
                      **extra)


def _prompt_config(method, args, tok, model_cfg=None):
    from peft import (PrefixTuningConfig, PromptEncoderConfig, PromptTuningConfig,
                      PromptTuningInit, TaskType)
    common = dict(task_type=TaskType.SEQ_2_SEQ_LM, num_virtual_tokens=args.num_virtual_tokens)
    if method == "prefix":
        # T5 attention width is num_heads * d_kv, which is NOT d_model for T5-small (6*64=384)
        return PrefixTuningConfig(**common, prefix_projection=bool(args.prefix_projection),
                                  encoder_hidden_size=args.prefix_hidden,
                                  token_dim=model_cfg.num_heads * model_cfg.d_kv,
                                  num_attention_heads=model_cfg.num_heads)
    if method == "prompt":
        return PromptTuningConfig(**common, prompt_tuning_init=PromptTuningInit.TEXT,
                                  prompt_tuning_init_text=args.prompt_init_text,
                                  tokenizer_name_or_path=args.model)
    if method == "ptuning":
        return PromptEncoderConfig(**common, encoder_hidden_size=args.prefix_hidden)
    raise ValueError(method)


def build_model(method: str, args, tok):
    extras = {"controller": None, "uses_peft": False}
    quant = None
    if method == "qlora":
        if args.quant == "int8":
            quant = BitsAndBytesConfig(load_in_8bit=True)
        else:
            quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=args.quant,
                                       bnb_4bit_use_double_quant=bool(args.double_quant),
                                       bnb_4bit_compute_dtype=torch.bfloat16 if args.bf16 else torch.float32)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model, quantization_config=quant,
        device_map={"": 0} if quant is not None else None)
    if quant is None:
        model = model.cuda()

    if method == "full":
        return model, extras
    if method == "zeroshot":
        model.requires_grad_(False)
        return model, extras

    from peft import IA3Config, TaskType, get_peft_model, prepare_model_for_kbit_training

    if method in ("lora", "dora"):
        model = get_peft_model(model, _lora_config(args, use_dora=(method == "dora")))
        extras["uses_peft"] = True
    elif method == "qlora":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        model = get_peft_model(model, _lora_config(args))
        extras["uses_peft"] = True
    elif method in PEFT_PROMPT_METHODS:
        model = get_peft_model(model, _prompt_config(method, args, tok, model.config))
        extras["uses_peft"] = True
    elif method == "ia3":
        model = get_peft_model(model, IA3Config(task_type=TaskType.SEQ_2_SEQ_LM))
        extras["uses_peft"] = True
    elif method in ("lora_custom", "simplex"):
        model.requires_grad_(False)
        layers = inject_lora(model, args.target_modules, args.r, args.alpha, args.lora_dropout)
        if method == "simplex":
            extras["controller"] = SimplexLoRAController(
                layers, r0=args.r, K=args.simplex_K, T=args.simplex_T,
                omega_lr=args.simplex_omega_lr, reg=args.simplex_reg)
    elif method == "adapter":
        model.requires_grad_(False)
        inject_adapters(model, args.bottleneck, args.adapter_placement)
        model.cuda()
    elif method == "lora+adapter":
        model.requires_grad_(False)
        inject_lora(model, args.target_modules, args.r, args.alpha, args.lora_dropout)
        inject_adapters(model, args.bottleneck, "ffn")
        model.cuda()
    elif method == "lora+prefix":
        inject_lora(model, args.target_modules, args.r, args.alpha, args.lora_dropout)
        model = get_peft_model(model, _prompt_config("prefix", args, tok, model.config))  # freezes base
        for n, p in model.named_parameters():
            if "lora_A" in n or "lora_B" in n:
                p.requires_grad_(True)
        extras["uses_peft"] = True
    else:
        raise ValueError(f"unknown method {method}")
    return model, extras


def count_params(model):
    """(trainable, total) - 4-bit params are counted at their logical size."""
    trainable = total = 0
    for p in model.parameters():
        n = p.numel()
        if p.__class__.__name__ == "Params4bit":
            n *= 2
        total += n
        if p.requires_grad:
            trainable += n
    return trainable, total
