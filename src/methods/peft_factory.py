"""Build Flan-T5-small with the requested adaptation method."""
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, PrefixTuningConfig, get_peft_model, prepare_model_for_kbit_training

MODEL_ID = "google/flan-t5-small"


def build_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_ID)


def build_model(cfg):
    method = cfg["method"]
    quant = method == "qlora"
    kwargs = {}
    if quant:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
        kwargs["device_map"] = "auto"
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID, **kwargs)
    if method == "fullft":
        return model
    if quant:
        model = prepare_model_for_kbit_training(model)
    if method in ("lora", "qlora"):
        r = int(cfg["rank"])
        lcfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05,
                          target_modules=["q", "v"], task_type="SEQ_2_SEQ_LM",
                          modules_to_save=cfg.get("modules_to_save"))
        return get_peft_model(model, lcfg)
    if method == "prefix":
        pcfg = PrefixTuningConfig(num_virtual_tokens=int(cfg["prefix_length"]),
                                  task_type="SEQ_2_SEQ_LM")
        return get_peft_model(model, pcfg)
    if method == "simplexlora":
        raise NotImplementedError(
            "SimplexLoRA port pending — see github.com/wrnnnn/SimplexLoRA; "
            "plan: rank search (K x T steps, simplex projection) then plain LoRA "
            "with per-layer resized ranks.")
    raise ValueError(f"unknown method: {method}")


def trainable_param_count(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
