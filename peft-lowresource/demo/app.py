"""Viva demo: zero-shot Flan-T5-small vs PEFT-adapted versions, side by side.

    python demo/app.py          ->  http://127.0.0.1:7860

Loads the adapters saved by the main Financial PhraseBank runs
(checkpoints/main_phrasebank_<method>_s42). Any missing checkpoint is skipped.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src  # noqa: F401  (sets env vars)
import gradio as gr
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.data import DS_PROMPT, PB_PROMPT

MODEL = "google/flan-t5-small"
tok = AutoTokenizer.from_pretrained(MODEL)
CK = ROOT / "checkpoints"


def load_variant(method):
    base = AutoModelForSeq2SeqLM.from_pretrained(MODEL)
    if method == "zeroshot":
        return base.cuda().eval()
    d = CK / f"main_phrasebank_{method}_s42"
    if method == "full" and (d / "model.pt").exists():
        base.load_state_dict(torch.load(d / "model.pt"))
        return base.cuda().eval()
    if (d / "adapter_config.json").exists():
        from peft import PeftModel
        return PeftModel.from_pretrained(base.cuda(), d).eval()
    return None


VARIANTS = {}
for m in ["zeroshot", "full", "lora", "dora", "prefix", "prompt", "ptuning", "ia3"]:
    try:
        v = load_variant(m)
        if v is not None:
            VARIANTS[m] = v
    except Exception as e:  # incompatible / missing checkpoint -> skip
        print("skip", m, e)
print("loaded:", list(VARIANTS))


@torch.no_grad()
def run(text, task):
    is_cls = task == "Financial sentiment (trained task)"
    prompt = (PB_PROMPT if is_cls else DS_PROMPT).format(text=text)
    enc = tok([prompt], return_tensors="pt", truncation=True,
              max_length=128 if is_cls else 512).to("cuda")
    kw = (dict(max_new_tokens=4) if is_cls
          else dict(max_new_tokens=96, num_beams=4, no_repeat_ngram_size=3))
    rows = []
    for name, model in VARIANTS.items():
        out = model.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], **kw)
        rows.append([name, tok.decode(out[0], skip_special_tokens=True)])
    return rows


EX = "Operating profit rose to EUR 13.1 mn from EUR 8.7 mn in the corresponding period in 2007."
demo = gr.Interface(
    fn=run,
    inputs=[gr.Textbox(lines=6, label="Input text", value=EX),
            gr.Radio(["Financial sentiment (trained task)", "Dialogue summary (forgetting check)"],
                     value="Financial sentiment (trained task)", label="Task")],
    outputs=gr.Dataframe(headers=["method", "output"], wrap=True),
    title="Low-resource adaptation of Flan-T5-small: Full FT vs LoRA vs Prefix vs Prompt vs (IA)³",
    description="All adapters were trained on Financial PhraseBank. The dialogue-summary option shows "
                "how much each method changed the model on a task it was NOT trained on "
                "(catastrophic forgetting). Paste a dialogue like '#Person1#: ... #Person2#: ...'.")

if __name__ == "__main__":
    demo.launch()
