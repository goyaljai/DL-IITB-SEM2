### 7.3 Quantization and QLoRA

QLoRA was first evaluated at matched rank on Flan-T5-small in the main tables ("QLoRA-4bit" row). To study quantization where weights are a larger share of memory, we repeated it on **Flan-T5-base (248M)**:

* LoRA on an unquantized fp32 base;
* LoRA on an 8-bit (LLM.int8) base;
* QLoRA with a 4-bit NF4 or FP4 base, with and without double quantization (DQ);
* full fine-tuning.

{{T:Quantization on Flan-T5-base}}

![Figure 7. Flan-T5-base: task score per quantization variant (dashed line = zero-shot) and peak training memory.](../figures/quantization_qlora.png)

| Flan-T5-base (isolated benchmark) | Weight memory | Peak train memory | Train ms/step | Inference overhead vs base |
|---|---|---|---|---|
| Full FT (fp32 weights, bf16 compute) | 944 MB | 15,174 MB | 497 | ≈ 0% |
| LoRA, fp32 base | 948 MB | 11,450 MB | 377 | +30% (merged: +5.5%) |
| **QLoRA, NF4 + DQ** | **412 MB (−56%)** | 12,160 MB | 418 (+11%) | +86% |
| LoRA, INT8 base | 489 MB (−48%) | 14,034 MB | 567 (+51%) | +264% |

**Findings.**

1. **4-bit NF4 does not hurt quality.**
   * PhraseBank: NF4 + DQ (85.9 Macro-F1) ≥ fp32-base LoRA (85.2), and within 0.6 of full fine-tuning (86.5).
   * DialogSum: NF4 equals fp32-base LoRA (40.5 vs 40.5 ROUGE-L).
   * Dolly-IE: NF4 loses 0.9 token-F1 (51.3 vs 52.2).

   This confirms Dettmers et al.: NF4 + LoRA recovers 16-bit LoRA quality.
2. **NF4 > FP4.** FP4 is the weakest 4-bit variant (84.9). NF4's normal-quantile levels fit the weight distribution better, as the QLoRA paper argues.
3. **Double quantization costs nothing:** 85.9 with DQ vs 85.9 without. At 248M parameters, the 0.37 bits/parameter it saves is under 12 MB.
4. **4-bit storage cuts weight memory by 56%, but not peak training memory.**
   * Weights: 944 → 412 MB.
   * Peak training memory is *higher* with QLoRA (12.2 vs 11.5 GB). At this scale activations dominate, and bitsandbytes allocates temporary de-quantized weight buffers. `prepare_model_for_kbit_training` also keeps layer norms, embeddings and T5's `wo` projections in fp32.
   * QLoRA's memory win only appears when the **weights** dominate, i.e. for multi-billion-parameter models, which is exactly the regime of the original paper (65B on a 48 GB GPU). For a model of our size it is not needed.
5. **Quantization costs speed.** NF4 de-quantizes every weight on every forward and backward pass: +11% per training step and +86% latency (its weights cannot be merged into the 4-bit base without de-quantizing). LLM.int8 is the slowest (+51% per step, +264% latency) because of its mixed-precision outlier decomposition.
6. **The bigger model helps more than any PEFT choice.** Flan-T5-base + QLoRA (85.9 PhraseBank, 40.5 DialogSum, 51.3 Dolly-IE) clearly beats Flan-T5-small full fine-tuning (83.2, 39.4, 44.3). It does so with 0.36% trainable parameters and a smaller weight footprint (412 MB vs 294 MB + gradients + Adam states for the small model). This is the practical argument for QLoRA: it lets a bigger model fit the same hardware.
