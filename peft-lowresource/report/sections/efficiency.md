### 7.6 Training cost, memory and inference overhead (isolated benchmark)

The wall-clock times in the main tables were measured while several experiments shared the GPU, so they are only indicative. For clean numbers we benchmarked every method **alone on the GPU**:

* **Training:** 30 steps on a fixed batch of 16 × 512-token inputs (bf16).
* **Weight memory:** the bytes actually stored for weights and adapters.
* **Peak training memory.**
* **Batch-1 generation latency (32 tokens):** measured *right after* the plain base model under identical conditions. The overhead percentage therefore cancels out clock and thermal drift.

{{T:Isolated efficiency benchmark}}

![Figure 10. Peak training memory, time per training step and inference latency for each method (Flan-T5-small).](../figures/efficiency_benchmark.png)

| Flan-T5-small | Train ms/step | Peak train MB | Inference overhead vs base (unmerged → merged) |
|---|---|---|---|
| Full FT | 152 | 5,712 | ≈ 0% (it *is* the base architecture) |
| LoRA | 127 (−16%) | 4,377 (−23%) | +27% → **−0.3%** |
| DoRA | 165 (+9%) | 4,765 (−17%) | +95% → **−1.8%** |
| SimplexLoRA | 135 (−11%) | 4,380 (−23%) | +41% → **+8.5%** |
| QLoRA (4-bit) | 163 (+8%) | 4,655 (−19%) | +67% (de-quantization every step) |
| Prefix | **73 (−52%)** | **1,789 (−69%)** | +3.5% |
| Prompt | 125 | 4,159 | +9.1% |
| P-Tuning | 132 | 4,458 | +3.4% |
| (IA)³ | 127 | 4,861 | +20.5% (unmerged) |
| Adapter | 122 | 3,850 | +10.6% (cannot be merged) |

**Findings.**

1. **PEFT saves memory, but much less than the parameter count suggests.** LoRA trains 0.45% of the parameters yet only cuts peak memory by 23%. The saved gradients and Adam states of 77M parameters are about 0.9 GB. The rest of the memory is **activations**, which every method must still store to back-propagate through the frozen network (§3.12).
2. **Prefix-Tuning is by far the cheapest to train** (−52% time, −69% memory). In `peft`'s encoder-decoder implementation the prefix only enters the decoder, so gradients never flow back through the 512-token encoder. This also explains why it is weaker on the input-understanding task (PhraseBank).
3. **Prompt-Tuning and P-Tuning save little memory:** their gradients must reach the input embeddings, through the *whole* network.
4. **Merging removes LoRA's inference cost entirely.** Unmerged adapters add 27–95% latency at batch 1, because each adapted layer launches extra small matrix multiplications, and DoRA also needs a weight normalisation. After merging, LoRA, DoRA and SimplexLoRA run at base-model speed (within −2% to +9%, which is measurement noise). Adapters and prompt methods cannot be merged:
   * soft prompts lengthen the attended sequence (+3–9%);
   * bottleneck adapters add sequential layers (+11%).
5. **Adapter checkpoints are tiny:** LoRA 1.3 MB, (IA)³ 0.13 MB, Prompt 0.08 MB, against 294 MB for a fully fine-tuned Flan-T5-small. One frozen base model can serve many tasks.
