### 7.5 Adapters, low-resource regime and generalization

**Adapter placement and size** (PhraseBank, seed 42, Macro-F1):

| Configuration | Trainable params | Macro-F1 |
|---|---|---|
| bottleneck 8, after FFN | 139k (0.18%) | 80.7 |
| bottleneck 64, after FFN (Pfeiffer-style, default) | 1.06M (1.36%) | 82.2 |
| bottleneck 64, after attention **and** FFN (Houlsby-style) | 2.64M (3.4%) | 83.0 |
| bottleneck 256, after FFN | 4.21M (5.2%) | **83.6** |
| *Full fine-tuning (reference)* | *77M* | *82.8 (seed 42)* |

* **Bigger adapters help slightly.** The 256-bottleneck adapter (5% of the parameters) even edges past full fine-tuning on this seed.
* **Houlsby placement** (adapters after attention and after the FFN) gains +0.8 over the single FFN adapter, at 2.5× the parameters.
* **This matches Pfeiffer et al. (2021):** one adapter after the FFN captures most of the benefit.

{{SECTION:adapter_ds}}

**Training with very little data.** Each low-data run still trains for at least 300 optimizer steps, so small datasets are not under-trained. The full-data point is the seed-42 run from §7.1.

![Figure 9. Test score vs. number of training examples (log scale; dashed = zero-shot).](../figures/low_data_regime.png)

| PhraseBank Macro-F1 | 50 | 100 | 500 | 1,000 | 3,100 (all) |
|---|---|---|---|---|---|
| Full FT | 71.2 | 74.5 | 79.0 | 82.1 | 82.8 |
| LoRA | 71.3 | 73.1 | 77.6 | 80.2 | 81.9 |
| SimplexLoRA | 67.2 | 72.1 | **79.7** | 80.2 | 81.8 |
| (IA)³ | **72.0** | **75.4** | 78.4 | 78.3 | 79.9 |
| Adapter | 65.5 | 71.1 | 79.4 | **82.1** | 82.2 |
| Prefix | 65.8 | 74.0 | 75.3 | 74.3 | 77.7 |
| Prompt | 40.1 | 24.5 | 26.1 | 34.0 | 51.5 |

| Dolly-IE token-F1 / DialogSum ROUGE-L | 100 / 500 | 500 / 2,000 | all (1,206 / 12,460) |
|---|---|---|---|
| Full FT | 39.1 / 37.0 | 39.3 / 37.8 | 43.5 / 39.4 |
| LoRA | 38.8 / 36.2 | 37.1 / 35.9 | 39.4 / 37.3 |
| Prefix | 31.7 / 34.3 | 32.5 / 35.4 | 34.4 / 35.5 |
| Adapter | – / 36.3 | – / 35.8 | 40.6 / 38.1 |

**Findings.**

1. **With very little data, PEFT matches or beats full fine-tuning.**
   * **50 PhraseBank examples:** (IA)³ (72.0) and LoRA (71.3) equal or beat full FT (71.2).
   * **100 examples:** (IA)³ is best (75.4 vs 74.5).
   * **500 examples:** SimplexLoRA (79.7) and the Adapter (79.4) beat full FT (79.0).

   This is the low-resource advantage reported by Li & Liang (2021) and Liu et al. (2022, (IA)³). Fewer trainable parameters overfit less when labels are scarce.
2. **The gap to full fine-tuning opens up as data grows.** On Dolly-IE, LoRA is only 0.3 F1 behind full FT with 100 examples but 4.1 behind with all 1,206. Full fine-tuning can use more data; a rank-8 update saturates earlier.
3. **(IA)³ is the best choice under ~200 examples but plateaus** (78–80). Adapters and LoRA keep improving with more data.
4. **Prefix-Tuning is competitive only at about 100 examples** (74.0 vs full 74.5 on PhraseBank). We therefore only partly reproduce Li & Liang's low-data claim, consistent with our model being much smaller than GPT-2/BART-large.
5. **Prompt-Tuning fails in the low-data regime** (24–40 Macro-F1). Its 20-token input prompt cannot be learned reliably from tens of examples on a 77M model.
6. **The curves are not perfectly monotonic.** For example, Dolly LoRA scores 38.8 at 100 examples but 37.1 at 500, and the DialogSum adapter 36.3 vs 35.8. With 150 Dolly test examples and 1 seed per point, differences of about 1–2 points are within noise.

**Forgetting and out-of-domain generalization** were analysed in §7.1 (Figures 2–3). The main points:

* **PEFT does not automatically prevent forgetting.** It depends on the method and the task pair: (IA)³ and P-Tuning forget least, while adapters can collapse to the training label space.
* **Out of domain, all LoRA-family and adapter methods match full fine-tuning** on financial tweets (65–67 Macro-F1).
