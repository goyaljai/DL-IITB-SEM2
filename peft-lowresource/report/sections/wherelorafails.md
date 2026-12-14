### 7.7 Where LoRA does *not* work well

A one-sided report that only shows LoRA succeeding would be misleading, so we collect the cases in our own data where LoRA (and PEFT in general) falls short.

1. **Knowledge- or skill-heavy tasks with little data (Dolly-IE).** LoRA is **4.2 token-F1 below full fine-tuning** (40.1 vs 44.3), the largest gap of the three tasks.
   * Raising the rank to 16 recovers part of it (40.8), but not all.
   * QLoRA loses another 2.3 points (37.8).
   * This matches *LoRA Learns Less and Forgets Less* (Biderman et al., 2024): when the target behaviour is far from what the model already does, a low-rank update cannot express all of the required change.
2. **Very low rank on generation tasks.** At r = 1, LoRA loses 0.9–1.5 ROUGE-L on DialogSum and 3.4–4.1 F1 on Dolly-IE relative to r = 8–16. SimplexLoRA cannot help at r₀ = 1, because its ⌊r₀·ωᵢ⌋ re-allocation can only delete adapters (§7.2).
3. **Forgetting is not automatically solved.** After PhraseBank training, LoRA's DialogSum score drops from 18.2 to 11.4 ROUGE-L, the same damage as full fine-tuning (11.8). (IA)³ and P-Tuning forget less. "LoRA forgets less" is therefore true only in some settings:
   * it held on DialogSum (LoRA 26.3 vs full FT 24.5 on PhraseBank);
   * it did not hold on PhraseBank.
4. **Other methods beat plain LoRA in specific cases:**
   * the bottleneck Adapter on DialogSum (38.1 vs 37.3), and marginally on Dolly-IE (40.4 vs 40.1, within noise);
   * LoRA+Adapter on all three tasks;
   * (IA)³ on out-of-domain tweets (67.1 vs 67.0) with 10× fewer parameters.
5. **Adapting to a fixed label space can collapse the model's output.** LoRA+Adapter and Adapter models trained on PhraseBank output only sentiment words for any input (DialogSum ROUGE-L = 0). If one model has to serve several tasks, separate per-task adapters (switched at inference time) are needed rather than one merged model.

Two dedicated failure experiments follow: a controlled knowledge-injection test (§7.8) and a real-data case, molecule generation on ChEBI-20 (§7.9).

**Take-away:** LoRA is an excellent default (≥ 81% of the full-FT gain at 0.4% of the parameters on every task). It is *not* a free replacement for full fine-tuning on harder, data-scarce generation/extraction tasks, and it does not by itself guarantee retention of other skills.
