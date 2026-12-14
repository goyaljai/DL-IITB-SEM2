**Findings.**

1. **LoRA fails at knowledge injection.**
   * Under the identical 100-epoch budget, full fine-tuning recalls **100%** of both 500 and 2,000 facts (final training loss 0.14–0.17).
   * LoRA at the default rank 8 recalls only **7.0%** of 500 facts and **0.7%** of 2,000 (loss stuck around 2.2–2.5).
   * Zero-shot recall is 0%, so everything LoRA recalls was learned, but very little was learned.
2. **More rank alone does not fix it.**
   * Rank 64 (2.75M parameters, 8× rank 8) reaches only 9.4% and 2.1%.
   * Rank 1 and (IA)³ (35–43k parameters) remember almost nothing (≤ 2.4%).
   * The more facts there are, the worse every PEFT method does, while full fine-tuning stays at 100%. This is the capacity limit of a low-rank update.
3. **A higher learning rate makes it worse.** With LR 10⁻² (10× our default), LoRA r = 64 becomes unstable and recalls **0%**. The failure is not an under-tuned optimiser.
4. **Where LoRA is applied matters more than its rank.** Putting LoRA (r = 64) on **all** linear layers, including the feed-forward projections `wi_0`, `wi_1`, `wo`, raises recall from 9.4% to **55.2%**. This agrees with the view that transformers store factual associations mainly in their feed-forward layers (Geva et al., 2021). Our default q/v-only LoRA never touches them.
5. **Even then LoRA learns far less than full fine-tuning.** The all-linear variant trains 10.2M parameters (11.7% of all parameters, 30× the default LoRA) and still forgets about half of the 500 facts. Full fine-tuning stores all of them.

**Conclusion.** LoRA works well when the target behaviour is close to what the model already does: classification, summarization and instruction-style extraction (§7.1). It **fails when the task requires storing a large amount of genuinely new information**. This is the "LoRA learns less" regime described by Biderman et al. (2024).

For tasks like domain knowledge injection, continued pre-training or memorising many new entities:
* full fine-tuning,
* or at least LoRA on all linear layers with a much larger rank,

is needed.
