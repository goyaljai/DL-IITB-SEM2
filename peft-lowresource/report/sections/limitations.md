## 9. Limitations and future work

**Limitations of this study.**

* **One small model.** All main results are on Flan-T5-small (77M), with Flan-T5-base (248M) only for quantization. The conclusions about Prompt-Tuning and QLoRA are known to change at billion-parameter scale (Lester et al., 2021; Dettmers et al., 2023).
* **Seeds and test-set size.**
  * PhraseBank and Dolly-IE use 3 seeds, DialogSum and the sweeps 1 seed.
  * Dolly-IE's test set is small (150 examples), so differences below ~1.5 F1 should not be over-interpreted.
* **Learning rates were tuned once**, on AG News validation data, and transferred to all tasks. A per-task LR search could raise the weaker methods (especially Prompt-Tuning, whose best LR is at the edge of our grid).
* **Fixed step budget.** Every method trains for the same number of steps. Soft-prompt methods often need more steps to converge.
* **Automatic metrics only.** ROUGE and token-F1 do not capture factual correctness or fluency, and no human evaluation was done.
* **The hardware is a laptop GPU.** Absolute times and memory differ on other GPUs. Relative comparisons are what matter, and the clean benchmark (§7.6) isolates them.
* **SimplexLoRA hyperparameters** (K = 5, T = 10, ω-lr = 5, λ = 10⁻³) were taken from the paper and not tuned for T5. Its ⌊r₀·ωᵢ⌋ rounding loses 5–6% of the budget.

**Future work.**

1. Budget-exact rank rounding for SimplexLoRA (largest-remainder) and applying it to all linear layers, where layer importance differs more.
2. Scale to Flan-T5-large / XL (QLoRA makes this feasible on 16 GB) to test whether the prompt-tuning gap closes, as Lester et al. predict.
3. Multi-task adapter switching (one frozen base, one adapter per task) to remove the forgetting observed in §7.1, and LoRA task-arithmetic merging.
4. Per-method learning-rate and step-budget tuning on each task's validation split.
5. Human evaluation of DialogSum summaries and Dolly answers.
