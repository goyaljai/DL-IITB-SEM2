### 7.4 Soft prompts: number of virtual tokens and re-parameterisation

![Figure 8. Test score vs. number of virtual tokens for Prefix-Tuning, Prompt-Tuning and P-Tuning (dashed: zero-shot).](../figures/virtual_tokens_sweep.png)

**Prompt-Tuning needs many virtual tokens on a small model.** On PhraseBank, Macro-F1 depends strongly on prompt length:

| Virtual tokens | 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|
| Macro-F1 | 27.5 | 33.4 | 46.0 (3-seed mean; 51.5 for seed 42) | 67.3 | 67.7 |

* **Below 20 tokens** the model barely moves away from the zero-shot behaviour.
* **From 50 tokens** it becomes usable. Even then it stays ~15 points below LoRA, while training only 51k parameters (0.07%).
* **This is the small-model regime described by Lester et al. (2021),** where the input-level prompt has too little capacity and is very sensitive to initialisation and LR.

**Prefix-Tuning is far less sensitive to length.**

* **PhraseBank:** 5 → 100 prefix tokens gives 76.6 → 77.8 Macro-F1. Even 5 tokens (30k parameters, 0.04%) reach 76.6.
* **Dolly-IE:** the *shortest* prefix is best (5 tokens: 33.9 token-F1, vs 30.6 at 100 tokens). Long prefixes add parameters but no useful capacity for extraction.
* **Validation-based selection** picks 50 tokens on PhraseBank (test 77.3) and 100 on Dolly-IE (validation 31.5, test 30.6). On Dolly-IE, 5 tokens is better on test. With 150 validation and test examples, the selection is noisy.

**P-Tuning** (MLP prompt encoder) is more stable than plain Prompt-Tuning at short lengths (68.1 Macro-F1 with 5 tokens vs 27.5). Its 0.8–0.9M encoder parameters are only needed during training.

**Prefix re-parameterisation (MLP), as in the original paper:** {{SECTION:prefixproj}}

**LoRA + Prefix** (§7.1) does not improve on LoRA alone on PhraseBank or Dolly-IE (81.9 vs 82.1, 38.9 vs 40.1). On DialogSum it is better (38.1 vs 37.3), so the prefix adds complementary capacity mainly for generation.
