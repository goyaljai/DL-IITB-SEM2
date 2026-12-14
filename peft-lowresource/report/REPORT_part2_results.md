## 6. Proposed architecture and implementation

### 6.1 Pipeline

The implementation follows the four-stage pipeline proposed at the initial evaluation.

1. **Prepare the data** (`src/data.py`).
   * Every task becomes text-to-text: *input = instruction + source text, target = label / answer / summary*.
   * Splits are fixed and seeded. DialogSum test dialogues keep all three human references.
2. **Load the backbone** (`src/methods.py`).
   * Flan-T5-small, frozen, in fp32 weights with bf16 compute.
   * For QLoRA, the frozen weights are stored in 4-bit NF4 (or FP4 / INT8) via bitsandbytes.
3. **Attach one adaptation method and train** (`src/engine.py`).
   * Every method goes through the *same* loop: AdamW, linear warm-up/decay, gradient clipping, bf16 autocast, a fixed step budget per task.
   * SimplexLoRA's rank-search phases run inside this loop before the standard phase.
4. **Evaluate and save** (`src/run.py`). Each run writes a JSON file with:
   * the full config;
   * test metrics, plus validation metrics for model selection;
   * out-of-domain and cross-task (forgetting) metrics;
   * trainable parameters, peak GPU memory, wall-clock time, the loss curve and sample predictions.

   Adapters for the main PhraseBank runs are saved for the demo.

`scripts/run_all.py` defines the full experiment grid, grouped by team member. Each run is a separate process (clean GPU state), and finished runs are skipped, so the grid can be resumed after interruptions. `scripts/analyze.py` turns the JSON files into every table and figure in this report.

### 6.2 What is implemented from scratch vs. taken from libraries

| Component | Source |
|---|---|
| LoRA, DoRA, QLoRA (+ bitsandbytes NF4/FP4/INT8), Prefix, Prompt, P-Tuning, (IA)³ | HuggingFace `peft` (reference implementations) |
| **LoRA (LoRALinear)**, with merge | **ours**; unit-tested to match `peft` exactly (`tests/test_modules.py`) |
| **SimplexLoRA** (importance weights, simplex projection, rank re-allocation, re-initialisation, phase-4 LoRA) | **ours**, from the paper (no public `peft` version) |
| **Bottleneck adapters** (FFN / attention+FFN placement) | **ours** |
| **LoRA+Prefix, LoRA+Adapter hybrids** | **ours** (not supported by `peft`) |
| Training loop, evaluation (Macro-F1, SQuAD token-F1/EM, multi-reference ROUGE), latency, merge check, efficiency benchmark, experiment grid, analysis | **ours** |

Two library issues had to be fixed for the experiments to work at all:

* **Prefix-Tuning on T5.** `peft` assumes the attention width equals d_model (512), but T5-small's is 6 heads × 64 = 384. We pass `token_dim = num_heads × d_kv`.
* **Slow kernel download in transformers 5.** By default it fetches optional "hub kernels" from the network at run time. On our machine this caused rate-limit errors and a ~10× slowdown, so we disable it (`USE_HUB_KERNELS=NO`).

---

## 7. Experimental results and analysis

All numbers are on **held-out test sets**. PhraseBank and Dolly-IE report the mean ± standard deviation over **3 seeds** (42, 43, 44); DialogSum uses 1 seed. Unless stated otherwise, every method uses its default configuration: r = 8 on q,v for the LoRA family, 20 virtual tokens, and adapter bottleneck 64. Validation-based selection is reported in §7.2.

### 7.1 Main comparison

**Financial PhraseBank (sentiment classification).** The OOD column is Twitter Financial News. The forgetting column is the DialogSum ROUGE-L of the PhraseBank-trained model; zero-shot gets 18.18.

{{T:Financial PhraseBank (Flan-T5-small}}

**Dolly-15K information extraction.** The forgetting column is the DialogSum ROUGE-L of the Dolly-trained model.

{{T:Dolly-15K IE (Flan-T5-small}}

**DialogSum (dialogue summarization).** The forgetting column is the PhraseBank Macro-F1 of the DialogSum-trained model; zero-shot gets 30.16.

{{T:DialogSum (Flan-T5-small}}

![Figure 1. Trainable parameters (log scale) vs. test score for every method. Colour = method family; dashed line = zero-shot.](../figures/pareto_params_vs_performance.png)

**Key observations.**

1. **Adaptation is essential on these tasks.** Zero-shot Flan-T5-small scores only 30.2 Macro-F1 on PhraseBank, 21.7 token-F1 on Dolly-IE and 19.0 ROUGE-L on DialogSum. Every trained method beats it by a wide margin.
2. **Full fine-tuning is the upper bound on every task, but LoRA-style methods close most of the gap with 0.4% of the parameters.**

   | Task | Full FT | LoRA | Gap | Share of the zero-shot → full-FT gain recovered by LoRA |
   |---|---|---|---|---|
   | PhraseBank | 83.2 | 82.1 | 1.1 | **98%** |
   | DialogSum | 39.4 | 37.3 | 2.1 | **90%** |
   | Dolly-IE | 44.3 | 40.1 | 4.2 | **81%** |
3. **The best PEFT method depends on the task.**
   * PhraseBank: LoRA+Adapter (82.8).
   * Dolly-IE: LoRA+Adapter (42.1).
   * DialogSum: the bottleneck Adapter (38.1), with LoRA+Prefix (38.1), QLoRA (38.0) and SimplexLoRA (37.9) close behind.

   Combining two PEFT methods is the most reliable way to get closer to full fine-tuning, at the cost of ~1.4–1.8% trainable parameters.
4. **(IA)³ is the most parameter-efficient strong method.** With only 34,816 parameters (0.045%) it reaches 79.8 / 37.0 / 36.9. That's 96%, 84% and 94% of the full-FT score respectively, using 2,200× fewer trainable parameters.
5. **Soft prompts are the weakest family on this 77M model, in line with Lester et al. (2021).**
   * Prompt-Tuning reaches only 46.0 ± 9.8 Macro-F1 on PhraseBank, and the spread across seeds is very large. One seed (44) collapses to predicting almost only the majority class "neutral": 60.7% accuracy, close to the neutral share of the test set, and 34.7 Macro-F1.
   * P-Tuning's prompt encoder stabilises training (66.6) but does not close the gap.
   * Prefix-Tuning acts on every layer and is far better than input-level prompts (77.1 / 32.5 / 35.5). It is still 3–12 points below LoRA.
6. **QLoRA (4-bit base) ≈ LoRA on PhraseBank and DialogSum** (81.9 vs 82.1, and 38.0 vs 37.3), **but loses 2.3 F1 on Dolly-IE** (37.8 vs 40.1). Quantization error matters more for the extraction task, which must copy exact spans from the context.
7. **Our from-scratch LoRA matches peft's LoRA** within seed noise on all three tasks (82.3 vs 82.1, 40.3 vs 40.1, 37.0 vs 37.3), which validates our implementation used by SimplexLoRA.

**Catastrophic forgetting.** The "forgetting" column scores each adapted model on a task it was not trained on.

* **PhraseBank training damages summarization for every method** (zero-shot DialogSum ROUGE-L 18.2):
  * full fine-tuning drops to 11.8 and LoRA to 11.4;
  * Prefix, Adapter and LoRA+Adapter fall to **0**, because they answer *every* input with a sentiment word;
  * P-Tuning (20.7) and (IA)³ (14.7) preserve the most.

  So "PEFT ⇒ no forgetting" is **not** true in general. A low-rank update can still completely overwrite the output behaviour when the training task has a tiny, fixed output space.
* **DialogSum training:** (IA)³ (32.0) and Adapter (29.4) keep the PhraseBank zero-shot ability (30.2), while Prompt and P-Tuning destroy it (0.1 / 0.0). Full FT drops to 24.5, while LoRA (26.3) and SimplexLoRA (28.1) forget less.
* **Dolly-IE training improves DialogSum** for all methods (18.2 → 22–25 ROUGE-L). Both are open-ended generation tasks, so the learned "read the context and write a concise answer" behaviour transfers positively.

![Figure 2. Change in the cross-task score relative to the zero-shot model (negative = forgetting).](../figures/forgetting.png)

**Domain generalization (news → tweets).** On the Twitter Financial News test set, every LoRA-family method, adapters and (IA)³ reach 65–67 Macro-F1, matching full fine-tuning (67.0). The in-domain gap of ~1 point disappears out of domain. Prompt-Tuning (37.8) generalizes worst.

![Figure 3. In-domain (PhraseBank) vs. out-of-domain (Twitter Financial News) Macro-F1.](../figures/ood_generalization.png)

### 7.2 Parameter efficiency vs. performance, LoRA rank and SimplexLoRA

{{T:Configuration selection on validation}}

![Figure 4. Parameter-efficiency vs. performance curves: each method traced as its capacity grows (LoRA rank 1→64, prefix/prompt length 5→100). Solid line = full fine-tuning, dashed = zero-shot.](../figures/param_efficiency_curves.png)

![Figure 5. LoRA rank sweep: test score (top) and number of trainable parameters (bottom) for peft-LoRA, our LoRA and SimplexLoRA.](../figures/lora_rank_sweep.png)

**LoRA rank.**

* **PhraseBank saturates almost immediately.** r = 2 (86k parameters) already gives 81.3 Macro-F1. Going to r = 64 (2.75M parameters, 32× more) changes the score by less than ±0.5.
* **Generation tasks benefit a little from more rank.**
  * DialogSum: r = 1 → 36.4, r = 4 → 37.8, r = 16 → 37.9 ROUGE-L.
  * Dolly-IE: r = 1 → 36.7, r = 16 → 40.8 token-F1.
* **This matches the low intrinsic-rank hypothesis of Hu et al.:** a rank-1–4 update captures most of the task.
* **Selection by validation (the protocol we proposed)** picks:
  * r = 32 on PhraseBank (test 81.5);
  * r = 4 on Dolly (38.7);
  * r = 8 on DialogSum (37.3).

  The validation optimum does not always match the test optimum (Dolly r = 16 has the best test score). With 150 Dolly test examples, differences of 1–2 points are within noise.

**SimplexLoRA vs. LoRA at the same budget** (r₀ = r = 8, q,v):

| Task | LoRA | SimplexLoRA | Δ | SimplexLoRA trainable params |
|---|---|---|---|---|
| PhraseBank (3 seeds) | 82.08 ± 0.20 | 81.46 ± 0.64 | −0.6 | 327k (−5%) |
| Dolly-IE (3 seeds) | 40.08 ± 0.57 | 39.81 ± 0.31 | −0.3 (within noise) | 324k (−6%) |
| DialogSum (1 seed) | 37.25 | **37.87** | **+0.6** | 323k (−6%) |

At the initial ranks in the sweep:

| r₀ | PhraseBank (LoRA → Simplex) | Dolly-IE | DialogSum |
|---|---|---|---|
| 1 | 79.1 → 76.6 | 36.7 → 36.6 | 36.4 → 36.0 |
| 2 | 81.3 → 81.7 | – | – |
| 4 | 80.6 → **81.8** | 38.7 → 38.4 | 37.8 → 37.7 |

So **we only partially reproduce the paper's claim** for this 77M encoder-decoder.

* **Comparable quality with 5–6% fewer parameters.** SimplexLoRA matches LoRA at the same initial budget and wins on DialogSum.
* **The largest gain is at r₀ = 4 on PhraseBank (+1.2).**
* **At r₀ = 1 it is slightly worse,** not better as the paper reports for larger models. The reason is structural:
  * the rank update is rᵢ = ⌊r₀·ωᵢ⌋;
  * with r₀ = 1, every adapter whose importance ωᵢ < 1 gets **rank 0** and is removed entirely;
  * so the method can only *delete* adapters, not shrink them.

  With r₀ ≥ 4 the floor is fine-grained enough for real re-allocation. A rounding scheme that preserves the budget exactly (largest-remainder) is a natural fix (§9).

**What SimplexLoRA learns** (Figure 6). The learned rank profile is task-dependent and interpretable.

* **PhraseBank and DialogSum** move rank into the **encoder query projections**: encoder layers 3–4 get r = 17–19 on PhraseBank, and encoder layers 0–5 get r = 9–18 on DialogSum. Decoder ranks shrink to 4–7. Understanding the input sentence or dialogue is where capacity is needed.
* **Dolly-IE** moves rank into the **decoder cross-attention queries** (D3x, D4x, D5x, D6x get r = 10–12), the projection that decides *which part of the context passage to read*. That is exactly what an extraction task needs.

![Figure 6. Per-adapter ranks learned by SimplexLoRA (r₀ = 8; dashed line = uniform LoRA).](../figures/simplex_rank_profile.png)

**Merging.** The table below scores the same 200 test examples before and after folding the update into W₀.
* **Our from-scratch merge (LoRA-ours, SimplexLoRA) gives identical scores on PhraseBank.**
* **Elsewhere scores move by at most ±0.5.** Merging and then running in bf16 rounds slightly differently from computing W₀x and BAx separately, which can flip a few generated tokens on the generation tasks.

The *latency* columns here were measured while other experiments shared the GPU, so they are noisy. The clean latency comparison is the isolated benchmark in §7.6.

{{T:Merging check}}

{{SECTION:quant}}

{{SECTION:vtokens}}

{{SECTION:lowdata}}

{{SECTION:efficiency}}

{{SECTION:wherelorafails}}

{{SECTION:stress}}

{{SECTION:chebi}}

{{SECTION:sota}}

{{SECTION:limitations}}
