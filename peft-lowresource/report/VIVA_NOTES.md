# Viva preparation: likely questions and short answers

## Numbers each person should know

All on Flan-T5-small unless stated.

* **Mihir (LoRA / SimplexLoRA):**
  * LoRA recovers 98% (PhraseBank), 90% (DialogSum) and 81% (Dolly-IE) of the full-FT gain with 0.45% of the parameters.
  * Rank 2 is already enough for PhraseBank (81.3 Macro-F1).
  * SimplexLoRA vs LoRA at r = 8: −0.6, −0.3, +0.6. It is +1.2 at r₀ = 4 and worse at r₀ = 1, because ⌊r₀·ω⌋ deletes adapters.
  * The learned ranks move to encoder queries for PhraseBank/DialogSum and to decoder cross-attention for Dolly.
  * Merged LoRA has about 0% latency overhead; unmerged LoRA adds +27%.
* **Aman (QLoRA):**
  * Flan-T5-base PhraseBank Macro-F1: NF4 85.9 vs fp32-base LoRA 85.2 vs FP4 84.9 vs full FT 86.5.
  * NF4 cuts weight memory 944 → 412 MB (−56%) but not peak training memory (12.2 vs 11.5 GB: activations and de-quantization buffers).
  * Cost: +11% time per step and +86% latency.
  * Base + QLoRA matches FinBERT (0.86 accuracy).
* **Jai (soft prompts):**
  * Prompt-Tuning: 46.0 ± 9.8 Macro-F1 at 20 tokens, 67 at 50–100 tokens.
  * Prefix: 77.1, and nearly insensitive to length.
  * The MLP-re-parameterized prefix diverges at LR 0.1 but reaches 77.4 at LR 1e-3.
  * Prefix is the cheapest to train (−52% time, −69% memory), because it only enters the decoder.
* **Udit (adapters, low-data, forgetting):**
  * With 50 examples, (IA)³ 72.0 and LoRA 71.3 match full FT (71.2).
  * At full data, the Dolly gap is LoRA −4.1.
  * Houlsby placement is +0.8 for 2.5× the parameters.
  * After PhraseBank training, Adapter and LoRA+Adapter output only sentiment words (DialogSum ROUGE-L 0).
  * Out of domain (tweets): all LoRA/adapter methods score 65–67 ≈ full FT 67.0.

## Everyone

**Q. What problem does PEFT solve?**
Full fine-tuning updates all P weights. It needs gradients plus Adam states (about 3× the model size), a full model copy per task, and it risks catastrophic forgetting. PEFT freezes θ₀ and trains k ≪ P new parameters (0.01–1%).

**Q. Why Flan-T5-small?**
It is the model named in the project sheet, it fits a laptop or Kaggle GPU, and it is encoder-decoder, so one text-to-text model handles classification, extraction and summarization.

**Q. Why these three datasets?**
They are the ones we proposed on 21 Nov, and each tests a different skill:
* **Financial PhraseBank:** short-label classification; small and imbalanced (60% neutral), so we use Macro-F1.
* **Dolly-15K information extraction:** reading a passage and extracting the answer; only 1.2k training examples, so it is truly low-resource.
* **DialogSum:** abstractive generation of a summary.

**Q. What were AG News / CNN-DM used for?**
Learning-rate selection and an appendix study. They are inside Flan-T5's own training mixture, so zero-shot is already strong there (85% on AG News). That contrast shows why PEFT gains depend on how new the task is for the model.

**Q. Where does LoRA NOT work well?**
* Where the model must learn a lot that is genuinely new: Biderman et al. 2024, "LoRA Learns Less and Forgets Less", show it lags full fine-tuning on code and math.
* At very low rank (r = 1–2) on harder generation tasks.
* In our own tables: wherever full fine-tuning is clearly ahead. Quote the exact gap from the report.

The flip side is that LoRA forgets less.

**Q. How did you make the comparison fair?**
* Same data, steps, scheduler, decoding and evaluation code for every method.
* A per-method LR search on a held-out validation split (never on test).
* 3 seeds on AG News.

**Q. What is your novelty?**
1. A controlled 13-method benchmark on one small model and two task types.
2. A from-scratch SimplexLoRA, its first test on T5 and AG News, plus the learned rank profile.
3. Two hybrid methods (LoRA+Prefix, LoRA+Adapter).
4. Forgetting and OOD analysis.
5. A quantization study at small scale.

## Member 1: LoRA, DoRA, SimplexLoRA

**Q. Write the LoRA equation.**
h = W₀x + (α/r)·B·A·x, with A ∈ ℝ^{r×d_in} (Kaiming init), B ∈ ℝ^{d_out×r} = 0.

**Q. Why is B initialised to 0?**
So ΔW = 0 at step 0 and training starts exactly at the pretrained model. If both were random, the model would be perturbed at initialisation.

**Q. Why the α/r factor?**
It keeps the update magnitude roughly constant when r changes, so the LR does not have to be re-tuned per rank.

**Q. Parameter count for r = 8 on q, v?**
r·(d_in + d_out) per matrix = 8·(512 + 384) = 7,168. Times 48 matrices gives 344,064 (0.445%).
The 48 matrices come from 8 encoder self-attention + 8 decoder self-attention + 8 cross-attention = 24 attention modules, each with q and v.

**Q. What does merging do?**
W = W₀ + (α/r)BA is computed once, giving the same architecture and zero added latency. We verified that predictions are identical and latency drops back to the base model's.

**Q. How is DoRA different?**
W = m · V/‖V‖. LoRA updates the direction V and the magnitude m is learned separately. It costs more compute per step because of the column norm.

**Q. How does SimplexLoRA work?**
1. Each adapter gets an importance weight ωᵢ, with ω constrained to the n-scaled simplex (ω ≥ 0, Σω = n).
2. Train A, B and ω jointly for T = 10 steps.
3. Project ω onto the simplex (Duchi's sort-and-threshold algorithm).
4. Set rᵢ = ⌊r₀ωᵢ⌋ and re-initialise the adapters.
5. Repeat K = 5 times.
6. Fix ω = 1 and train as normal LoRA.

The budget stays at n·r₀, and there is no inference overhead.

**Q. Why the simplex constraint?**
It makes ranks compete for a fixed budget: raising one layer's rank lowers another's. Without it, ω could just grow everywhere.

**Q. Simplex projection algorithm?**
Sort v in descending order and find the largest ρ such that u_ρ − (Σ_{j≤ρ}u_j − s)/ρ > 0. Then θ = (Σ_{j≤ρ}u_j − s)/ρ and w = max(v − θ, 0).

## Member 2: QLoRA and quantization

**Q. What is NF4?**
4-bit levels placed at the quantiles of N(0,1), with block-wise absmax scaling (blocks of 64). It is information-theoretically optimal for normally distributed weights.

**Q. What is double quantization?**
The fp32 per-block scales are quantized again to 8 bits, saving about 0.37 bits per parameter.

**Q. Do gradients flow through 4-bit weights?**
Yes, through the de-quantized bf16 weights, but the 4-bit weights are frozen. Only the LoRA adapters (bf16/fp32) are updated.

**Q. Why is QLoRA slower?**
Every forward and backward pass de-quantizes the weights.

**Q. Why is the memory saving small on Flan-T5?**
Weights are a small part of training memory for small models. Activations dominate, and T5 keeps `wo` in fp32 (`_keep_in_fp32_modules`).

**Q. INT8 vs NF4?**
LLM.int8() uses vector-wise quantization with fp16 outlier decomposition. It is usually more accurate than 4-bit, but it is 2× larger and often slower.

## Member 3: Prefix, Prompt and P-Tuning

**Q. Prefix vs Prompt tuning?**
* Prompt tuning: l trainable embeddings at the *input* only (l·d parameters).
* Prefix tuning: trainable keys and values at *every* attention layer, which gives more capacity.

**Q. Why does prompt tuning need LR 0.3?**
The soft prompt's gradient is tiny relative to the embedding scale. Lester et al. use 0.3 with Adafactor.

**Q. Why does prompt tuning underperform on small models?**
Lester et al. show the gap to full fine-tuning closes only at more than 10B parameters.

**Q. What does P-Tuning add?**
An MLP/LSTM prompt encoder that generates the virtual tokens (a re-parameterisation). It gives smoother optimisation, and the encoder is discarded after training.

**Q. What bug did you fix in prefix tuning?**
T5-small's attention width is 6 × 64 = 384, not d_model = 512. `peft` assumed 512 and crashed, so we set `token_dim = num_heads × d_kv`.

**Q. Inference cost of prefix tuning?**
It is not mergeable, and every attention layer attends to l extra keys and values.

## Member 4: Adapters, (IA)³, low-data, forgetting

**Q. Adapter equation and placement?**
h ← h + W_up·ReLU(W_down·h), with W_up = 0 at init.
* Houlsby: after attention *and* after the FFN.
* Pfeiffer: after the FFN only.

**Q. Can adapters be merged?**
No. They are non-linear and sequential, so they add latency. (IA)³ and LoRA can be merged.

**Q. What is (IA)³?**
Learned vectors that rescale k, v and FFN activations element-wise. Only 34,816 parameters.

**Q. How did you measure forgetting?**
Evaluate each adapted model on the *other* task and compare with the zero-shot model.

**Q. Why do PEFT methods forget less?**
θ₀ is untouched and the update is low-dimensional, so the model stays close to the pretrained function.

**Q. Why the Twitter Financial News dataset?**
It has the same three sentiment labels as PhraseBank (Bearish→negative, Bullish→positive, Neutral→neutral) but a different register: short, noisy tweets with tickers and URLs. That tests domain generalization from news to social media.

**Q. Why use min_steps = 300 in low-data runs?**
So a 100-example run still gets enough optimizer updates. Otherwise the comparison would measure under-training rather than data efficiency.
