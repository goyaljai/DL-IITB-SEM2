# Exploring Low-Resource Adaptation Techniques for Pretrained Language Models: LoRA, SimplexLoRA, QLoRA, Prefix-Tuning, Prompt-Tuning, P-Tuning, (IA)³ and Adapters

**Course:** Deep Learning, End-semester project

**Team:** Aman (x3ams289) · Jai (x3jag871) · Udit (x3uda497) · Mihir (x3mir324)

**Code:** `peft-lowresource/` (all results in this report are reproducible with `scripts/run_all.py` + `scripts/analyze.py`)

---

## 1. Problem statement and motivation

Large pretrained language models are adapted to new tasks by fine-tuning. Full fine-tuning updates every weight, which means:

* **Memory.** Gradients plus Adam optimizer states cost about 3× the model size on top of the weights, so a 7B model needs more than 80 GB of GPU memory.
* **Storage.** Every task needs a complete copy of the model (300 MB for Flan-T5-small, 14 GB for a 7B model).
* **Forgetting.** Overwriting all weights can destroy capabilities the model already had, known as catastrophic forgetting.
* **Low-data instability.** With only a few hundred labelled examples, updating ~10⁸ parameters easily overfits.

**Parameter-efficient fine-tuning (PEFT)** freezes the pretrained weights and trains a small number of new parameters, often less than 1%. Many PEFT families now exist: low-rank updates, soft prompts, adapters and activation scaling. Each paper, however, reports results on a different model, task, budget and hyperparameter protocol. **The gap we address:** students and practitioners with one consumer GPU need a *controlled*, like-for-like comparison of these families on a small model. It should measure not only accuracy but also memory, time, inference overhead, low-data behaviour, forgetting and out-of-domain generalization.

We also study **SimplexLoRA** (Shalygin et al., Findings of EMNLP 2026), a very recent LoRA variant. It *learns* how to distribute the rank budget across layers instead of using one fixed rank everywhere. We implement it from scratch and test whether its claimed advantage at low ranks holds for a small encoder-decoder model.

## 2. Novelty and contributions

1. **A unified, controlled benchmark of 13 adaptation methods.**
   * Methods: zero-shot, full fine-tuning, LoRA, DoRA, our own LoRA, SimplexLoRA, QLoRA, Prefix-Tuning, Prompt-Tuning, P-Tuning, (IA)³, bottleneck adapters, and two hybrids.
   * Setup: the same model (Flan-T5-small), the same three tasks (financial sentiment classification, information extraction and dialogue summarization), the same data, steps, scheduler and evaluation code, plus a per-method learning-rate search on held-out validation data.
2. **A from-scratch implementation of SimplexLoRA**, which has no `peft` integration. It covers alternating minimisation of the importance weights ω, Euclidean projection onto the *n*-scaled simplex (Duchi et al., 2008), rank re-allocation *rᵢ = ⌊r₀·ωᵢ⌋* with adapter re-initialisation, and the final standard-LoRA phase. To our knowledge this is its **first evaluation on an encoder-decoder T5 model, on a 77M-parameter model, and on these three tasks**. We also visualise the learned layer-wise rank profile.
3. **A from-scratch LoRA and bottleneck adapter**, checked against the HuggingFace `peft` reference implementation. We also verify that merging (W₀ + BA) leaves predictions essentially unchanged (identical with our implementation on PhraseBank; within ±0.4 points elsewhere, from bf16 rounding) while removing the inference overhead.
4. **Two hybrid PEFT methods**, LoRA + Prefix-Tuning and LoRA + Adapter, which `peft` cannot combine out of the box.
5. **Studies that go beyond the original papers:**
   * a LoRA rank sweep (r = 1…64) and a target-module ablation;
   * a soft-prompt length sweep (5…100 virtual tokens);
   * QLoRA NF4 vs FP4 vs INT8 and double quantization on Flan-T5-base;
   * a low-data regime (50 examples up to the full training set);
   * **catastrophic forgetting**, measured as performance on the *other* task after adaptation;
   * **domain generalization**, where models trained on financial *news* sentences (PhraseBank) are tested on financial *tweets* (Twitter Financial News Sentiment).
6. **Consistency with our initial evaluation (21 Nov).** The datasets (Financial PhraseBank, Dolly-15K IE, DialogSum), the metrics (Macro-F1, token F1 / exact match, ROUGE-L), the model (Flan-T5-small) and the five tracks we proposed (zero-shot, LoRA r = 4/8/16, QLoRA at matched rank, Prefix-Tuning with tuned length, SimplexLoRA at matched budget) are all implemented as planned. Configurations are selected on validation data and reported on held-out test data. Everything else is an extension.

## 3. Background and theory

### 3.1 Transformers and pretrained language models

A Transformer layer computes multi-head self-attention followed by a position-wise feed-forward network (FFN), each wrapped in a residual connection and layer normalisation:

$$\text{Attn}(X) = \text{softmax}\!\left(\frac{(XW_Q)(XW_K)^\top}{\sqrt{d_k}}\right) XW_V\,W_O,\qquad \text{FFN}(h)=W_{out}\,\sigma(W_{in}h)$$

**T5** (Raffel et al., 2020) is an encoder-decoder Transformer that casts every task as *text-to-text*: classification outputs the label word, and summarization outputs the summary. **Flan-T5** is T5 further instruction-tuned on more than 1,800 tasks (Chung et al., 2022). We use **Flan-T5-small** (77M parameters: 8 encoder + 8 decoder blocks, d_model = 512, 6 heads × d_kv = 64, gated-GELU FFN with d_ff = 1024) as the main model, and **Flan-T5-base** (248M) for quantization experiments. In T5 the attention projections are named `q, k, v, o` and the FFN projections `wi_0, wi_1, wo`.

### 3.2 What fine-tuning is and why it is needed

Pretraining learns general language knowledge. Fine-tuning minimises the task loss (here the token-level cross-entropy of the target sequence) starting from the pretrained weights θ₀. It is needed because the pretraining objective (span corruption, instruction following) is not the downstream objective. It also teaches the model the exact output format, such as one of four label words or a 3–4 sentence summary, and the domain style.

### 3.3 Full fine-tuning vs parameter-efficient fine-tuning

| | Full fine-tuning | PEFT |
|---|---|---|
| Trainable params | all *P* | *k* ≪ *P* (0.01–1%) |
| Optimizer memory (Adam) | 2 × P floats | 2 × k floats |
| Gradient memory | P floats | k floats (activations are still stored) |
| Per-task storage | full model | a few hundred KB to a few MB |
| Forgetting risk | high | low (θ₀ untouched; the adapter can be switched off) |
| Expressiveness | maximal | restricted to a subspace / function family |

Note that PEFT does **not** remove activation memory. Back-propagation still has to flow through the frozen network to reach the adapters (or the input prompts). The saving comes from gradients and optimizer states of the frozen weights. This is why prompt-style methods, which push gradients all the way back to the input, save less memory than their tiny parameter count suggests.

### 3.4 Low-rank matrix decomposition

Any matrix ΔW ∈ ℝ^(d×k) of rank *r* can be written as ΔW = BA with B ∈ ℝ^(d×r) and A ∈ ℝ^(r×k). That needs r(d + k) numbers instead of dk. The Eckart–Young theorem says the truncated SVD gives the best rank-r approximation. Aghajanyan et al. (2021) showed that fine-tuning has a low **intrinsic dimension**. Hu et al. (2021) hypothesised that the weight *update* ΔW during adaptation therefore also has low intrinsic rank.

### 3.5 LoRA: formulation and rank selection

For a frozen linear layer W₀:

$$h = W_0x + \frac{\alpha}{r}\,BAx,\qquad A\sim\mathcal{U}_{\text{Kaiming}},\;B=0$$

* **Initialisation.** Setting B = 0 makes ΔW = 0 at the start, so training starts exactly from the pretrained model.
* **Scaling.** The factor α/r makes the effective learning rate roughly independent of r. We fix α = 32 for every rank, as in the SimplexLoRA paper.
* **Parameters per adapted matrix:** r(d_in + d_out). For Flan-T5-small with r = 8 on `q, v` that is 8·(512 + 384) = 7,168 per matrix × 48 matrices (q and v in 24 attention modules: 8 encoder self-attention, 8 decoder self-attention, 8 decoder cross-attention) = **344,064 parameters (0.445%)**.
* **Merging.** After training, W = W₀ + (α/r)BA is computed once, so **inference cost is identical to the base model**. We verify this experimentally (Section 7).
* **Rank selection.** Larger r gives more capacity, linearly more parameters, and (as LoRA reports) diminishing returns. Very small r (1–4) is often enough. We sweep r ∈ {1, 2, 4, 8, 16, 32, 64}.
* **Where to apply it.** The original paper used W_Q and W_V. Later work (QLoRA) found that applying LoRA to *all* linear layers matters more than the rank. We ablate q,v vs q,k,v,o vs all linear layers.

### 3.6 DoRA

DoRA (Liu et al., 2024) splits each weight into magnitude and direction, W = m · V/‖V‖_c. LoRA updates only the direction V, and m is a trainable vector. This is closer to the learning pattern of full fine-tuning, at the cost of extra computation per step (the column norm). The update can still be merged.

### 3.7 SimplexLoRA (Shalygin et al., Findings of EMNLP 2026)

Standard LoRA gives every adapted matrix the same rank r₀, but layers are not equally important. SimplexLoRA adds a non-negative importance weight ωᵢ per adapter:

$$W_i^0 + \omega_i\,\frac{\alpha}{r_i}\,B_iA_i,\qquad \omega\in n\cdot\Delta_{n-1}=\Big\{\omega\ge 0,\ \textstyle\sum_{i=1}^n\omega_i=n\Big\}$$

and solves

$$\min_{\omega\in n\Delta_{n-1}}\ \min_{\mathcal A,\mathcal B}\ \mathcal{L}(\omega,\mathcal A,\mathcal B)+\frac{\lambda}{2}\lVert\omega-\mathbf 1\rVert_2^2 .$$

**Algorithm** (as implemented in `src/custom_modules.py::SimplexLoRAController`):

1. **Warm-up:** train (A, B) with AdamW and ω with SGD (lr 5) jointly for T = 10 steps.
2. **Projection:** ω ← Π(ω), the Euclidean projection onto the scaled simplex (sort-and-threshold algorithm, O(n log n)).
3. **Rank update:** rᵢ ← ⌊r₀·ωᵢ⌋. Adapters are re-initialised (A Kaiming, B = 0); rᵢ = 0 removes an adapter.
4. Repeat steps 1–3 K = 5 times (50 steps in total).
5. **Final phase:** fix ω = 1, re-initialise and train as standard LoRA with the learned, non-uniform rank profile.

ω starts at **1**, which is exactly standard LoRA. The simplex keeps the total parameter budget at n·r₀ (slightly less after flooring). The regulariser keeps ω near uniform. Inference cost equals LoRA's, and the adapter can still be merged.

### 3.8 QLoRA and quantization

QLoRA (Dettmers et al., 2023) stores the *frozen* base model in 4 bits and back-propagates through it into bf16 LoRA adapters. It has three components:

* **NF4 (4-bit NormalFloat).** Pretrained weights are roughly normally distributed, so NF4 uses the 16 quantiles of N(0,1) as quantization levels (information-theoretically optimal for normal data), with block-wise absmax scaling (block size 64).
* **Double quantization.** The fp32 per-block scale constants are themselves quantized to 8 bits. This saves about 0.37 bits per parameter.
* **Paged optimizers.** Optimizer state is paged to CPU memory during memory spikes.

Weights are de-quantized on the fly to the compute dtype (bf16) for each matmul. Memory for the weights drops about 4× compared with bf16 (about 8× compared with fp32). The cost is (i) a de-quantization overhead per forward and backward pass, and (ii) a small quantization error. LLM.int8() (8-bit) and FP4 are the alternatives we compare.

### 3.9 Prefix-Tuning and trainable virtual tokens

Prefix-Tuning (Li & Liang, 2021) prepends *l* trainable key/value vectors to **every attention layer**:

$$\text{head}=\text{Attn}\big(xW_Q,\ [P_K;\,XW_K],\ [P_V;\,XW_V]\big),\qquad P_K,P_V\in\mathbb R^{l\times d}$$

The model attends to these "virtual tokens", which steer every layer's computation without changing any weight. The original paper re-parameterises P via an MLP for stability (we ablate this as `prefix_projection`). Parameters: l × layers × 2 (K, V) × (heads · d_kv). For Flan-T5-small with 20 tokens that is 20 × 8 × 2 × 384 = **122,880 (0.16%)**.

*Implementation note:* T5's attention width is heads × d_kv = 6 × 64 = 384, which is **not** d_model = 512. `peft`'s default prefix configuration assumes d_model and crashes, so we pass `token_dim = 384` explicitly. For encoder-decoder models, `peft` injects the prefix as decoder `past_key_values`, so it conditions the decoder (which attends to the encoder via cross-attention). The original paper also prefixed the encoder of BART.

### 3.10 Prompt-Tuning vs Prefix-Tuning, and P-Tuning

* **Prompt-Tuning** (Lester et al., 2021) prepends *l* trainable embeddings **only at the input layer**. That is l × d_model per prompt. `peft` keeps one prompt each for the encoder and decoder of a seq2seq model, so 20 tokens give 2 × 20 × 512 = 20,480 parameters (0.027%). It is the most parameter-efficient method, but the paper's key finding is that it only matches full fine-tuning at large scale (>10B parameters), and it is unstable and LR-sensitive for small models.
* **Prefix-Tuning** acts on every layer, which gives more capacity and works better for small models.
* **P-Tuning** (Liu et al., 2021) also uses input-layer virtual tokens but generates them with a small trainable encoder (MLP/LSTM). This re-parameterisation makes optimisation smoother. The encoder is discarded after training.

### 3.11 Adapter layers and their placement

A bottleneck adapter is a small residual MLP, h ← h + W_up·ReLU(W_down·h), with W_down ∈ ℝ^(b×d) and W_up ∈ ℝ^(d×b) initialised to 0 (identity at start). **Placement:** Houlsby et al. (2019) insert two adapters per layer (after attention and after the FFN). Pfeiffer et al. (2021) showed that one adapter after the FFN is almost as good and cheaper. We implement both (`--adapter_placement ffn | attn_ffn`) and the bottleneck size b ∈ {8, 16, 64, 256}. Unlike LoRA, adapters are sequential non-linear modules, so **they cannot be merged** and add inference latency.

**(IA)³** (Liu et al., 2022) is the most minimal adapter. It learns vectors l_k, l_v, l_ff that rescale keys, values and FFN activations element-wise (k ← l_k ⊙ k, …). That is only 34,816 parameters (0.045%) for Flan-T5-small, and it can be merged.

### 3.12 Trainable vs frozen parameters, gradients and memory

Training memory is roughly the sum of four parts:

* **Weights:** 4P bytes in fp32, P/2 bytes in NF4.
* **Gradients:** 4k bytes.
* **Adam states:** 8k bytes.
* **Activations:** proportional to batch × sequence length × layers × d.

Frozen parameters need no gradient or optimizer state, but activations are still stored wherever a gradient must pass through. For LoRA, gradients flow through every layer that contains an adapter. For prompt tuning they flow through the whole network down to the input. Full fine-tuning additionally needs 12P bytes for gradients and Adam states (about 0.9 GB for Flan-T5-small).

### 3.13 Learning rates, optimizers and training configuration

PEFT methods need **much larger learning rates** than full fine-tuning, because the new parameters start from zero or random values and have little influence on the output:

| Method | LR |
|---|---|
| Full fine-tuning | ~1e-4 |
| LoRA | ~1e-3 |
| Prefix-Tuning | ~1e-2 |
| Prompt-Tuning | up to 0.3 |

We therefore tuned the LR for every method on a held-out validation split instead of using one LR for all (Section 5.3). Every run uses the same setup:

* **Optimizer:** AdamW (β = 0.9, 0.999), weight decay 0.
* **Schedule:** linear warm-up over 6% of steps, then linear decay.
* **Gradient clipping:** 1.0.
* **Precision:** bf16 autocast with fp32 master weights.

### 3.14 Model merging and inference-time overhead

| Method | Mergeable into W₀? | Inference overhead |
|---|---|---|
| LoRA / DoRA / SimplexLoRA / QLoRA* | yes (W₀ + BA) | **none after merging** |
| (IA)³ | yes (scale rows of W) | none after merging |
| Prefix / Prompt / P-Tuning | no | longer effective sequence (l extra keys/values) |
| Adapters | no | extra sequential layers |

\*QLoRA adapters merge into a de-quantized copy of the model.

Merged LoRA adapters also enable *model merging* across tasks (task arithmetic), because each ΔW = BA is a task vector.

### 3.15 Evaluating adaptation quality, efficiency and generalization

* **Quality:**
  * PhraseBank: Macro-F1 (main) and accuracy. Macro-F1 weights the three classes equally, which matters because "neutral" is 60% of the data. Unparseable outputs count as errors.
  * Dolly-IE: SQuAD-style token F1 (main) and exact match after normalisation (lower-case, no punctuation or articles), plus ROUGE-L.
  * DialogSum: ROUGE-1/2/L F1 with Porter stemming, **multi-reference**: each test dialogue has 3 human summaries and the best-matching one is used.
* **Efficiency:** trainable parameters and percentage, peak training memory, wall-clock time, ms/step, checkpoint size, batch-1 latency before and after merging.
* **Generalization:**
  * *Out-of-domain*: PhraseBank models tested on 2,388 financial tweets (Twitter Financial News Sentiment), with labels mapped Bearish→negative, Bullish→positive, Neutral→neutral.
  * *Catastrophic forgetting*: each adapted model is evaluated on a task it was **not** trained on, and compared with the zero-shot model:
    * PhraseBank and Dolly models are scored on DialogSum (200 dialogues);
    * DialogSum models are scored on PhraseBank.
  * *Low-data*: performance with 50 examples up to the full training set.

---

## 4. Research papers studied

### Paper 1: LoRA: Low-Rank Adaptation of Large Language Models (Hu et al., ICLR 2022)

* **Motivation.** Full fine-tuning of GPT-3 175B is prohibitively expensive in storage and deployment. Adapters add latency, and prefix-tuning is hard to optimise and consumes sequence length.
* **Method.** Freeze W₀ and learn ΔW = BA of rank r on W_Q and W_V (Section 3.5). B = 0 initialisation, α/r scaling, merge at deployment.
* **Experiments.**
  * RoBERTa-base/large and DeBERTa-XXL on GLUE.
  * GPT-2 M/L on E2E NLG, WebNLG and DART.
  * GPT-3 175B on WikiSQL, MNLI and SAMSum.
* **Results.**
  * Matches or beats full fine-tuning with 10,000× fewer trainable parameters on GPT-3. For example, GPT-3 MNLI: 91.7% vs 89.5% full fine-tuning, with 4.7M vs 175B parameters.
  * Cuts GPU memory by 3× and has no inference latency.
  * r = 1–4 is often sufficient, and ΔW amplifies directions that are not emphasised in W₀.
* **Limitations.**
  * The rank is the same for every layer and chosen by hand.
  * Batching different tasks with merged weights is not straightforward.
  * Which matrices to adapt is decided heuristically.
* **What we adopt and extend.** The exact formulation, our own implementation (`LoRALinear`), and the rank sweep and target-module ablation. The fixed-rank limitation leads directly to SimplexLoRA.

### Paper 2: Prefix-Tuning: Optimizing Continuous Prompts for Generation (Li & Liang, ACL 2021)

* **Motivation.** Inspired by prompting, can we keep the LM frozen and learn only a small *continuous* task-specific context?
* **Method.** Trainable prefix activations at every layer (Section 3.9), re-parameterised through an MLP during training for stability.
* **Experiments.** GPT-2 on E2E, WebNLG and DART (table-to-text), and BART-large on XSum (summarization). It also studies low-data settings and extrapolation to unseen topics.
* **Results.**
  * Trains 0.1% of the parameters and matches full fine-tuning on table-to-text.
  * Slightly lower on XSum (ROUGE-L 36.05 vs 37.25).
  * **Better in low-data settings and on unseen topics**, because the frozen LM keeps its general knowledge.
* **Limitations.**
  * Optimisation is sensitive to initialisation and LR.
  * The prefix consumes context length.
  * It underperforms on more complex tasks such as summarization at full data.
* **What we adopt.** Prefix-Tuning as a main baseline, the low-data and out-of-domain evaluation idea, and the prefix length sweep. We extend it with a LoRA + Prefix hybrid.

### Paper 3: QLoRA: Efficient Finetuning of Quantized LLMs (Dettmers et al., NeurIPS 2023)

* **Motivation.** Even LoRA needs the full 16-bit base model in memory, and 65B models need more than 780 GB to fine-tune.
* **Method.** 4-bit NF4 base model, double quantization, paged optimizers, and LoRA on **all** linear layers (Section 3.8).
* **Experiments.**
  * More than 1,000 models.
  * LLaMA 7–65B, T5 and RoBERTa on GLUE, Super-NaturalInstructions, MMLU and Vicuna/chatbot benchmarks.
* **Results.**
  * Fine-tunes a 65B model on a single 48 GB GPU.
  * **NF4 + DQ matches 16-bit full fine-tuning and 16-bit LoRA**, while FP4 is clearly worse.
  * Guanaco reaches 99.3% of ChatGPT on the Vicuna benchmark.
  * Data quality matters more than data size.
* **Limitations.**
  * The de-quantization overhead makes training slower than 16-bit LoRA.
  * Evaluation relies on GPT-4 judgments.
  * The benefits are modest for small models, where weights are not the dominant memory cost.
* **What we adopt.** We reproduce the NF4 vs FP4 vs INT8 and double-quantization comparison on Flan-T5-base and measure the memory/speed/quality trade-off at small scale.

### Paper 4 (extension): SimplexLoRA: Dynamic Rank Updating via Alternating Minimization with Simplex Projection (Shalygin et al., Findings of EMNLP 2026)

* **Motivation.** Uniform LoRA ranks waste budget on unimportant layers. Earlier adaptive-rank methods (AdaLoRA, ElaLoRA) are complex or change the parameter budget.
* **Method.** Learn per-adapter importance weights on the n-scaled simplex through alternating minimisation with projection, then re-allocate ranks ⌊r₀·ωᵢ⌋ at a constant budget (Section 3.7). Hyperparameters: K = 5, T = 10, ω-lr = 5, α = 32.
* **Experiments.**
  * GLUE (DeBERTaV3-base).
  * XSum and CNN/DM (BART-large).
  * GSM8K, BoolQ and HellaSwag (Llama-3.1-8B and Qwen3-8B).
* **Results.**
  * DeBERTaV3 GLUE average: 87.88 vs 86.96 for LoRA at the same 0.24% budget.
  * Largest gains at low ranks (r = 1, 2).
  * Llama-3.1-8B: 89.52 vs 88.92.
* **Limitations.** Three extra hyperparameters (K, T, λ). No models beyond 8B were tested. On some tasks LoRA remains competitive. Small gradient norms may bias ω.
* **What we adopt.** A full re-implementation, tested for the first time on an encoder-decoder T5 with a classification task and a summarization task, at several initial ranks.

---

## 5. Datasets and experimental setup

### 5.1 Datasets

All four team members use the **same three datasets**, the ones proposed at the initial evaluation, so that every method and every individual experiment can be compared directly. The three tasks test different skills: short-label classification, answer extraction from a context, and abstractive generation.

| Dataset | Task | Source (HuggingFace) | Split used | Metric | Why it is appropriate |
|---|---|---|---|---|---|
| **Financial PhraseBank** (Malo et al., 2014) | 3-class sentiment of financial news sentences | `atrost/financial_phrasebank` (all 4,846 sentences, ≥50% annotator agreement) | 3,100 / 776 / 970 | Macro-F1 | Small, domain-specific, **imbalanced** (60% neutral): a realistic low-resource setting |
| **Dolly-15K, information extraction** (Conover et al., 2023) | answer an instruction from a given passage | `databricks/databricks-dolly-15k`, category `information_extraction` | 1,206 / 150 / 150 (fixed seeded split of 1,506) | token F1, exact match | Human-written, very small, open-ended; tests reading and extraction |
| **DialogSum** (Chen et al., 2021) | abstractive summary of a dialogue | `knkarthick/dialogsum` | 12,460 / 500 / 500 (3 references per test dialogue) | ROUGE-L (multi-reference) | Long-output generation, the opposite kind of task to classification |
| Twitter Financial News Sentiment | **out-of-domain** test only | `zeroshot/twitter-financial-news-sentiment` | 2,388 tweets | Macro-F1 | Same labels, different register (short, noisy tweets) |

**Preprocessing.** Every example is turned into an input prompt and a target string:

* **PhraseBank:** *"What is the sentiment of this financial news sentence? Answer negative, neutral, or positive. Sentence: …"* → `negative` / `neutral` / `positive` (128 input tokens).
* **Dolly-IE:** *"<instruction> Context: <passage>"* → the human-written answer (512 input / 192 target tokens).
* **DialogSum:** *"Summarize the following dialogue. <dialogue>"* → the human summary (512 input / 96 target tokens).
* **Twitter Financial News:** the PhraseBank prompt, with labels mapped Bearish → negative, Bullish → positive, Neutral → neutral.
* **No other cleaning** is applied. The T5 tokenizer handles casing and punctuation, and inputs longer than the limit are truncated.

*Note:* the original `takala/financial_phrasebank` Hub copy relies on a dataset script, which current `datasets` versions no longer run. We use a parquet mirror with the same 4,846 sentences.

### 5.2 Models

* **Flan-T5-small (77M).** Main model for every method.
* **Flan-T5-base (248M).** Quantization study (fp32-base LoRA vs QLoRA NF4/FP4/INT8 vs full fine-tuning).

### 5.3 Training protocol (identical for every method)

| Setting | PhraseBank | Dolly-IE | DialogSum |
|---|---|---|---|
| Train examples | 3,100 (all) | 1,206 (all) | 12,460 (all) |
| Epochs / steps | 5 / 485 | 5 / 755 | 2 / 1,558 |
| Batch size | 32 | 8 | 16 |
| Decoding | greedy, ≤ 4 tokens | greedy, ≤ 192 tokens | beam 4, no-repeat-3-gram, ≤ 96 tokens |
| Seeds | 42, 43, 44 | 42, 43, 44 | 42 |

**Shared settings:**
* **Optimizer:** AdamW, linear schedule with 6% warm-up, gradient clipping 1.0.
* **Precision:** bf16 autocast.
* **Default hyperparameters:**
  * LoRA family: r = 8, α = 32, dropout 0.05, targets `q, v`.
  * Soft prompts: 20 virtual tokens.
  * Adapter: bottleneck 64, after the FFN.
* **Low-data runs:** a minimum of 300 optimizer steps, so tiny datasets are not under-trained.

**Model selection (as proposed on 21 Nov).** LoRA rank (r ∈ {1, 2, 4, 8, 16, …}), SimplexLoRA initial rank, and prefix/prompt length are all scored on the **validation** split. The configuration with the best validation score is the one reported, with its **test** score (Section 7.2).

**Learning-rate selection.** PEFT methods need very different learning rates (§3.13). For each method we tried 3–4 values on a separate, general-domain classification task: 5k training examples from AG News (Zhang et al., 2015), scored on a 1k held-out validation split. The best LR per method was then transferred to all three tasks. This keeps every main-study test set *and* validation set untouched by LR tuning; AG News is used only for this search.

| Method | LR → validation accuracy | chosen |
|---|---|---|
| Adapter | 0.0003 → 91.7, 0.001 → 92.2, 0.003 → 91.9 | **0.001** |
| DoRA | 0.0003 → 89.5, 0.001 → 91.2, 0.003 → 90.8 | **0.001** |
| Full FT | 0.0001 → 91.5, 0.0003 → 91.5, 0.001 → 91.2 | **0.0003** |
| (IA)³ | 0.001 → 89.0, 0.003 → 90.3, 0.01 → 91.3 | **0.01** |
| LoRA+Prefix | 0.001 → 91.6, 0.003 → 91.0, 0.01 → 87.0 | **0.001** |
| LoRA | 0.0003 → 89.5, 0.001 → 91.4, 0.003 → 90.7 | **0.001** |
| Prefix | 0.003 → 88.2, 0.01 → 88.4, 0.03 → 89.4, 0.1 → 90.0 | **0.1** |
| Prompt | 0.03 → 87.5, 0.1 → 88.6, 0.3 → 89.6 | **0.3** |
| P-Tuning | 0.0003 → 89.3, 0.001 → 89.0, 0.003 → 89.6, 0.01 → 89.3 | **0.003** |

*Ties on accuracy are broken by validation Macro-F1 (Full FT: 1e-4 and 3e-4 both reach 91.5%; 3e-4 has the higher Macro-F1). LoRA's best LR is reused for our LoRA, SimplexLoRA, QLoRA and LoRA+Adapter.*

**Hardware.** One NVIDIA RTX 5080 Laptop GPU (16 GB), PyTorch 2.11 + CUDA 12.8, transformers 5.27, peft 0.22, bitsandbytes 0.51.

**Kaggle feasibility.** The code also runs on Kaggle (`notebooks/kaggle_runner.ipynb`; pass `--bf16 0` on a T4).
* The **core study** is about 50 runs: the main comparison on the three datasets plus the LoRA-rank and prefix-length selection. It takes roughly 4–6 GPU-hours on a Kaggle T4, inside the free weekly quota.
* The **extension studies** add about 150 more runs (extra seeds, low-data, quantization on Flan-T5-base, adapter variants). They can be split across the four members' Kaggle accounts with `--group`.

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

| Method | Trainable | % | Macro-F1 (%) | Accuracy | Twitter-FinNews Macro-F1 (OOD) | Forgetting: DialogSum ROUGE-L | Train s | Peak MB |
|---|---|---|---|---|---|---|---|---|
| Zero-shot | 0 | 0.000 | 30.16 | 32.16 | 24.08 | 18.18 | - | - |
| Full FT | 76,961,152 | 100.000 | 83.16 ± 0.56 | 84.02 | 66.98 | 11.79 | 50 | 2579 |
| LoRA | 344,064 | 0.445 | 82.08 ± 0.20 | 83.33 | 67.02 | 11.44 | 68 | 1657 |
| DoRA | 362,496 | 0.469 | 82.08 ± 0.59 | 83.33 | 67.06 | 12.65 | 168 | 1839 |
| LoRA (ours) | 344,064 | 0.445 | 82.28 ± 0.86 | 83.47 | 66.59 | 12.33 | 113 | 1654 |
| SimplexLoRA | 327,040 | 0.423 | 81.46 ± 0.64 | 82.68 | 66.29 | 8.65 | 124 | 1737 |
| QLoRA-4bit | 344,064 | 0.445 | 81.88 ± 1.08 | 83.33 | 66.52 | 10.37 | 131 | 1699 |
| Prefix | 122,880 | 0.159 | 77.10 ± 0.63 | 79.48 | 66.07 | 0.00 | 69 | 507 |
| Prompt | 20,480 | 0.027 | 45.99 ± 9.82 | 65.09 | 37.84 | 12.33 | 86 | 1704 |
| P-Tuning | 808,448 | 1.040 | 66.59 ± 2.67 | 73.47 | 62.58 | 20.74 | 76 | 1715 |
| (IA)³ | 34,816 | 0.045 | 79.80 ± 0.29 | 81.20 | 67.14 | 14.70 | 89 | 1762 |
| Adapter | 1,057,792 | 1.356 | 82.09 ± 0.46 | 82.99 | 65.48 | 0.00 | 77 | 1446 |
| LoRA+Prefix | 466,944 | 0.603 | 81.88 ± 0.71 | 83.20 | 65.63 | 10.63 | 126 | 1688 |
| LoRA+Adapter | 1,401,856 | 1.789 | 82.77 ± 0.35 | 83.57 | 66.18 | 0.00 | 125 | 1706 |

**Dolly-15K information extraction.** The forgetting column is the DialogSum ROUGE-L of the Dolly-trained model.

| Method | Trainable | % | Token F1 | Exact match | Forgetting: DialogSum ROUGE-L | Train s | Peak MB |
|---|---|---|---|---|---|---|---|
| Zero-shot | 0 | 0.000 | 21.70 | 4.67 | 18.18 | - | - |
| Full FT | 76,961,152 | 100.000 | 44.27 ± 1.44 | 8.44 | 24.13 | 146 | 3775 |
| LoRA | 344,064 | 0.445 | 40.08 ± 0.57 | 4.00 | 22.51 | 182 | 2766 |
| DoRA | 362,496 | 0.469 | 39.99 ± 1.60 | 4.44 | 23.22 | 204 | 3011 |
| LoRA (ours) | 344,064 | 0.445 | 40.34 ± 1.17 | 6.44 | 23.50 | 138 | 2762 |
| SimplexLoRA | 324,352 | 0.420 | 39.81 ± 0.31 | 6.00 | 24.65 | 196 | 2875 |
| QLoRA-4bit | 344,064 | 0.445 | 37.82 ± 0.92 | 3.11 | 22.45 | 188 | 2831 |
| Prefix | 122,880 | 0.159 | 32.48 ± 1.62 | 7.33 | 22.93 | 98 | 1435 |
| Prompt | 20,480 | 0.027 | 33.20 ± 0.35 | 2.89 | 21.90 | 141 | 2627 |
| P-Tuning | 808,448 | 1.040 | 35.20 ± 1.06 | 4.22 | 22.74 | 117 | 2640 |
| (IA)³ | 34,816 | 0.045 | 36.99 ± 1.09 | 4.67 | 23.86 | 144 | 2892 |
| Adapter | 1,057,792 | 1.356 | 40.39 ± 0.27 | 5.78 | 23.91 | 131 | 2493 |
| LoRA+Prefix | 466,944 | 0.603 | 38.86 ± 0.79 | 4.89 | 23.08 | 203 | 2794 |
| LoRA+Adapter | 1,401,856 | 1.789 | 42.11 ± 1.84 | 7.11 | 23.25 | 315 | 2828 |

**DialogSum (dialogue summarization).** The forgetting column is the PhraseBank Macro-F1 of the DialogSum-trained model; zero-shot gets 30.16.

| Method | Trainable | % | ROUGE-1 | ROUGE-2 | ROUGE-L | Forgetting: PhraseBank Macro-F1 | Train s | Peak MB |
|---|---|---|---|---|---|---|---|---|
| Zero-shot | 0 | 0.000 | 21.50 | 7.62 | 18.95 | 30.16 | - | - |
| Full FT | 76,961,152 | 100.000 | 47.14 | 22.70 | 39.39 | 24.46 | 456 | 5383 |
| LoRA | 344,064 | 0.445 | 44.75 | 20.71 | 37.25 | 26.27 | 360 | 4070 |
| DoRA | 362,496 | 0.469 | 45.07 | 21.03 | 37.40 | 26.43 | 406 | 4451 |
| LoRA (ours) | 344,064 | 0.445 | 44.58 | 20.68 | 36.97 | 28.09 | 323 | 4071 |
| SimplexLoRA | 322,560 | 0.417 | 45.59 | 21.63 | 37.87 | 28.08 | 299 | 4238 |
| QLoRA-4bit | 344,064 | 0.445 | 45.77 | 21.25 | 37.99 | 26.75 | 402 | 4354 |
| Prefix | 122,880 | 0.159 | 42.69 | 19.44 | 35.54 | 9.94 | 191 | 1462 |
| Prompt | 20,480 | 0.027 | 41.17 | 17.83 | 34.45 | 0.12 | 283 | 3861 |
| P-Tuning | 808,448 | 1.040 | 41.92 | 18.89 | 34.81 | 0.00 | 264 | 3876 |
| (IA)³ | 34,816 | 0.045 | 45.08 | 20.44 | 36.93 | 31.99 | 317 | 4260 |
| Adapter | 1,057,792 | 1.356 | 46.13 | 21.53 | 38.09 | 29.41 | 265 | 3557 |
| LoRA+Prefix | 466,944 | 0.603 | 45.98 | 21.45 | 38.06 | 26.30 | 342 | 4097 |
| LoRA+Adapter | 1,401,856 | 1.789 | 45.15 | 21.39 | 37.84 | 28.38 | 371 | 4170 |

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

| Task | Method | Candidates (val → test) | Selected | Test of selected |
|---|---|---|---|---|
| Financial PhraseBank | LoRA | r=1: 80.4 → 79.1, r=2: 82.0 → 81.3, r=4: 80.6 → 80.6, r=8: 81.7 → 81.9, r=16: 81.4 → 81.5, r=32: 82.5 → 81.5, r=64: 82.2 → 81.4 | r=32 | 81.46 |
| Financial PhraseBank | SimplexLoRA | r=1: 80.5 → 76.6, r=2: 81.5 → 81.7, r=4: 82.9 → 81.8, r=8: 82.1 → 81.8, r=16: 82.2 → 81.6 | r=4 | 81.80 |
| Financial PhraseBank | Prefix | nvt=5: 76.9 → 76.6, nvt=10: 76.7 → 75.5, nvt=20: 76.8 → 77.7, nvt=50: 78.0 → 77.3, nvt=100: 77.8 → 77.8 | nvt=50 | 77.30 |
| Financial PhraseBank | Prompt | nvt=5: 26.8 → 27.5, nvt=10: 33.9 → 33.4, nvt=20: 57.2 → 51.5, nvt=50: 72.0 → 67.3, nvt=100: 71.6 → 67.7 | nvt=50 | 67.30 |
| Dolly-15K IE | LoRA | r=1: 40.2 → 36.7, r=4: 41.7 → 38.7, r=8: 40.5 → 39.4, r=16: 41.5 → 40.8 | r=4 | 38.74 |
| Dolly-15K IE | SimplexLoRA | r=1: 36.9 → 36.6, r=4: 42.0 → 38.4, r=8: 40.8 → 39.7 | r=4 | 38.35 |
| Dolly-15K IE | Prefix | nvt=5: 31.3 → 33.9, nvt=20: 30.0 → 34.4, nvt=100: 31.5 → 30.6 | nvt=100 | 30.58 |
| DialogSum | LoRA | r=1: 31.6 → 36.4, r=4: 31.8 → 37.8, r=8: 32.1 → 37.3, r=16: 31.8 → 37.9 | r=8 | 37.25 |
| DialogSum | SimplexLoRA | r=1: 31.7 → 36.0, r=4: 32.1 → 37.7, r=8: 32.3 → 37.9 | r=8 | 37.87 |
| DialogSum | Prefix | nvt=5: 29.6 → 35.0, nvt=20: 30.3 → 35.5, nvt=100: 30.8 → 35.7 | nvt=100 | 35.71 |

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

| run | unmerged | merged | latency unmerged (ms) | latency merged (ms) |
|---|---|---|---|---|
| main_dialogsum_dora_s42 | 37.40 | 37.26 | 1550.5 | 668.8 |
| main_dialogsum_lora_custom_s42 | 36.39 | 36.47 | 1322.2 | 1051.7 |
| main_dialogsum_lora_s42 | 36.97 | 37.35 | 1395.0 | 1198.5 |
| main_dialogsum_simplex_s42 | 37.81 | 37.65 | 828.9 | 591.1 |
| main_dolly_dora_s42 | 40.28 | 40.61 | 2682.2 | 1420.8 |
| main_dolly_lora_custom_s42 | 41.68 | 41.35 | 1946.5 | 2088.3 |
| main_dolly_lora_s42 | 39.42 | 39.27 | 495.9 | 445.4 |
| main_dolly_simplex_s42 | 39.70 | 39.54 | 797.4 | 987.9 |
| main_phrasebank_dora_s42 | 79.72 | 80.09 | 108.6 | 69.0 |
| main_phrasebank_lora_custom_s42 | 80.61 | 80.61 | 181.5 | 94.9 |
| main_phrasebank_lora_s42 | 79.72 | 79.36 | 83.0 | 62.9 |
| main_phrasebank_simplex_s42 | 82.04 | 82.04 | 182.0 | 143.5 |

### 7.3 Quantization and QLoRA

QLoRA was first evaluated at matched rank on Flan-T5-small in the main tables ("QLoRA-4bit" row). To study quantization where weights are a larger share of memory, we repeated it on **Flan-T5-base (248M)**:

* LoRA on an unquantized fp32 base;
* LoRA on an 8-bit (LLM.int8) base;
* QLoRA with a 4-bit NF4 or FP4 base, with and without double quantization (DQ);
* full fine-tuning.

| Task | Variant | Score | Trainable | Peak train MB | Train s † |
|---|---|---|---|---|---|
| DialogSum | LoRA (fp32 base) | 40.45 | 884,736 | 10858 | 508 |
| DialogSum | QLoRA NF4 + DQ | 40.51 | 884,736 | 11489 | 572 |
| DialogSum | Zero-shot | 30.29 | 0 | - | - |
| Dolly-15K IE | LoRA (fp32 base) | 52.23 | 884,736 | 7177 | 405 |
| Dolly-15K IE | QLoRA NF4 + DQ | 51.29 | 884,736 | 7121 | 325 |
| Dolly-15K IE | Zero-shot | 29.12 | 0 | - | - |
| Financial PhraseBank | Full FT (fp32 + bf16 compute) | 86.51 | 247,577,856 | 7552 | 3435 |
| Financial PhraseBank | LoRA (fp32 base) | 85.18 | 884,736 | 4846 | 145 |
| Financial PhraseBank | QLoRA FP4 + DQ | 84.87 | 884,736 | 4629 | 179 |
| Financial PhraseBank | LoRA + INT8 base | 85.30 | 884,736 | 4975 | 435 |
| Financial PhraseBank | QLoRA NF4 + DQ | 85.89 | 884,736 | 4629 | 277 |
| Financial PhraseBank | QLoRA NF4 (no DQ) | 85.94 | 884,736 | 4636 | 206 |
| Financial PhraseBank | Zero-shot | 38.71 | 0 | - | - |

Score = Macro-F1 (PhraseBank), token-F1 (Dolly-IE), ROUGE-L (DialogSum). † Wall-clock times were measured with other experiments sharing the GPU (the Full FT run overflowed GPU memory and is about 10× inflated); see the isolated benchmark below for clean speed numbers.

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

**Prefix re-parameterisation (MLP), as in the original paper:** Li & Liang (2021) train the prefix through an MLP (prefix = MLP(P′)) for stability. With the learning rate tuned for the plain prefix (0.1), the MLP version **diverged** (24.5 Macro-F1, i.e. collapsed). With a learning rate of 10⁻³ it trains normally and reaches **77.4 Macro-F1** (validation 78.4), the same as the plain prefix (77.1). On this model the re-parameterisation therefore changes the *optimal learning rate*, not the final quality. It also needs 3.36M training-time parameters, against 123k for the plain prefix. The MLP can be discarded after training, leaving only the 123k prefix values.

**LoRA + Prefix** (§7.1) does not improve on LoRA alone on PhraseBank or Dolly-IE (81.9 vs 82.1, 38.9 vs 40.1). On DialogSum it is better (38.1 vs 37.3), so the prefix adds complementary capacity mainly for generation.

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

On DialogSum the Houlsby-style placement (adapters after attention and after the FFN) gives ROUGE-L **38.26**, against 38.09 for the FFN-only adapter. The difference (+0.2) is within run-to-run noise, at 2.5× the parameters. For generation too, the cheaper FFN-only placement is sufficient.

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

### 7.6 Training cost, memory and inference overhead (isolated benchmark)

The wall-clock times in the main tables were measured while several experiments shared the GPU, so they are only indicative. For clean numbers we benchmarked every method **alone on the GPU**:

* **Training:** 30 steps on a fixed batch of 16 × 512-token inputs (bf16).
* **Weight memory:** the bytes actually stored for weights and adapters.
* **Peak training memory.**
* **Batch-1 generation latency (32 tokens):** measured *right after* the plain base model under identical conditions. The overhead percentage therefore cancels out clock and thermal drift.

| Model | Method | Trainable | % | Weights MB | ms / step | Peak train MB | Adapter ckpt MB | Latency 32 tok (ms) | Merged (ms) |
|---|---|---|---|---|---|---|---|---|---|
| flan-t5-small | Full FT | 76,961,152 | 100.000 | 294 | 151.6 | 5712 | 293.58 | 332.7 | - |
| flan-t5-small | LoRA | 344,064 | 0.445 | 295 | 127.2 | 4377 | 1.31 | 444.9 | 349.0 |
| flan-t5-small | DoRA | 362,496 | 0.469 | 295 | 165.1 | 4765 | 1.38 | 686.3 | 345.5 |
| flan-t5-small | SimplexLoRA | 344,064 | 0.445 | 295 | 135.4 | 4380 | 1.31 | 449.7 | 346.6 |
| flan-t5-small | QLoRA-NF4 | 344,064 | 0.445 | 176 | 163.3 | 4655 | 1.31 | 594.5 | - |
| flan-t5-small | Prefix | 122,880 | 0.159 | 294 | 72.7 | 1789 | 0.47 | 359.9 | - |
| flan-t5-small | Prompt | 20,480 | 0.027 | 294 | 125.4 | 4159 | 0.08 | 364.9 | - |
| flan-t5-small | P-Tuning | 808,448 | 1.040 | 297 | 131.5 | 4458 | 3.08 | 349.4 | - |
| flan-t5-small | (IA)³ | 34,816 | 0.045 | 294 | 126.9 | 4861 | 0.13 | 410.6 | - |
| flan-t5-small | Adapter | 1,057,792 | 1.356 | 298 | 121.5 | 3850 | 4.04 | 388.0 | - |
| flan-t5-small | LoRA+Prefix | 466,944 | 0.603 | 295 | 139.3 | 4412 | 1.78 | 480.7 | - |
| flan-t5-small | LoRA+Adapter | 1,401,856 | 1.789 | 299 | 138.2 | 4483 | 5.35 | 484.1 | - |
| flan-t5-base | Full FT | 247,577,856 | 100.000 | 944 | 496.9 | 15174 | 944.43 | 492.4 | - |
| flan-t5-base | LoRA | 884,736 | 0.356 | 948 | 376.5 | 11450 | 3.38 | 658.4 | 534.1 |
| flan-t5-base | QLoRA-NF4 | 884,736 | 0.356 | 412 | 418.4 | 12160 | 3.38 | 902.4 | - |
| flan-t5-base | LoRA + INT8 base | 884,736 | 0.356 | 489 | 566.8 | 14034 | 3.38 | 1705.3 | - |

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

### 7.8 Stress test: a task where LoRA fails (knowledge injection)

§7.7 collected the places where LoRA under-performs in the main experiments. To show a **clear, controlled failure case**, we designed a task that targets LoRA's known weakness: learning a large amount of genuinely *new* information (Biderman et al., 2024).

**Task.** The model must memorise N random facts of the form *"What is the secret passcode of agent Gurilo Shilefa?" → "8113"*.

* Agent names are random syllable strings and passcodes are random 4-digit numbers, so nothing can be reused from pre-training.
* Every fact must be **stored in the trainable parameters**.
* Recall is the exact-match accuracy on the same N facts, so this is a pure capacity test, not generalization.
* Every method trains for the same 100 epochs (batch 32, its usual learning rate). In a calibration run, even full fine-tuning recalled only 2.6% of 500 facts after 20 epochs, so a long budget is needed.

| Method | Trainable params | 500 facts | 2,000 facts |
|---|---|---|---|
| Zero-shot | 0 | – | 0.0 |
| Full FT | 76,961,152 | 100.0 | 100.0 |
| LoRA r=64, all linear layers | 10,223,616 | 55.2 | – |
| LoRA r=64, LR ×10 | 2,752,512 | 0.0 | – |
| LoRA r=64 | 2,752,512 | 9.4 | 2.1 |
| LoRA r=8 | 344,064 | 7.0 | 0.7 |
| LoRA r=1 | 43,008 | 1.0 | 0.1 |
| (IA)³ | 34,816 | 2.4 | 0.8 |

![Figure 11. Knowledge-injection stress test: exact-match recall of N random facts after 100 epochs.](../figures/stress_knowledge_injection.png)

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

### 7.9 A real-data failure case: molecules (ChEBI-20)

The knowledge-injection test (§7.8) is synthetic. To check that LoRA's weakness also appears on a **real, published benchmark**, we used **ChEBI-20** (Edwards et al., 2022). It pairs about 33k molecules from the ChEBI database with expert-written descriptions and was introduced with MolT5, a T5 model pre-trained on chemistry.

Molecules are written as **SMILES** strings, e.g. aspirin = `CC(=O)Oc1ccccc1C(=O)O`. This is a "language" Flan-T5 never saw in pre-training.

* **Text → molecule (the test):** generate the SMILES from the English description. The model must learn a new output language with strict syntax.
* **Molecule → text (the contrast):** describe a given molecule. The output is ordinary English, which Flan-T5 already writes well.

**Setup.**

* **Data:** 25,674 training pairs (molecules longer than 256 tokens, 3% of the data, are dropped) and the first 1,000 test molecules.
* **Training:** 3 epochs for every method, at its usual learning rate.
* **Metrics for text → molecule** (as in MolT5): exact match after RDKit canonicalisation; validity (the SMILES parses to a real molecule); Morgan-fingerprint Tanimoto similarity to the correct molecule (0 if invalid).
* **Metrics for molecule → text:** token F1 and ROUGE-L.

*Tokenizer issue.* Flan-T5's vocabulary has **no backslash**, the SMILES symbol for bond direction used by 15% of ChEBI-20 molecules. Without a fix, those molecules cannot even be written, so every method would fail on them. We map `\` to the unused character `!` before tokenization and back before scoring, which makes 100% of molecules round-trip exactly.

| Method | Trainable | % | Exact match | Validity | Morgan similarity |
|---|---|---|---|---|---|
| Zero-shot | 0 | 0.000 | 0.0 | 0.0 | 0.0 |
| Full FT | 76,961,152 | 100.000 | 1.6 | 89.6 | 35.7 |
| LoRA r=8 (q,v) | 344,064 | 0.445 | 0.1 | 89.1 | 21.0 |
| LoRA r=64, all linear layers | 10,223,616 | 11.726 | 0.6 | 88.6 | 29.9 |
| (IA)³ | 34,816 | 0.045 | 0.0 | 69.2 | 10.4 |
| Prefix-Tuning | 122,880 | 0.159 | 0.1 | 99.7 | 10.0 |

| Method | Trainable | % | Token F1 | ROUGE-L |
|---|---|---|---|---|
| Zero-shot | 0 | 0.000 | 0.2 | 0.8 |
| Full FT | 76,961,152 | 100.000 | 46.0 | 44.7 |
| LoRA r=8 (q,v) | 344,064 | 0.445 | 37.6 | 37.5 |

**Findings.**

1. **Zero-shot Flan-T5 cannot write molecules at all:** 0% validity. It answers with chemical *names* ("Glucosamine", "loperamide") instead of SMILES. Every SMILES produced after training was learned from ChEBI-20.
2. **Every method learns the SMILES syntax; only full fine-tuning learns the content.**
   * LoRA r = 8 produces valid molecules as often as full fine-tuning (89.1% vs 89.6%).
   * But its molecules are far less similar to the correct one (Morgan similarity **21.0 vs 35.7**, i.e. 59% of full FT).
   * It gets the exact molecule right **16× less often** (0.1% vs 1.6%).

   LoRA learns *how* to write a molecule, but not the large amount of new chemical knowledge needed to map a description to the *right* structure.
3. **More LoRA capacity in the right place helps, but does not close the gap.** LoRA r = 64 on all linear layers (10.2M parameters, 11.7%) raises similarity to 29.9 and exact match to 0.6%, but stays clearly below full fine-tuning. This is the same pattern as the knowledge-injection test (§7.8): adapting the feed-forward layers matters, yet a low-rank update still learns less.
4. **The smallest PEFT methods fail completely.**
   * (IA)³ reaches only 69% validity and 10.4 similarity.
   * Prefix-Tuning **collapses**: its 99.7% validity is misleading, because it outputs the *same* simple molecule (benzoic acid, `C1=CC(=CC=C1)C(=O)O`) for 15 of 20 sample descriptions, ignoring the input. High validity alone is not evidence of learning, which is why similarity and exact match are needed.
5. **The contrast direction shows the cause is the new output language.**
   * Molecule → English text: LoRA reaches ROUGE-L **37.5 vs 44.7** for full fine-tuning, i.e. **84%** of the full-FT gain over zero-shot (0.8).
   * Text → molecule: LoRA reaches only **59%** (similarity).
   * The input molecules are identical in both directions. LoRA copes much better when the output is a language the model already writes. Captioning still lags full FT, because reading SMILES is also new.

**Conclusion.** ChEBI-20 confirms on real data what the synthetic test showed. LoRA is close to full fine-tuning when the task re-uses what the model already knows (§7.1: 81–98% of the gain; captioning here: 84%). It **fails when the task requires substantial new knowledge or a new output language** (59%, and 16× fewer exact molecules). Larger, all-layer LoRA narrows but does not close the gap, and the smallest methods collapse. For adapting a general language model to a new scientific "language", full fine-tuning (or a domain-pre-trained model such as MolT5) is needed.

## 8. Comparison with existing state of the art

We compare against published results on the same datasets. Model sizes, training budgets and evaluation details differ, so we state each difference explicitly. Throughout, *comparable* means within about 1–2 points.

### 8.1 Financial PhraseBank vs. FinBERT

FinBERT (Araci, 2019) is BERT-base (110M) further pre-trained on financial text and then fully fine-tuned. Its reported result on the same 4,846-sentence "all data" version is **accuracy 0.86, F1 0.84**, using a split of about 3,100 training sentences (the same size as ours) and 10-fold cross-validation.

| Model | Trainable params | Accuracy | Macro-F1 | Verdict vs. FinBERT |
|---|---|---|---|---|
| LSTM (Araci, 2019) | all | 0.71 | 0.64 | |
| ULMFit (Araci, 2019) | all | 0.83 | 0.79 | |
| **FinBERT** (Araci, 2019), 110M, domain pre-trained | all (110M) | **0.86** | **0.84** | (reference) |
| Ours: Flan-T5-small full FT (77M) | 77M | 0.84 | 0.83 | slightly below (−1 to −2 points) |
| Ours: Flan-T5-small **LoRA** | **0.34M** | 0.83 | 0.82 | comparable, −2 points, with 320× fewer trainable parameters |
| Ours: Flan-T5-base full FT (248M) | 248M | **0.87** | **0.87** | **better** (+1 / +3) |
| Ours: Flan-T5-base **QLoRA NF4** | **0.88M** | **0.86** | **0.86** | **matches or better** with a 4-bit frozen base |

**Conclusion.** A general-purpose instruction-tuned model adapted with only 0.36% trainable parameters (Flan-T5-base + QLoRA) **matches FinBERT**, a model that needed domain-specific pre-training plus full fine-tuning. The 77M model with LoRA is within 2 points of it.

*Differences in setup:* FinBERT reports 10-fold cross-validation, while we report one fixed test split (mean of 3 seeds for Flan-T5-small, 1 seed for Flan-T5-base). The F1 of FinBERT is the average over classes (macro). The comparison is therefore approximate.

### 8.2 DialogSum vs. the dataset paper

Chen et al. (2021) report ROUGE on the DialogSum test set **averaged over the three human references**. Our main metric instead takes the best-matching reference, so we re-evaluated the key models under the paper's protocol (`sota_*` runs, same 500 test dialogues).

| Model | Params | ROUGE-1 | ROUGE-2 | ROUGE-L | Source |
|---|---|---|---|---|---|
| Transformer, no pre-training | ~60M | 35.91 | 8.74 | 33.50 | Chen et al. (2021) |
| UniLMv2-base | 110M | 47.04 | 21.13 | 45.04 | Chen et al. (2021) |
| BART-large (full FT, 5,000 steps) | 406M | **47.28** | **21.18** | **44.83** | Chen et al. (2021) |
| **Ours: Flan-T5-small zero-shot** | 77M | 16.63 | 4.64 | 14.49 (Lsum 15.15) | this work |
| **Ours: Flan-T5-small full FT** | 77M | 39.22 | 14.85 | 31.60 (Lsum 34.61) | this work |
| **Ours: Flan-T5-small LoRA r=8 (0.45%)** | 77M | 37.26 | 13.56 | 30.02 (Lsum 32.78) | this work |
| **Ours: Flan-T5-small SimplexLoRA r₀=8 (0.42%)** | 77M | 37.43 | 13.97 | 30.18 (Lsum 33.14) | this work |
| **Ours: Flan-T5-small Prefix-Tuning (0.16%)** | 77M | 35.06 | 12.14 | 28.30 (Lsum 30.81) | this work |

**Conclusion.**

* **Flan-T5-small (77M) adapted for 1,558 steps beats the non-pre-trained Transformer baseline** on ROUGE-1 and ROUGE-2.
* **It falls short of BART-large and UniLMv2** by about 8 ROUGE-1 and 6–7 ROUGE-2 points. These models are 1.4–5× larger, pre-trained with a denoising objective that suits summarization, and trained for longer.
* **LoRA and SimplexLoRA reach about 95% of our full fine-tuning score** under the same protocol, with 0.4% of the parameters.

*Differences in setup:* Our ROUGE-L is the sentence-level LCS from Google's `rouge_score`. The paper's ROUGE-L comes from the original Perl ROUGE toolkit, which computes a summary-level LCS over sentence splits and is closer to our ROUGE-Lsum. ROUGE-L values from the two toolkits are therefore not directly comparable; ROUGE-1 and ROUGE-2 are.

### 8.3 Dolly-15K information extraction

There is no standard leaderboard for the Dolly-15K `information_extraction` subset, so we compare against zero-shot baselines of the same model family:

* Flan-T5-small zero-shot: 21.7 token-F1.
* Flan-T5-base zero-shot: 29.1 token-F1.

Every trained method on the **smaller** model exceeds the zero-shot score of the 3× **larger** model. Full fine-tuning (44.3) and LoRA (40.1) beat Flan-T5-base zero-shot by 15 and 11 points.

### 8.4 PEFT methods vs. their original papers

| Claim in the original paper | Our finding on Flan-T5-small | Verdict |
|---|---|---|
| LoRA ≈ full fine-tuning with ≪1% parameters (Hu et al.) | 81–98% of the full-FT gain at 0.45% parameters; within 1.1 points on PhraseBank | **confirmed** for classification, **partially** for extraction (−4.2) |
| Prefix-Tuning ≈ full FT, better in low data (Li & Liang) | 3–12 points below full FT at full data; close to full FT only at ~100 examples (§7.5) | **not confirmed** at full data; **partially** in low data |
| Prompt-Tuning needs scale (Lester et al.) | unstable, 46 Macro-F1 at 20 tokens; better with 50–100 tokens | **confirmed** |
| QLoRA NF4 ≈ 16-bit LoRA; FP4 worse (Dettmers et al.) | NF4 85.9 vs fp32-base LoRA 85.2 vs FP4 84.9 (Flan-T5-base, PhraseBank) | **confirmed** |
| SimplexLoRA ≥ LoRA, biggest gains at low rank (Shalygin et al.) | −0.6 / −0.3 / +0.6 at r = 8; +1.2 at r₀ = 4 (PhraseBank); worse at r₀ = 1 | **partially confirmed** (see §7.2 for why r₀ = 1 fails) |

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

## 10. Individual contributions

## 11. References

1. E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, W. Chen. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022. arXiv:2106.09685
2. X. L. Li, P. Liang. *Prefix-Tuning: Optimizing Continuous Prompts for Generation.* ACL 2021. arXiv:2101.00190
3. T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer. *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS 2023. arXiv:2305.14314
4. I. Shalygin, G. Davydenko, A. Veprikov, et al. *SimplexLoRA: Dynamic Rank Updating via Alternating Minimization with Simplex Projection.* Findings of EMNLP 2026. arXiv:2610.37206. Code: https://github.com/brain-lab-research/SimplexLoRA
5. B. Lester, R. Al-Rfou, N. Constant. *The Power of Scale for Parameter-Efficient Prompt Tuning.* EMNLP 2021. arXiv:2104.08691
6. X. Liu, Y. Zheng, Z. Du, M. Ding, Y. Qian, Z. Yang, J. Tang. *GPT Understands, Too* (P-Tuning). arXiv:2103.10385
7. H. Liu, D. Tam, M. Muqeeth, J. Mohta, T. Huang, M. Bansal, C. Raffel. *Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning* ((IA)³). NeurIPS 2022. arXiv:2205.05638
8. N. Houlsby, A. Giurgiu, S. Jastrzebski, et al. *Parameter-Efficient Transfer Learning for NLP.* ICML 2019. arXiv:1902.00751
9. J. Pfeiffer, A. Kamath, A. Rücklé, K. Cho, I. Gurevych. *AdapterFusion: Non-Destructive Task Composition for Transfer Learning.* EACL 2021. arXiv:2005.00247
10. S.-Y. Liu, C.-Y. Wang, H. Yin, et al. *DoRA: Weight-Decomposed Low-Rank Adaptation.* ICML 2024. arXiv:2402.09353
11. Q. Zhang, M. Chen, A. Bukharin, et al. *AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning.* ICLR 2023. arXiv:2303.10512
12. A. Aghajanyan, L. Zettlemoyer, S. Gupta. *Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning.* ACL 2021. arXiv:2012.13255
13. C. Raffel, N. Shazeer, A. Roberts, et al. *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (T5). JMLR 2020. arXiv:1910.10683
14. H. W. Chung, L. Hou, S. Longpre, et al. *Scaling Instruction-Finetuned Language Models* (Flan-T5). JMLR 2024. arXiv:2210.11416
15. T. Dettmers, M. Lewis, Y. Belkada, L. Zettlemoyer. *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale.* NeurIPS 2022. arXiv:2208.07339
16. J. Duchi, S. Shalev-Shwartz, Y. Singer, T. Chandra. *Efficient Projections onto the ℓ1-Ball for Learning in High Dimensions.* ICML 2008.
17. X. Zhang, J. Zhao, Y. LeCun. *Character-level Convolutional Networks for Text Classification* (AG News; used only for learning-rate selection). NeurIPS 2015.
18. M. Lewis, Y. Liu, N. Goyal, et al. *BART.* ACL 2020 (BART-large baseline on DialogSum).
19. C.-Y. Lin. *ROUGE: A Package for Automatic Evaluation of Summaries.* 2004.
20. P. Malo, A. Sinha, P. Korhonen, J. Wallenius, P. Takala. *Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts* (Financial PhraseBank). JASIST 2014.
21. M. Conover, M. Hayes, A. Mathur, et al. *Free Dolly: Introducing the World's First Truly Open Instruction-Tuned LLM* (databricks-dolly-15k). Databricks, 2023.
22. Y. Chen, Y. Liu, L. Chen, Y. Zhang. *DialogSum: A Real-Life Scenario Dialogue Summarization Dataset.* Findings of ACL 2021.
23. D. Biderman, J. Portes, J. J. G. Ortiz, et al. *LoRA Learns Less and Forgets Less.* TMLR 2024. arXiv:2405.09673
24. Twitter Financial News Sentiment dataset, HF `zeroshot/twitter-financial-news-sentiment`.
25. D. Araci. *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models.* arXiv:1908.10063, 2019.
26. M. Geva, R. Schuster, J. Berant, O. Levy. *Transformer Feed-Forward Layers Are Key-Value Memories.* EMNLP 2021. arXiv:2012.14913
C. Edwards, T. Lai, K. Ros, G. Honke, K. Cho, H. Ji. *Translation between Molecules and Natural Language* (MolT5, ChEBI-20). EMNLP 2022. arXiv:2204.11817

**Software and resources used:**
* HuggingFace `transformers`, `peft`, `datasets`, `accelerate`
* `bitsandbytes`
* PyTorch
* Google `rouge_score`
* scikit-learn, pandas, matplotlib, Gradio, python-docx

**Data and models:**
* Main datasets from the HuggingFace Hub: `atrost/financial_phrasebank`, `databricks/databricks-dolly-15k`, `knkarthick/dialogsum`, `zeroshot/twitter-financial-news-sentiment`.
* Learning-rate selection only: `fancyzhx/ag_news`.
* LoRA failure case: ChEBI-20 (`github.com/blender-nlp/MolT5`, `ChEBI-20_data/`); chemistry metrics computed with RDKit.
* Models: `google/flan-t5-small` and `google/flan-t5-base`.

**Code reuse.** No external project code was copied. The SimplexLoRA, LoRA, adapter and simplex-projection modules are our own implementations of the published algorithms. `peft` is used as a library for the reference LoRA, DoRA, QLoRA, Prefix, Prompt, P-Tuning and (IA)³ implementations.

## 12. AI conversation links

As required by the AI usage policy, the conversational-AI sessions used during the project are listed below. AI assistance was used for planning the experiment grid, implementation and debugging (for example the T5 prefix-tuning dimension bug and the transformers-5 hub-kernel slowdown), and for drafting report text. All code and results were run, checked and understood by the team.

* Claude (Anthropic), project planning, implementation, experiments and report drafting: *(paste share link)*
* *(add any other ChatGPT / Gemini / Claude links used by team members)*
