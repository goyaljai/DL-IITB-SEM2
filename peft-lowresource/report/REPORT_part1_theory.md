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

{{T:Learning-rate selection}}

**Hardware.** One NVIDIA RTX 5080 Laptop GPU (16 GB), PyTorch 2.11 + CUDA 12.8, transformers 5.27, peft 0.22, bitsandbytes 0.51.

**Kaggle feasibility.** The code also runs on Kaggle (`notebooks/kaggle_runner.ipynb`; pass `--bf16 0` on a T4).
* The **core study** is about 50 runs: the main comparison on the three datasets plus the LoRA-rank and prefix-length selection. It takes roughly 4–6 GPU-hours on a Kaggle T4, inside the free weekly quota.
* The **extension studies** add about 150 more runs (extra seeds, low-data, quantization on Flan-T5-base, adapter variants). They can be split across the four members' Kaggle accounts with `--group`.
