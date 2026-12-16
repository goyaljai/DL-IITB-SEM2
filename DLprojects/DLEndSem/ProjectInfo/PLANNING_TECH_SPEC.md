# Implementation Plan: Low-Resource Adaptation of Flan-T5-small

**Version:** 2.0 — replaces the v1 planning spec (v1 is kept in git commit `d5b044c`)
**Date:** 12 December 2026
**Team:** Aman, Jai, Udit, Mihir
**Status:** Draft for approval; decisions recorded in §13. **No code is written until this plan is approved.**
**Final submission:** 18 December 2026, so the plan runs on a 6-day schedule (§10).

---

## 0. What changed from v1

- **Scope is implementation only.** The research-paper analyses (already delivered) and the technical-understanding section (covered in the viva) are removed.
- **Methods grew from 5 tracks to 12 trained methods plus zero-shot**, following the refined project description: full fine-tuning, LoRA, DoRA, QLoRA, Prefix-Tuning, Prompt-Tuning, P-Tuning, bottleneck adapters, (IA)³, LoRA + Prefix, LoRA + Adapter, and SimplexLoRA built from scratch.
- **Fourth dataset changed from PubMedQA to ChEBI-20** (molecule → description). Reasoning is in §3.5.
- **New studies:** out-of-distribution test on financial tweets, forgetting test, low-data test, and inference speed for merged vs unmerged adapters.
- **Full fine-tuning is a baseline on every dataset.** At 77M parameters it fits easily on a 16 GB T4.
- **Compressed to 6 days.** Learning rates are tuned on PhraseBank only, DialogSum and ChEBI-20 get shorter training budgets, and the studies are cut down and split into priority tiers (§6, §8, §10).
- **Library research changed several design choices** (§2.4, §4.2): PEFT's Prefix-Tuning only reaches the T5 decoder, combinations need the AdapterHub `adapters` library, the two libraries need different `transformers` versions, and Flan-T5 must train in fp32 on a T4.

---

## 1. Goal and questions

**Goal:** understand how a pretrained model can be adapted cheaply, how each technique works internally, and what each trades off in quality, memory, compute and generalization. Every method runs on the same model, data, training budget and evaluation.

| # | Question | Experiment | Main output |
|---|----------|------------|-------------|
| Q1 | How close do PEFT methods get to full fine-tuning, and with how many parameters? | E1 core matrix | Score vs trainable-parameter plot per dataset; "gain recovered" table (§7.1) |
| Q2 | How much rank does LoRA really need? | E2 rank sweep | Score vs rank, near-domain tasks vs ChEBI-20 |
| Q3 | How much memory does 4-bit quantization save, and what does it cost in accuracy and speed? | E3 | LoRA vs QLoRA memory / time / quality table |
| Q4 | How many virtual tokens do prompt-based methods need? | E4 | Score vs number of virtual tokens |
| Q5 | Which methods cope best with very little training data? | E5 | Learning curves over training-set size |
| Q6 | Does adapting to one task make the model forget others? | E6 | Forgetting matrix (trained task × probe task) |
| Q7 | Do models still work on data from a different source (financial tweets instead of news)? | E7 | In-domain vs out-of-domain Macro-F1 |
| Q8 | Where does LoRA fall short? | E1 + E2 on ChEBI-20 | Gain recovered on ChEBI-20 vs the three core tasks |
| Q9 | What does each method cost at inference time, merged vs unmerged? | E8 | Latency and throughput table |

---

## 2. Fixed setup (applies to every run)

### 2.1 Model

`google/flan-t5-small`, loaded fresh from the same pinned checkpoint revision for every run.

| Property | Value |
|----------|-------|
| Parameters | ~77M |
| Layers | 8 encoder + 8 decoder |
| Hidden size (d_model) | 512 |
| Attention | 6 heads × 64 = 384-wide q/k/v/o projections |
| Feed-forward | gated (wi_0, wi_1: 512 → 1024; wo: 1024 → 512) |
| Vocabulary | 32,128 tokens; input embedding and LM head are **not** tied (16.4M params each, ~43% of the model together) |

### 2.2 Precision

- **fp32 for every non-quantized run.** Flan-T5 was pretrained in bf16 on TPUs; fp16 training overflows and produces NaN loss, and the T4 has no bf16 support.
- **QLoRA:** 4-bit NF4 weight storage with fp32 compute, so the only difference from LoRA is how the frozen weights are stored.

### 2.3 Hardware

- **All reported numbers come from one GPU type: NVIDIA T4 16 GB on Google Colab** (decided). Each run records the GPU name; memory and timing numbers from any other GPU are not used. A Kaggle T4 (same chip) is the emergency overflow if Colab quota runs out.
- The Mac is used for development and smoke tests only. QLoRA needs `bitsandbytes`, which needs CUDA, so QLoRA is only tested on the T4.

### 2.4 Software environment

The AdapterHub `adapters` library (v1.3.0) requires `transformers ~=4.57.6`, while the newest PEFT (0.22) targets `transformers` 5.x. To keep timings comparable, **every method runs in one pinned environment**:

| Package | Pin (confirmed on Day 1) | Why |
|---------|----------------------------|-----|
| `transformers` | 4.57.6 | Required by `adapters` 1.3.0 |
| `peft` | 0.18.x, or the newest release that works with 4.57.6 | PEFT maintainers have confirmed 0.18 + 4.57.3 on Flan-T5 |
| `adapters` | 1.3.0 | Bottleneck adapters and method combinations |
| `bitsandbytes` | latest CUDA build | QLoRA |
| `datasets` | ≥ 3 | Parquet loading |
| `evaluate`, `rouge-score`, `nltk`, `scikit-learn` | latest | Metrics |
| Python | 3.11+ | |

**Fallback if one environment can't hold both libraries:** two environments (PEFT and AdapterHub). LoRA runs in both as a calibration run, so any speed or memory difference between environments is measured rather than mixed into the results.

### 2.5 Fairness rules

1. Same data splits, prompt template, maximum lengths and decoding for every method on a dataset.
2. Same training budget per dataset (§6.1). Only the learning rate is tuned per method, from a 3-point grid scored on validation.
3. The checkpoint is chosen on validation; the test set is scored once per final configuration.
4. Low-rank methods (LoRA, DoRA, QLoRA, SimplexLoRA) all adapt the same 48 matrices: q and v in every attention block (encoder self-attention, decoder self-attention, decoder cross-attention). They all use rank 8 in the main comparison; E2 varies the rank.
5. Gradient checkpointing is off for every method, including QLoRA (PEFT's `prepare_model_for_kbit_training` turns it on by default; we disable it), so memory and time are compared like for like.

---

## 3. Datasets

### 3.1 Summary

| ID | Dataset | Role | Source | Size | Task | Primary metric | Secondary |
|----|---------|------|--------|------|------|----------------|-----------|
| D1 | Financial PhraseBank | Core | `takala/financial_phrasebank`, `sentences_50agree` | 4,846 → stratified 80/10/10 | Sentence → sentiment word | Macro-F1 | Accuracy, invalid-output rate |
| D2 | Dolly-15K information extraction | Core | `databricks/databricks-dolly-15k`, `category == information_extraction` | ~1.5k before filtering → 80/10/10 | Instruction + passage → answer | Token F1 | Exact match, ROUGE-L |
| D3 | DialogSum | Core | `knkarthick/dialogsum` | 12,460 train / 500 val / 1,500 test rows | Dialogue → summary | ROUGE-L | ROUGE-1, ROUGE-2 |
| D4 | ChEBI-20 | LoRA-weak | MolT5 GitHub, `blender-nlp/MolT5/ChEBI-20_data` | 33,008 pairs in the released files (26,407 / 3,301 / 3,300; the paper says 33,010); we use a fixed 10,000-pair training subset and 1,000-pair test subset (§6.1) | SMILES string → description | ROUGE-L | BLEU-2, BLEU-4 |
| OOD | Twitter Financial News Sentiment | Evaluation only (Q7) | `zeroshot/twitter-financial-news-sentiment`, validation split | 2,388 tweets | Tweet → sentiment word | Macro-F1 | Accuracy |
| FGT | SST-2 | Evaluation only (Q6) | `nyu-mll/glue`, `sst2` validation | 872 | Sentence → positive / negative | Accuracy | |

### 3.2 Prompt templates

Each input is an instruction plus the source text; the target is plain text.

```text
D1   Classify the sentiment of this financial news sentence as positive, neutral, or negative.
     Sentence: {sentence}
     Sentiment:                                                  → "positive" | "neutral" | "negative"

D2   {instruction}
     Context: {context}
     Answer:                                                     → {response}

D3   Summarize the following conversation.
     {dialogue}
     Summary:                                                    → {summary}

D4   Describe this molecule.
     SMILES: {smiles}
     Description:                                                → {description}

OOD  Same template as D1, with the tweet as the sentence. Labels: Bearish → negative, Bullish → positive, Neutral → neutral.
FGT  Is the sentiment of this sentence positive or negative?
     Sentence: {sentence}
     Sentiment:                                                  → "positive" | "negative"
```

### 3.3 Lengths and decoding

| Dataset | Max source tokens | Max target tokens | Decoding |
|---------|-------------------|-------------------|----------|
| D1 / OOD / FGT | 128 | 4 | Greedy |
| D2 | 512 | 128 | Greedy |
| D3 | 512 | 128 | Greedy |
| D4 | 512 | 256 | Greedy |

Greedy decoding everywhere keeps evaluation cheap and makes the speed measurements simple. Prompt-Tuning and P-Tuning prepend virtual tokens to the encoder input; the source text is still truncated at the limits above, so every method sees the same text.

### 3.4 Preparation notes per dataset

- **D1 Financial PhraseBank.** The Hub repo still contains a loading script, which current `datasets` versions reject. A parquet conversion exists (Hub PR #10). Day 1 picks one loading path and saves a local snapshot. No official splits exist: we make a stratified 80/10/10 split with seed 42 (~3,876 / 485 / 485) and save the example IDs. Licence is CC BY-NC-SA 3.0, so the repo stores split IDs, not the data.
- **D2 Dolly information extraction.** Keep rows with a non-empty context. Drop rows whose templated source exceeds 512 tokens or whose answer exceeds 128 tokens, and log how many were dropped. Fixed 80/10/10 split with seed 42. The test set is small (119 examples after filtering), so test scores get 95% bootstrap confidence intervals, and its forgetting probe (E6) uses all 119 instead of 200. Token F1 and exact match use SQuAD-style normalization (lowercase, strip punctuation and articles).
- **D3 DialogSum.** The official test set is 500 dialogues with 3 reference summaries each, and the Hub version has 1,500 test rows, so dialogues are expected to repeat. Day 1 confirms this. We then score ROUGE per dialogue against all references (taking the best match) and also report single-reference ROUGE for comparison with published numbers. Log how many dialogues are truncated at 512 tokens.
- **D4 ChEBI-20.** Three tab-separated files (CID, SMILES, description). In the released data the molecule's name is already replaced with "The molecule is …". Day 1 measures how often the T5 tokenizer produces unknown tokens on SMILES; if it is above 0.5%, we map the affected characters to placeholders, the same way for every method.
- **OOD tweets.** The data is imbalanced (about 65% neutral), so Macro-F1 is the primary metric. Only the validation split is used; nothing is trained on tweets.
- **FGT SST-2.** Flan-T5 already handles SST-2-style sentiment zero-shot, so it is a fair probe of "something the model could already do".

### 3.5 Fourth dataset: why ChEBI-20 should be hard for LoRA

**Published evidence.** Biderman et al. (2024), *LoRA Learns Less and Forgets Less*, found the largest LoRA-vs-full-fine-tuning gaps in domains far from pretraining. Code showed a bigger gap than math. On code, the common LoRA ranks (16 and 64) clearly trailed full fine-tuning and only rank 256 caught up. Full fine-tuning learned weight changes with 10–100× higher rank than typical LoRA settings, and the gap grew with more training data.

**Why ChEBI-20 fits that pattern:**
- The input is SMILES, a chemical notation that is essentially absent from Flan-T5's training data. It plays the role code played in Biderman et al., and unlike code it works with the T5 tokenizer (MolT5 trained T5 on SMILES with the stock tokenizer).
- It has 26k training pairs and is a generation task, the setting where the gap grew in that study.
- A published full fine-tuning reference exists: T5.1.1-small fine-tuned on ChEBI-20 reached ROUGE-L 0.545 and BLEU-4 0.415 (Edwards et al., 2022, after 50k steps). Our budget is smaller, so we expect lower absolute scores, but this confirms full fine-tuning can learn the task at this model size.
- Mechanism: q/v LoRA can only re-weight attention. Learning what SMILES fragments mean most likely needs changes to the token embeddings and feed-forward layers, which q/v LoRA never touches. E2 tests this by raising the rank and by adding feed-forward targets.
- ChEBI stands for "Chemical Entities of Biological Interest" (drugs, metabolites), which keeps the biomedical angle requested for this dataset.

**Why not PubMedQA (the v1 choice).** It is a 3-way yes / no / maybe classification task with only 1,000 expert-labelled examples. Classification is the setting where LoRA usually matches full fine-tuning, so it is unlikely to show a gap.

**Hypothesis.** On ChEBI-20, LoRA with q/v at rank 8 recovers clearly less of full fine-tuning's gain than on D1–D3. Raising the rank to 64 or more and adding feed-forward targets closes part of the gap.

**Pilot gate (Day 2, 14 Dec).** Run zero-shot, full fine-tuning and LoRA rank 8 for one epoch on the 10,000-pair training subset. If LoRA recovers 90% or more of full fine-tuning's gain, the dataset doesn't serve its purpose and we switch to the backup.

**Backup.** ChEBI-20 in the reverse direction (description → SMILES), where the decoder must write the unfamiliar notation. Metrics: BLEU, exact match and Levenshtein distance. It uses the same download.

---

## 4. Methods and how each will be coded

### 4.1 Overview

Parameter counts marked "~" are estimates; the Day 1 smoke tests record exact counts for every method.

| ID | Method | Family | Library and entry point | What trains on Flan-T5-small | Trainable params | Mergeable at inference |
|----|--------|--------|-------------------------|------------------------------|------------------|------------------------|
| B0 | Zero-shot | Baseline | `transformers` | Nothing | 0 | n/a |
| B1 | Full fine-tuning | Baseline | `transformers` `Seq2SeqTrainer` | Every weight | ~77M (100%) | n/a |
| M1 | LoRA | Low-rank | PEFT `LoraConfig(r=8, lora_alpha=16, target_modules=["q","v"])` | A and B on 48 q/v matrices | 344,064 (0.45%) | Yes |
| M2 | DoRA | Low-rank | PEFT `LoraConfig(..., use_dora=True)` | LoRA plus one magnitude vector per matrix | 362,496 | Yes |
| M3 | QLoRA | Low-rank | PEFT + `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=float32)` | Same as LoRA on a 4-bit base | 344,064 | Only by dequantizing the base |
| M4 | Prefix-Tuning | Learned prompts | PEFT `PrefixTuningConfig(num_virtual_tokens=20, prefix_projection=True)` | Key/value prefixes (decoder only, see §4.2) | ~ measured | No |
| M5 | Prompt-Tuning | Learned prompts | PEFT `PromptTuningConfig(num_virtual_tokens=20, prompt_tuning_init=TEXT)` | Virtual token embeddings | ~10–20k | No |
| M6 | P-Tuning | Learned prompts | PEFT `PromptEncoderConfig(num_virtual_tokens=20)` (MLP encoder) | Prompt-encoder network | ~ measured | No (prompt can be precomputed) |
| M7 | Bottleneck adapter | Adapter | `adapters` `SeqBnConfig(reduction_factor=16)` | Down/up projections after each feed-forward block | ~0.5M | No |
| M8 | (IA)³ | Adapter | PEFT `IA3Config` (T5 defaults: k, v, wo) | Learned scaling vectors | ~35k | Yes |
| M9 | LoRA + Prefix | Combination | `adapters` `ConfigUnion(LoRAConfig(r=8), PrefixTuningConfig(prefix_length=20))` | Both parts | Sum of parts | LoRA part only |
| M10 | LoRA + Adapter | Combination | `adapters` `ConfigUnion(LoRAConfig(r=8), SeqBnConfig(reduction_factor=16))` | Both parts | Sum of parts | LoRA part only |
| M11 | SimplexLoRA | Low-rank (2026) | From scratch in PyTorch (§5) | A and B at learned per-matrix ranks; importance weights during the search | ≤ 344,064 | Yes |
| C1 | LoRA (AdapterHub) | Control | `adapters` `LoRAConfig(r=8)` matched to M1's targets | Same as M1 | ≈ M1 | Yes |

**Why the LoRA count is exact:** each q or v matrix maps 512 → 384, so rank-8 LoRA adds 8 × (512 + 384) = 7,168 weights per matrix. There are 48 such matrices (8 encoder layers × 2, plus 8 decoder layers × 4), giving 344,064. DoRA adds a 384-wide magnitude vector per matrix: 48 × 384 = 18,432 more.

### 4.2 Coding notes and T5-specific issues

- **B0 zero-shot.** Same template, lengths and decoding as the trained runs. This also measures how much the model already knows, since Flan's training mixture includes sentiment and summarization tasks.
- **B1 full fine-tuning.** AdamW in fp32 needs about 1.2 GB for weights, gradients and optimizer states, plus activations. This fits a T4 for every dataset.
- **M1 LoRA.** PEFT's `"q"` and `"v"` targets match both self-attention and cross-attention, giving the 48 matrices above. α = 2r for every rank, matching the professor's notebook (r = 8, α = 16) and common practice.
- **M2 DoRA.** Same settings as LoRA. Each training step costs more because of the extra norm computation, which E8 and the training-time numbers will show. It merges like LoRA.
- **M3 QLoRA.**
  - `bitsandbytes` does not quantize embeddings or the LM head, so at most about 44M of the 77M weights become 4-bit. T5 also keeps its feed-forward `wo` layers in fp32 (another ~8M weights); Day 1 checks whether those are skipped too.
  - Expected weight memory is therefore roughly half of fp32, not one-eighth. Activations and optimizer states don't change, so the total saving on this small model will be modest. That is an expected result for Q3, not a bug.
  - Gradient checkpointing stays off (§2.5).
- **M4 Prefix-Tuning.**
  - PEFT injects the prefix through the attention cache (`past_key_values`), and the T5 encoder ignores that cache. PEFT documented in January 2026 that **Prefix-Tuning on encoder–decoder models only affects the decoder.** This matches the slides' plan ("train decoder K/V prefix"), but it is not the full method from the original paper.
  - AdapterHub implements prefixes inside the attention layers, so its prefix (used in M9) reaches the encoder too (confirmed). We therefore add an AdapterHub prefix-only control (C2) so M9 is compared like for like.
- **M5 Prompt-Tuning.** Initialized from the text of the task instruction, as in PEFT's seq2seq example. Lester et al. (2021) showed prompt tuning only catches up with full fine-tuning at around 10B parameters, so weak results on a 77M model are expected.
- **M6 P-Tuning.** PEFT's prompt encoder with an MLP. After training, the prompt can be computed once and cached, so inference cost is the same as Prompt-Tuning.
- **M7 bottleneck adapter.**
  - AdapterHub's `adapters.init(model)` is applied to the standard `T5ForConditionalGeneration`, so training and generation code is shared with the PEFT methods.
  - It uses a Pfeiffer-style adapter after the feed-forward block, with bottleneck size 512 / 16 = 32.
  - This follows the professor's notebook, which used AdapterHub `SeqBnConfig` on BERT.
- **M8 (IA)³.** PEFT's default T5 targets (k, v and the feed-forward output `wo`). It has the fewest trainable weights of any method here and needs a higher learning rate. The scaling vectors fold into the weights, so it is mergeable.
- **M9 and M10 combinations.**
  - These can't be built in PEFT: its mixed-adapter model rejects prompt-learning methods and has no bottleneck adapters. AdapterHub's `ConfigUnion` supports both.
  - To separate "combining helps" from "AdapterHub differs from PEFT", the combinations are compared against AdapterHub-only parts: C1 for LoRA, M7 for the adapter, and C2 for the prefix.
  - Combinations have more trainable weights than either part, so results are reported both raw and per parameter.
- **M11 SimplexLoRA.** Built from scratch; see §5.
- **C1 AdapterHub LoRA.** Exists only so the combinations have a same-library LoRA baseline. Day 1 checks that its parameter count matches M1's 344,064, which confirms it covers cross-attention too, and adjusts the configuration if not.

---

## 5. SimplexLoRA from scratch: design

### 5.1 How the method works (Shalygin et al., 2026)

1. Each LoRA adapter i gets an importance weight ωᵢ ≥ 0. The weights always sum to n (the number of adapters), so the total rank budget can't grow.
2. **Rank search, repeated K = 5 times:**
   - Train the adapters and the ω weights together for T = 10 steps.
   - Project ω back onto the set "non-negative, sums to n".
   - Resize each adapter to rank rᵢ = ⌊r₀ · ωᵢ⌋, reinitializing any adapter whose rank changed.
3. **Final training:** fix every ωᵢ to 1, reinitialize all adapters at their learned ranks, and train as ordinary LoRA.

The search takes K · T = 50 steps, under 5% of training.

### 5.2 Components to build (responsibilities only, no code yet)

| Component | Responsibility |
|-----------|----------------|
| `SimplexLoRALinear` layer | Wraps a frozen `nn.Linear`. Holds Aᵢ (rᵢ × 512) and Bᵢ (384 × rᵢ), the scaling factor, and ωᵢ (trainable only during the search). Output = W₀x + ωᵢ · scale · Bᵢ(Aᵢx). Supports `resize(new_rank)` (A re-initialized, B zeroed, as in standard LoRA) and `merge()`. |
| Injector | Replaces q and v in all 48 attention blocks: the same matrices as M1. |
| Simplex projection | Euclidean projection onto {ω ≥ 0, Σω = n} using the standard sort-based algorithm (Duchi et al., 2008). |
| Rank-search loop | K = 5 rounds of T = 10 joint steps. Loss = task loss + (λ/2)·‖ω − 1‖², with λ = 1e-4 and a separate learning rate of 5 for ω (the paper's BART-large settings, its closest model to Flan-T5). The adapters use AdamW at half the method's learning rate; ω uses plain SGD at learning rate 5 (our reading of the paper's "specialized update steps": an Adam step of size 5 would move every ω by ±5 per step). Then project and resize. |
| Final trainer | Fixes ω = 1, reinitializes, then trains with the same budget and learning-rate grid as LoRA. The search steps are added to the training-time measurement. |
| Rank logger | Records every adapter's rank after each round, for a heatmap of layer × {encoder self, decoder self, decoder cross} × {q, v}. |

### 5.3 Matching LoRA's budget

All 48 q/v matrices have the same shape (512 → 384), so a rank budget is exactly a parameter budget. With r₀ = 8, the sum of all ranks is at most 48 × 8 = 384, so SimplexLoRA never exceeds LoRA's 344,064 weights. Rounding down can lose a few ranks; we follow the paper (no redistribution) and report the actual count.

### 5.4 Tests that must pass before any experiment

1. **Equivalence with LoRA:** with every ω = 1 and uniform rank 8, the outputs match PEFT LoRA given identical A and B weights (max absolute difference < 1e-5).
2. **Projection:** the result is non-negative and sums to n; an input that already satisfies both is returned unchanged; on random vectors it matches a brute-force solver.
3. **Resize:** after each round the sum of ranks stays within budget, and the parameter count matches the formula.
4. **Gradients:** ω receives gradients during the search and none afterwards.
5. **Merging:** merged and unmerged outputs are equal.
6. **Final-stage cross-check:** a PEFT LoRA run with the learned ranks passed through `rank_pattern` reaches the same validation score within seed noise.
7. **Optional:** run the authors' code (`github.com/brain-lab-research/SimplexLoRA`) on the same tiny setup and compare the learned ranks.

### 5.5 Details we had to decide (implemented in `3_simplexlora.ipynb`)

- The scaling factor after a resize: α / rᵢ, as on our slides and as PEFT does with per-layer ranks (α fixed at 16).
- Which optimizer updates ω: plain SGD at learning rate 5 (see the rank-search row above).
- An adapter whose rank rounds down to 0 is dropped; it adds nothing to the output and has no weights.
- Test 6 has two parts: PEFT LoRA built with the learned ranks (`rank_pattern`) has exactly the same trainable weights as our model, and after the same short training on PhraseBank its validation Macro-F1 is within 15 points of ours. The two start from different random adapters, and the validation set in this test has only 64 sentences, so the margin is wide on purpose.
- `seconds_per_step` for SimplexLoRA divides the total time (search included) by all optimizer steps (search steps included).

---

## 6. Training protocol

### 6.1 Training budget per dataset (identical for every method)

| Dataset | Epochs | Effective batch | Validation scored | Checkpoint chosen by |
|---------|--------|-----------------|-------------------|----------------------|
| D1 | 5 | 16 | Every epoch, full validation set | Macro-F1 |
| D2 | 8 | 16 | Every epoch, full validation set | Token F1 |
| D3 | 2 | 16 | Every epoch, fixed 200-dialogue validation subset | ROUGE-L |
| D4 | 2, on a fixed 10,000-pair training subset | 16 | Every epoch, fixed 200-example validation subset | ROUGE-L |

Test sets: D1 and D2 in full, D3 all 500 test dialogues, D4 a fixed 1,000-pair test subset.

Shared settings: AdamW with weight decay 0.01, linear decay with 5% warmup, seed 42. Gradient accumulation is used only if a batch of 16 doesn't fit, and then for every method on that dataset.

The D3 and D4 budgets are cut to fit the 6-day schedule. Every method gets the same cut, so comparisons stay fair, but absolute ChEBI-20 scores will sit well below the published 50k-step reference.

### 6.2 Learning-rate grids (starting points, adjusted after the Day 1 smoke runs)

Grids are run on **D1 only**, where each run takes about 3 minutes. The best learning rate per method (by validation score) is then reused on D2–D4. A method's choice is made only once all 3 of its grid runs have finished; a run stopped by a run guard counts as finished but can't be chosen. This is a schedule compromise: a method whose best learning rate differs between datasets may be slightly under-tuned on D2–D4, and the report will say so.

| Method | Grid |
|--------|------|
| B1 full fine-tuning | 5e-5, 1e-4, 3e-4 |
| M1 LoRA, M2 DoRA, M3 QLoRA, M11 SimplexLoRA, C1 | 3e-4, 1e-3, 2e-3 |
| M4 Prefix-Tuning, C2 | 1e-3, 3e-3, 1e-2 |
| M5 Prompt-Tuning, M6 P-Tuning | 3e-3, 1e-2, 3e-2 |
| M7 bottleneck adapter | 1e-4, 5e-4, 1e-3 |
| M8 (IA)³ | 1e-3, 3e-3, 1e-2 |
| M9, M10 combinations | 3e-4, 1e-3, 2e-3 |

Tuning the learning rate per method matters: Biderman et al. found a per-method sweep was essential for a fair LoRA vs full fine-tuning comparison.

### 6.3 Default settings per method (main comparison)

| Method | Settings |
|--------|----------|
| LoRA, DoRA, QLoRA | r = 8, α = 16, dropout 0.05, targets q and v |
| SimplexLoRA | r₀ = 8, K = 5, T = 10, λ = 1e-4, ω learning rate 5 |
| Prefix-Tuning | 20 virtual tokens, reparameterization MLP during training |
| Prompt-Tuning | 20 virtual tokens, initialized from the instruction text |
| P-Tuning | 20 virtual tokens, MLP prompt encoder |
| Bottleneck adapter | Reduction factor 16 (bottleneck 32), after the feed-forward block |
| (IA)³ | PEFT defaults for T5 |
| LoRA + Prefix | LoRA r = 8 plus a 20-token prefix |
| LoRA + Adapter | LoRA r = 8 plus a bottleneck with reduction factor 16 |

The slides proposed choosing the LoRA rank from {4, 8, 16} on validation. Instead, the main comparison fixes r = 8 for every low-rank method so they share one budget, and E2 reports what changes with rank.

### 6.4 Seeds

- **Learning-rate selection** uses seed 42 on D1; the selected run counts as the first D1 seed.
- **Final configurations (decided):** 3 seeds (42, 43, 44) on D1 and D2, which are cheap and noisy; one seed (42) on D3 and D4.
- **Low-data study (E5):** always 3 seeds.
- Results report mean ± standard deviation where 3 seeds exist, and bootstrap confidence intervals on single-seed test scores.

---

## 7. Measurement protocol

### 7.1 Quality

- **Classification (D1, OOD, FGT):** normalize the generated word (lowercase, strip punctuation) and map it to a label. Anything else counts as wrong and is reported as the invalid-output rate. Macro-F1 and accuracy use scikit-learn.
- **Extraction (D2):** token F1 and exact match with SQuAD normalization, plus ROUGE-L because many answers are long.
- **Summaries and descriptions (D3, D4):** ROUGE-1/2/L from `rouge-score` with stemming. BLEU-2 and BLEU-4 for D4, computed the same way as MolT5's evaluation script so numbers are comparable with the published T5-small reference: SciBERT (`allenai/scibert_scivocab_uncased`) word pieces, NLTK corpus BLEU, no smoothing.
- **Gain recovered** = (method score − zero-shot score) ÷ (full fine-tuning score − zero-shot score). This is the main measure for Q1 and Q8.

### 7.2 Training cost

- Trainable parameters, total parameters and % trainable, counted the same way as the professor's notebook.
- Size of the saved adapter on disk, compared with a full fp32 copy of the model (~308 MB).
- **Peak GPU memory:** reset the peak counters before training; read the peak allocated and peak reserved memory after. Batch size and sequence lengths are the same for every method on a dataset.
- **Training time:** wall-clock time of the training loop excluding evaluation, plus time per optimizer step. SimplexLoRA includes its rank search.

### 7.3 Inference speed (E8)

- Fixed set of 200 test inputs per dataset, at batch sizes 1 and 16.
- Two measurements:
  - **End-to-end generation latency** with each method's natural output length.
  - **Fixed-length forward-pass throughput**, with the decoder fed a fixed-length target, so per-token overhead is compared without output length getting in the way.
- Batch size 1: 5 warm-up batches, then 20 timed batches. Batch size 16: 2 warm-up batches, then 10 timed batches. GPU synchronized before each timing; the median is reported. (Changed from "10 warm-up, median of 5" so each method takes about a minute.)
- **Variants measured:**
  - The base model, timed again inside every speed run so each "vs base" ratio compares two timings from the same session.
  - Every method unmerged.
  - LoRA, DoRA, (IA)³, SimplexLoRA and the LoRA part of the combinations, merged.
  - QLoRA, both 4-bit unmerged and merged into a dequantized fp32 model (a timing only; that model is not re-scored).
- **One GPU type for costs.** Every record stores the GPU name. Memory, time and speed tables use only runs on the GPU most runs used (the T4); scores use every run.

---

## 8. Experiments

Everything is split into three priority tiers so that, if the schedule slips, the most important results already exist.

- **Tier 1 (must have, done by end of 16 Dec):** every question gets at least a basic answer.
- **Tier 2 (should have, done by the 17 Dec 18:00 run freeze):** fuller sweeps and the remaining method × dataset cells.
- **Tier 3 (only if time is left):** listed at the end; not planned into the schedule.

| ID | Question | Tier 1 | Tier 2 | New training runs |
|----|----------|--------|--------|-------------------|
| E1 | Q1, Q8 | All 14 trained configurations (12 methods + C1 + C2) on D1 and D2. On D3 and D4: full fine-tuning, LoRA, DoRA, QLoRA, Prefix, Prompt, bottleneck adapter, (IA)³, SimplexLoRA. Zero-shot everywhere. ChEBI-20 pilot gate. | P-Tuning, LoRA + Prefix, LoRA + Adapter and the two AdapterHub controls (C1, C2) on D3 and D4 | ~130 |
| E2 | Q2, Q8 | — | LoRA q/v at r ∈ {1, 4, 16, 64} on D1; at r ∈ {4, 16, 64, 256} on D4; "all linear layers" (q, k, v, o, wi_0, wi_1, wo) at r ∈ {8, 64} on D4. Rank 8 comes from E1. | ~10 |
| E3 | Q3 | LoRA vs QLoRA at r = 8 on all four datasets (from E1, no new runs), plus 100-step memory-only runs at batch sizes 8, 16, 32 for full fine-tuning, LoRA and QLoRA on D3 | QLoRA at r ∈ {4, 16} on D1 (the matching LoRA runs come from E2) | ~11 short |
| E4 | Q4 | — | {5, 50, 100} virtual tokens × Prefix, Prompt, P-Tuning on D1 (20 tokens comes from E1) | ~9 |
| E5 | Q5 | — | D1 training sizes {32, 128, 512} (full size comes from E1) × full fine-tuning, LoRA, Prefix, Prompt, bottleneck adapter, (IA)³, SimplexLoRA × 3 seeds; at least 200 optimizer steps per run | ~63 short |
| E6 | Q6 | — | Inference only: the seed-42 E1 models of full fine-tuning, LoRA, DoRA, QLoRA, Prefix, Prompt, bottleneck adapter, (IA)³ and SimplexLoRA, scored on SST-2 and on fixed 200-example subsets of the other three task test sets. Forgetting = base zero-shot score − adapted score on the probe. | 0 |
| E7 | Q7 | Inference only: every D1-trained model scored on the 2,388 tweets, against its own in-domain score and the zero-shot base | — | 0 |
| E8 | Q9 | Inference only: the §7.3 protocol for every method on D1 and D3 | — | 0 |

**Tier 3 (only if time is left):** more seeds on D3 and D4, a DoRA rank sweep, D3 versions of E2/E4/E5, and training on the full ChEBI-20 training set.

### 8.1 Compute estimate

| Item | T4 GPU-hours |
|------|--------------|
| One run, for reference | D1 ~3 min, D2 ~6 min, D3 ~15 min, D4 ~12 min |
| E1 Tier 1 (including D1 learning-rate grids and seeds) | ~12 |
| E1 Tier 2 | ~2 |
| E2–E5 | ~4 |
| E6–E8 | ~3 |
| **Planned total** | **~21** |
| **With reruns and debugging (+40%)** | **~30, about 7–8 hours per member over 14–17 Dec** |

These are estimates; the Day 1 smoke runs measure real step times, and the schedule is re-checked that evening. Free Colab doesn't guarantee a T4 or long sessions, so at least one member should have Colab Pro or pay-as-you-go compute units. Kaggle's T4 (same chip) is the overflow.

---

## 9. Code architecture

The project is five Colab notebooks, one per stage, in the style of the professor's notebook (explanation, code, result, judge check). Training uses the Hugging Face `Trainer`.

```text
DLEndSem/
├── ProjectInfo/            # brief, slides, professor notebook, this plan, SIMPLE_PLAN.md
├── 1_data.ipynb            # settings, judge(), datasets D1–D4 + probes, prompts, metrics          (stages A–C)
├── 2_methods.ipynb         # train_model (Trainer + callback), every method builder, merge, speed, log (D, F)
├── 3_simplexlora.ipynb     # SimplexLoRA from scratch and its tests                                 (E)
├── 4_experiments.ipynb     # runner, plans smoke and H1–H9, job-level guards                        (G2, H)
├── 5_results.ipynb         # tables, charts, draft answers                                          (I)
├── data_cache/             # downloaded and split datasets (git-ignored)
├── results/                # runs.jsonl, predictions/, tables/, figures/
├── artifacts/              # saved trained weights (git-ignored; on Google Drive)
└── .nbsrc/                 # plain-text sources of the notebooks and local test tools (build.py, run_local.py)
```

Cells whose first line is `# [shared]` hold functions that later notebooks reuse: each later notebook runs those cells of the earlier notebooks with `load_shared(...)`, so nothing is copied twice.

**How a run works:** `execute` in notebook 4 takes a run spec (dataset, method, learning rate, seed, overrides), builds a fresh model with `build_model`, trains it with `train_model`, scores validation and test, measures cost, and appends one row to `results/runs.jsonl`. Every method builder returns the model plus a parameter report, so the trainer never needs method-specific code. Plans H1–H9 are lists of run specs; `run_plan` runs the unfinished ones and stops the job if its first training run or three runs in a row fail.

**Each row in `runs.jsonl` records:**
- Identity: run ID, experiment, dataset, method, hyperparameters, seed and learning rate.
- Parameters: trainable, total, % trainable, and adapter size on disk.
- Cost: peak memory (allocated and reserved), training time and time per step.
- Scores: validation and test metrics, and the invalid-output rate.
- Reproducibility: package versions, Python version and GPU name.

**Run IDs** follow `{experiment}_{dataset}_{method}_{key settings}_lr{lr}_s{seed}`. The launcher skips run IDs already present in `runs.jsonl`, so members can share one queue across Colab or Kaggle sessions and resume after a disconnect.

---

## 10. Schedule, owners and daily gates

**Ownership** (adjust to the team's preference). Each member builds, runs and writes up their own methods and studies.

| Member | Methods | Studies | Shared infrastructure |
|--------|---------|---------|-----------------------|
| Aman | LoRA, DoRA, QLoRA | E2 rank, E3 quantization, E8 speed | Metrics and speed benchmark |
| Jai | Prefix-Tuning, Prompt-Tuning, P-Tuning | E4 virtual tokens, E6 forgetting, E7 out-of-domain | Prompt templates, probe and tweet sets |
| Udit | Zero-shot, full fine-tuning, bottleneck adapter, (IA)³, LoRA + Prefix, LoRA + Adapter, AdapterHub LoRA control | — | Environment, data module, trainer wrapper, results registry |
| Mihir | SimplexLoRA (from scratch) | ChEBI-20 and its pilot gate, E5 low data | SimplexLoRA test suite |

**Day-by-day plan.** Whoever owns a method runs it on every dataset; Udit's runner is the only shared code path.

| Day | Date | Work | End-of-day gate |
|-----|------|------|-----------------|
| 1 | Sat 13 Dec | **Morning:** Udit pins the environment and publishes the method-builder interface (a builder takes a config and returns the model plus a parameter report) and a minimal runner. **Rest of day:** data loaders and splits for every dataset (Udit); low-rank builders and metrics (Aman); prompt builders, templates, tweet and SST-2 sets (Jai); SimplexLoRA layer, projection and injector with tests 1–3 (Mihir). Smoke test for every method on a T4: 20 training steps on 64 examples, generate, save/load, merge where applicable, memory and step time. Checks: SMILES unknown-token rate, AdapterHub prefix coverage of the encoder, AdapterHub LoRA parameter count. | Feasibility table green for every method except SimplexLoRA's final stage; all datasets load; step times recorded and compute plan re-checked |
| 2 | Sun 14 Dec | Zero-shot on all datasets and probes. Full fine-tuning on D1–D4. **ChEBI-20 pilot gate by midday.** Learning-rate grids on D1 for every method, each owner running their own. SimplexLoRA rank search and tests 4–6. | Pilot decided; best learning rate per method chosen; SimplexLoRA tests 1–5 pass |
| 3 | Mon 15 Dec | E1 Tier 1: extra D1 seeds, D2 (3 seeds), then D3 and D4, each owner running their own methods. SimplexLoRA joins E1. | E1 Tier 1 complete on D1 and D2; D3/D4 at least half done |
| 4 | Tue 16 Dec | Finish E1 Tier 1 on D3 and D4. Run E3 Tier 1, E7 and E8. Start Tier 2. Each owner starts writing their method section. | **All Tier 1 results in `runs.jsonl`** |
| 5 | Wed 17 Dec | Tier 2: E1 remainder, E2, E4, E5, E6. Aggregate tables and plots. **Run freeze at 18:00.** | Final tables and figures |
| 6 | Thu 18 Dec | Report and slides finished, final checks, **submission**. | Submitted |

**SimplexLoRA safeguard.** The rank search is the new part of SimplexLoRA and stays from scratch no matter what. If the from-scratch final-training stage isn't passing its tests by noon on Day 3, the final stage switches to PEFT LoRA with the learned ranks (`rank_pattern`), which test 6 already checks is equivalent. SimplexLoRA stays in every result either way, and the report states which final stage was used.

---

## 11. Risks and mitigations

| Risk | Mitigation |
|------|------------|
| 6-day schedule slips | Priority tiers (§8); daily gates (§10); runner and builder interface published on Day 1 morning so all four members build in parallel; run freeze at 18:00 on 17 Dec |
| `adapters` and PEFT can't share one environment | Two environments with a LoRA calibration run in each (§2.4) |
| fp16 NaN losses with Flan-T5 | fp32 everywhere; QLoRA computes in fp32 |
| Colab quota, session limits or a non-T4 GPU | At least one Colab Pro or pay-as-you-go account; Kaggle T4 as overflow; resumable run queue; GPU name recorded and checked |
| ChEBI-20 doesn't show a LoRA gap | Pilot gate on Day 2; backup is the reverse direction (description → SMILES) |
| Slow generation on D3 and D4 | 200-example validation subsets for checkpoint selection; batched generation; test scored once |
| Bugs in the from-scratch SimplexLoRA | The §5.4 tests must pass before any experiment, including equivalence with PEFT LoRA; Day 3 safeguard for the final stage (§10) |
| Prompt-based methods learn little on a 77M model | Expected from published results (Lester et al.); widen the learning-rate grid if the loss stays flat; report as a finding |
| QLoRA saves little memory on a 77M model | Expected (§4.2); E3 reports weight vs activation memory separately |
| Small Dolly test set | Bootstrap confidence intervals; 3 seeds |
| Overlap with Flan's training data | The zero-shot baseline shows what the model already knows; discussed in the report |

---

## 12. Out of scope

- Research-paper analyses (already delivered) and the technical-understanding material (covered in the viva).
- Models larger than Flan-T5-small.
- Other PEFT variants (AdaLoRA, VeRA, LoHa, and so on).
- Deployment, and any clinical or production use.

---

## 13. Decisions

**Recorded on 12 Dec:**

1. Fourth dataset: **ChEBI-20**, with the Day 2 pilot gate and the reverse-direction backup.
2. Seeds: **3 on PhraseBank and Dolly, 1 on DialogSum and ChEBI-20**.
3. GPU: **Colab T4** for every reported number.
4. Final submission: **18 Dec**, so the plan uses the 6-day schedule in §10.

**Still to approve before Day 1:**

5. The schedule cuts: learning rates tuned on PhraseBank only (§6.2), shorter DialogSum and ChEBI-20 budgets (§6.1), and the Tier 1 / Tier 2 split (§8).
6. The SimplexLoRA safeguard for the final training stage (§10).
7. The ownership table (§10).

---

## References

- Hu et al. (2021). LoRA. arXiv:2106.09685
- Liu et al. (2024). DoRA: Weight-Decomposed Low-Rank Adaptation. arXiv:2402.09353
- Dettmers et al. (2023). QLoRA. arXiv:2305.14314
- Li & Liang (2021). Prefix-Tuning. arXiv:2101.00190
- Lester et al. (2021). The Power of Scale for Parameter-Efficient Prompt Tuning. arXiv:2104.08691
- Liu et al. (2021). GPT Understands, Too (P-Tuning). arXiv:2103.10385
- Houlsby et al. (2019). Parameter-Efficient Transfer Learning for NLP. arXiv:1902.00751
- Liu et al. (2022). Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning ((IA)³). arXiv:2205.05638
- Shalygin et al. (2026). SimplexLoRA. EMNLP 2026 Findings, arXiv:2610.37206. Code: github.com/brain-lab-research/SimplexLoRA
- Biderman et al. (2024). LoRA Learns Less and Forgets Less. arXiv:2405.09673
- Edwards et al. (2022). Translation between Molecules and Natural Language (MolT5, ChEBI-20). arXiv:2204.11817. Data: github.com/blender-nlp/MolT5
- PEFT: Prefix tuning on encoder–decoder models affects only the decoder — huggingface/peft PR #2989 and discussion #2974 (January 2026)
- AdapterHub `adapters` 1.3.0 (requires `transformers ~=4.57.6`); method combinations: docs.adapterhub.ml/method_combinations.html
- PEFT mixed adapter types: huggingface.co/docs/peft/developer_guides/mixed_models
- Flan-T5 fp16 NaN issue: huggingface/transformers issue #23918
