# Results summary: parameter-efficient fine-tuning of FLAN-T5-small (final results, v4: sentiment = SEntFiN 1.0)

**Question.** How close can parameter-efficient fine-tuning (PEFT) methods get to full fine-tuning of FLAN-T5-small (about 77M weights), and at what cost in trainable weights, memory, speed and forgetting?

**Why v4.** FLAN-T5 was instruction-tuned on Financial PhraseBank, so the earlier sentiment numbers were partly measuring memorisation. v4 replaces PhraseBank with **SEntFiN 1.0** (entity-level sentiment in Indian financial news headlines), reruns every sentiment experiment on RunPod with the same per-method learning rates, and fills every DialogSum and ChEBI-20 cell with 3 seeds. Every cell in the tables below is a 3-seed mean ± std; nothing is "not run".

**Short answer.**
- **Sentiment (SEntFiN):** full fine-tuning scores 85.5; LoRA + Adapter (85.2) and the bottleneck adapter (84.5) come within 1 point. Zero-shot is only 41.7, so unlike PhraseBank the task really has to be learned.
- **Extraction (Dolly):** LoRA + Adapter scores 46.8 and beats full fine-tuning (45.8).
- **Summaries (DialogSum):** LoRA + Adapter scores 40.1 against 40.9 for full fine-tuning.
- **Molecules (ChEBI-20):** every cheap method falls short; the best is LoRA + Adapter at 36.1 against 40.0. Plain LoRA reaches only 21.2.

**LoRA + Adapter** is the best all-rounder: averaged over the four datasets it recovers 98% of full fine-tuning's improvement while training 1.13% of the weights. The bottleneck adapter (91%) and SimplexLoRA (90%) follow. (IA)³ is the cheapest strong option (85% with 0.05% of the weights). Prompt and prefix tuning are clearly weaker.

## Setup in brief

| Dataset | Task | Main score | Training examples |
|---|---|---|---|
| Sentiment (SEntFiN 1.0) | Sentiment toward a named entity in a financial news headline: positive / neutral / negative | Macro-F1 | 4,000 (headline, entity) pairs (stratified cap of 11,458) |
| Extraction (Dolly) | Pull the facts a question asks for out of a passage | Token F1 | 950 |
| Summaries (DialogSum) | Summarise an everyday two-person conversation | ROUGE-L | 12,460 |
| Molecules (ChEBI-20) | Write an English description of a molecule given as a SMILES string | ROUGE-L | 10,000 (fixed subset) |

**SEntFiN data.** Source: Hugging Face `tasksource/sentfin` (revision `d6294b768091ae7198051294c7fdeee2fbfbd224`), the SEntFiN 1.0 CSV from github.com/pyRis/SEntFiN (Sinha et al.). After repairing 13 quoting errors, removing duplicates and dropping contradictory labels: 14,318 (headline, entity) pairs from 10,679 headlines (neutral 5,466, positive 5,054, negative 3,798).
- One example per (headline, entity) pair. Prompt: "Classify the sentiment of this financial news headline toward the named entity as positive, neutral, or negative. Headline: {h} Entity: {e} Sentiment:".
- Split 80/10/10 **by headline** (all pairs of a headline stay in one split), stratified by each headline's majority label, seed 42: train 11,458 pairs, validation 1,424, test 1,436. Train is capped to a stratified 4,000 pairs (seed 42; neutral 1,524, positive 1,410, negative 1,066) to keep runs comparable in cost.
- Out-of-domain tweets use the same prompt with entity "overall".

- Scores are test-set scores on a 0–100 scale; higher is better.
- Each method uses one fixed learning rate, chosen earlier on validation data and reused unchanged on all four datasets and all seeds. The best epoch is picked on validation, so the test set was never used to make a choice.
- Every score is the mean ± standard deviation over 3 seeds (42, 43, 44). Zero-shot (no training) has no spread.
- **Gain recovered** = (method − zero-shot) ÷ (full fine-tuning − zero-shot) × 100. 100% means "as good as full fine-tuning"; below 0% means worse than the untrained model.

## Master comparison

| Method | Trainable weights | Share of model | Sentiment (SEntFiN), Macro-F1 | Extraction (Dolly), Token F1 | Summaries (DialogSum), ROUGE-L | Molecules (ChEBI-20), ROUGE-L |
|---|---|---|---|---|---|---|
| Zero-shot (no training) | 0 | 0.00% | 41.7 | 25.2 | 14.8 | 1.5 |
| Full fine-tuning | 76,961,152 | 100% | 85.5 ± 0.4 | 45.8 ± 1.2 | 40.9 ± 0.4 | 40.0 ± 0.4 |
| LoRA | 344,064 | 0.45% | 81.6 ± 0.5 | 43.0 ± 0.2 | 38.7 ± 0.2 | 21.2 ± 4.4 |
| DoRA | 362,496 | 0.47% | 81.5 ± 0.5 | 43.2 ± 1.5 | 38.6 ± 0.3 | 21.9 ± 7.0 |
| QLoRA | 344,064 | 0.45% | 81.8 ± 0.8 | 41.8 ± 0.4 | 38.7 ± 0.3 | 27.8 ± 4.5 |
| SimplexLoRA | 318,080 | 0.41% | 82.7 ± 0.2 | 44.6 ± 1.9 | 39.1 ± 0.2 | 31.3 ± 2.6 |
| Prefix-Tuning | 3,356,672 | 4.18% | 61.0 ± 2.8 | 17.7 ± 0.4 | 21.6 ± 1.6 | 14.4 ± 2.2 |
| Prompt-Tuning | 10,240 | 0.01% | 48.1 ± 0.2 | 21.3 ± 0.3 | 15.0 ± 0.5 | 0.9 ± 0.0 |
| P-Tuning | 338,944 | 0.44% | 69.5 ± 1.9 | 38.2 ± 1.6 | 36.4 ± 0.5 | 8.7 ± 1.1 |
| Bottleneck adapter | 532,992 | 0.69% | 84.5 ± 0.3 | 43.3 ± 2.5 | 39.6 ± 0.2 | 33.0 ± 3.3 |
| (IA)³ | 34,816 | 0.05% | 81.8 ± 0.6 | 42.6 ± 0.7 | 38.3 ± 0.3 | 30.1 ± 0.2 |
| LoRA + Prefix | 10,618,368 | 12.12% | 52.7 ± 25.4 | 18.5 ± 1.3 | 33.9 ± 0.5 | 33.5 ± 1.7 |
| LoRA + Adapter | 877,056 | 1.13% | **85.2 ± 0.8** | **46.8 ± 1.7** | **40.1 ± 0.3** | **36.1 ± 0.3** |
| LoRA (AdapterHub control) | 344,064 | 0.45% | 83.2 ± 0.6 | 42.0 ± 1.5 | 39.6 ± 0.2 | 31.2 ± 3.1 |
| Prefix (AdapterHub control) | 10,274,304 | 11.78% | 70.2 ± 2.2 | 18.4 ± 1.3 | 33.4 ± 0.1 | 31.7 ± 4.3 |

- Bold marks the best PEFT method on each dataset.
- Sources: `results/tables/main_sentfin.csv`, `results/tables/main_dolly.csv`, `results/tables/main_dialogsum.csv`, `results/tables/main_chebi.csv`. The shareable picture of this table is `results/share/peft_f1_scores_v4.png`.
- For Prefix-Tuning, P-Tuning and the prefix controls, the trainable-weight count includes a small network used only during training.

### Gain recovered (% of full fine-tuning's improvement over zero-shot)

| Method | Sentiment (SEntFiN) | Extraction (Dolly) | Summaries (DialogSum) | Molecules (ChEBI-20) | Average |
|---|---|---|---|---|---|
| LoRA + Adapter | 99.3 | 104.7 | 97.2 | 89.9 | 97.8 |
| Bottleneck adapter | 97.8 | 87.7 | 94.9 | 81.9 | 90.6 |
| SimplexLoRA | 93.7 | 94.0 | 93.2 | 77.4 | 89.5 |
| LoRA (AdapterHub control) | 94.8 | 81.5 | 95.2 | 77.2 | 87.2 |
| (IA)³ | 91.5 | 84.6 | 90.0 | 74.2 | 85.1 |
| QLoRA | 91.5 | 80.7 | 91.8 | 68.2 | 83.1 |
| DoRA | 90.9 | 87.2 | 91.3 | 52.8 | 80.6 |
| LoRA | 91.1 | 86.2 | 91.7 | 51.0 | 80.0 |
| P-Tuning | 63.3 | 63.2 | 82.9 | 18.7 | 57.0 |
| Prefix (AdapterHub control) | 65.0 | -33.0 | 71.3 | 78.3 | 45.4 |
| LoRA + Prefix | 25.1 | -32.5 | 73.1 | 83.1 | 37.2 |
| Prefix-Tuning | 44.0 | -36.5 | 25.9 | 33.4 | 16.7 |
| Prompt-Tuning | 14.7 | -19.0 | 0.6 | -1.7 | -1.4 |

Source: `results/tables/gain_recovered.csv` (average computed from it).

## Same metric on every dataset: Token F1

The four datasets use different main metrics (Macro-F1, Token F1, ROUGE-L), so their raw numbers cannot be compared with each other. To compare on one scale, Token F1 (the Dolly metric: word overlap between the answer and the reference, SQuAD-style normalisation) was recomputed for every method on all four datasets **from the saved test predictions, without retraining**. On SEntFiN the answer is one word, so Token F1 equals accuracy. DialogSum uses its primary reference summary. The original per-dataset metrics above are unchanged.

| Method | Sentiment (SEntFiN) | Extraction (Dolly) | Summaries (DialogSum) | Molecules (ChEBI-20) |
|---|---|---|---|---|
| Zero-shot (no training) | 50.07 | 25.22 | 10.34 | 0.78 |
| Full fine-tuning | 85.54 ± 0.47 | 45.80 ± 1.19 | 39.08 ± 0.31 | 40.99 ± 0.33 |
| LoRA + Adapter | 85.24 ± 0.73 | 46.76 ± 1.70 | 38.35 ± 0.54 | 36.30 ± 0.82 |
| Bottleneck adapter | 84.52 ± 0.33 | 43.27 ± 2.53 | 37.72 ± 0.20 | 31.54 ± 3.29 |
| SimplexLoRA | 82.71 ± 0.22 | 44.56 ± 1.90 | 37.34 ± 0.06 | 30.58 ± 3.03 |
| LoRA (AdapterHub control) | 83.15 ± 0.62 | 41.99 ± 1.52 | 37.82 ± 0.28 | 29.78 ± 3.11 |
| (IA)³ | 81.66 ± 0.54 | 42.62 ± 0.70 | 36.03 ± 0.22 | 29.07 ± 0.60 |
| QLoRA | 81.71 ± 0.79 | 41.83 ± 0.45 | 36.68 ± 0.49 | 26.06 ± 5.30 |
| DoRA | 81.41 ± 0.46 | 43.17 ± 1.47 | 36.60 ± 0.04 | 19.84 ± 7.82 |
| LoRA | 81.50 ± 0.49 | 42.97 ± 0.16 | 36.49 ± 0.30 | 18.88 ± 4.97 |
| P-Tuning | 69.41 ± 1.84 | 38.22 ± 1.64 | 34.01 ± 0.87 | 8.28 ± 3.28 |
| Prefix (AdapterHub control) | 69.89 ± 2.24 | 18.43 ± 1.27 | 31.80 ± 0.30 | 31.94 ± 2.91 |
| LoRA + Prefix | 58.10 ± 15.44 | 18.53 ± 1.30 | 32.77 ± 0.25 | 32.98 ± 1.64 |
| Prefix-Tuning | 34.21 ± 12.72 | 17.69 ± 0.37 | 20.37 ± 2.81 | 17.24 ± 6.32 |
| Prompt-Tuning | 53.62 ± 0.12 | 21.30 ± 0.26 | 10.69 ± 0.40 | 0.41 ± 0.00 |

**Gain recovered on the common metric** (% of full fine-tuning's Token-F1 improvement over zero-shot):

| Method | Sentiment (SEntFiN) | Extraction (Dolly) | Summaries (DialogSum) | Molecules (ChEBI-20) | Average |
|---|---|---|---|---|---|
| LoRA + Adapter | 99.1 | 104.7 | 97.5 | 88.3 | 97.4 |
| Bottleneck adapter | 97.1 | 87.7 | 95.3 | 76.5 | 89.2 |
| SimplexLoRA | 92.0 | 94.0 | 94.0 | 74.1 | 88.5 |
| LoRA (AdapterHub control) | 93.3 | 81.5 | 95.6 | 72.1 | 85.6 |
| (IA)³ | 89.1 | 84.6 | 89.4 | 70.4 | 83.3 |
| QLoRA | 89.2 | 80.7 | 91.6 | 62.9 | 81.1 |
| DoRA | 88.4 | 87.2 | 91.4 | 47.4 | 78.6 |
| LoRA | 88.6 | 86.2 | 91.0 | 45.0 | 77.7 |
| P-Tuning | 54.5 | 63.2 | 82.4 | 18.6 | 54.7 |
| Prefix (AdapterHub control) | 55.9 | -33.0 | 74.7 | 77.5 | 43.8 |
| LoRA + Prefix | 22.6 | -32.5 | 78.1 | 80.1 | 37.1 |
| Prefix-Tuning | -44.7 | -36.5 | 34.9 | 40.9 | -1.4 |
| Prompt-Tuning | 10.0 | -19.0 | 1.2 | -0.9 | -2.2 |

- On one common scale the ranking is the same as with the native metrics: **LoRA + Adapter** keeps 97% of full fine-tuning's gain on average, then Bottleneck adapter (89%) and SimplexLoRA (89%).
- ChEBI-20 is still the hardest dataset for every cheap method, and Prefix-Tuning and Prompt-Tuning stay at or below zero-shot on average.
- Sources: `results/tables/common_token_f1.csv`, `results/tables/common_gain_recovered.csv` (made by `proof/common_metric.py`); picture: `results/share/peft_common_metric_v4.png`.

## Results per dataset, with likely reasons

The reasons below are interpretations, not separately tested claims. They follow the "Why these results" slide of the final deck.

### Sentiment (SEntFiN), Macro-F1
- **Best PEFT method: LoRA + Adapter, 85.2 ± 0.8** (99.3% of the gain); full fine-tuning 85.5 ± 0.4; zero-shot 41.7.
- Next: Bottleneck adapter 84.5, LoRA (AdapterHub control) 83.2, SimplexLoRA 82.7, QLoRA 81.8, (IA)³ 81.8, LoRA 81.6.
- Weakest: P-Tuning 69.5, Prefix-Tuning 61.0, LoRA + Prefix 52.7, Prompt-Tuning 48.1.
- LoRA + Prefix is unstable here: one seed (43) collapsed to 23.6, an almost one-label answer, while seeds 42 and 44 reached 64.2 and 70.3; that is why its std is 25.4.
- **Likely reason:** entity-level sentiment is a new answer format (the label depends on which entity is named, and zero-shot gets only 41.7), but the model already understands financial language, so adapters and low-rank methods recover 88–99% with about 1% of the weights. Learned prompts cannot express this well.

### Extraction (Dolly), Token F1
- **Best PEFT method: LoRA + Adapter, 46.8 ± 1.7** (104.7% of the gain); full fine-tuning 45.8 ± 1.2; zero-shot 25.2.
- Next: SimplexLoRA 44.6, Bottleneck adapter 43.3, DoRA 43.2, LoRA 43.0, (IA)³ 42.6, LoRA (AdapterHub control) 42.0.
- Weakest: Prompt-Tuning 21.3, LoRA + Prefix 18.5, Prefix (AdapterHub control) 18.4, Prefix-Tuning 17.7.
- Below zero-shot: Prefix-Tuning, Prompt-Tuning, LoRA + Prefix, Prefix (AdapterHub control).
- **Likely reason:** there are only 950 training examples. Updating all 77M weights can overfit them, while a small add-on acts like a regulariser, which lets LoRA + Adapter edge past full fine-tuning. The gap is within the seed spread, so read it as "matches or beats".

### Summaries (DialogSum), ROUGE-L
- **Best PEFT method: LoRA + Adapter, 40.1 ± 0.3** (97.2% of the gain); full fine-tuning 40.9 ± 0.4; zero-shot 14.8.
- Next: LoRA (AdapterHub control) 39.6, Bottleneck adapter 39.6, SimplexLoRA 39.1, QLoRA 38.7, LoRA 38.7, DoRA 38.6.
- Weakest: LoRA + Prefix 33.9, Prefix (AdapterHub control) 33.4, Prefix-Tuning 21.6, Prompt-Tuning 15.0.
- **Likely reason:** long summaries need more ability to rewrite text than a small add-on gives, but the model already writes English, so the gap stays small.

### Molecules (ChEBI-20), ROUGE-L
- **Best PEFT method: LoRA + Adapter, 36.1 ± 0.3** (89.9% of the gain); full fine-tuning 40.0 ± 0.4; zero-shot 1.5.
- Next: LoRA + Prefix 33.5, Bottleneck adapter 33.0, Prefix (AdapterHub control) 31.7, SimplexLoRA 31.3, LoRA (AdapterHub control) 31.2, (IA)³ 30.1.
- Weakest: LoRA 21.2, Prefix-Tuning 14.4, P-Tuning 8.7, Prompt-Tuning 0.9.
- Below zero-shot: Prompt-Tuning.
- LoRA and DoRA vary a lot between seeds (std 4.4 and 7.0).
- **Likely reason:** SMILES strings are a new "language" the model never saw in pretraining (zero-shot 1.5). Learning it needs broad changes across the model. The rank study supports this: giving LoRA more capacity keeps improving the score.

## Efficiency: trainable weights, memory and speed

**Quality vs. cost, averaged over the four datasets** (% of full fine-tuning's improvement): LoRA + Adapter 98% (1.13% of weights), Bottleneck adapter 91% (0.69% of weights), SimplexLoRA 90% (0.41% of weights), LoRA (AdapterHub control) 87% (0.45% of weights), (IA)³ 85% (0.05% of weights), QLoRA 83% (0.45% of weights), DoRA 81% (0.47% of weights), LoRA 80% (0.45% of weights), P-Tuning 57% (0.44% of weights), Prefix (AdapterHub control) 45% (11.78% of weights), LoRA + Prefix 37% (12.12% of weights), Prefix-Tuning 17% (4.18% of weights), Prompt-Tuning -1% (0.01% of weights).
- **Best quality per weight:** (IA)³ gets 85% on average while training only 0.05% of the weights (34,816).
- **More weights do not mean better scores:** Prefix-Tuning trains 4.18% and LoRA + Prefix 12.12%, yet they average 17% and 37%.
- **SimplexLoRA vs. LoRA:** SimplexLoRA beats plain LoRA on 4 of 4 datasets (difference in gain recovered: Sentiment (SEntFiN) +2.6, Extraction (Dolly) +7.7, Summaries (DialogSum) +1.5, Molecules (ChEBI-20) +26.4) with no more weights. Its rank search keeps a total rank of 355–366 out of 384 and mainly moves rank between layers.
- Charts: `results/figures/trainable_weights.png`, `results/figures/score_vs_weights.png`.

**Training memory** (Summaries (DialogSum), 100 steps, peak MB; `results/tables/memory_vs_batch.csv`):

| Method | Batch 8 | Batch 16 | Batch 32 |
|---|---|---|---|
| Full fine-tuning | 4,572 | 8,199 | 15,460 |
| LoRA | 3,647 | 6,952 | 13,573 |
| QLoRA | 3,534 | 6,836 | 13,455 |

QLoRA saves only 1–3% over LoRA, likely because in a tiny model the activations, not the weights, take most of the memory.

**Answering speed** (Sentiment (SEntFiN), forward-pass time relative to the plain model, batch 1; 1.00 = same speed; `results/tables/speed_sentfin.csv`):
- Unmerged: Full fine-tuning 1.01, LoRA 1.24, DoRA 1.96, QLoRA 2.10, SimplexLoRA 1.25, Prefix-Tuning 1.04, Prompt-Tuning 1.00, P-Tuning 1.01, Bottleneck adapter 1.43, (IA)³ 1.20, LoRA + Prefix 1.66, LoRA + Adapter 1.82, LoRA (AdapterHub control) 1.57, Prefix (AdapterHub control) 1.50.
- Merged into the base weights: LoRA 1.02, DoRA 1.02, SimplexLoRA 1.01, (IA)³ 1.00, LoRA + Prefix 1.34, LoRA + Adapter 1.44, LoRA (AdapterHub control) 1.25.
- QLoRA merged into a full-precision base: QLoRA 1.00.

## Out-of-domain test: financial tweets

Every SEntFiN model was also scored, unchanged, on financial tweets (same three labels, entity "overall", a very different writing style; `results/tables/ood_tweets.csv`, `results/figures/ood_tweets.png`).

| Method | Sentiment (SEntFiN) | Tweets | Drop |
|---|---|---|---|
| Zero-shot | 41.7 | 29.0 | 12.7 |
| Full fine-tuning | 85.5 | 66.2 | 19.3 |
| LoRA | 81.6 | 64.5 | 17.2 |
| DoRA | 81.5 | 64.2 | 17.3 |
| QLoRA | 81.8 | 63.6 | 18.2 |
| SimplexLoRA | 82.7 | 63.8 | 18.9 |
| Prefix-Tuning | 61.0 | 30.6 | 30.4 |
| Prompt-Tuning | 48.1 | 29.0 | 19.2 |
| P-Tuning | 69.5 | 52.1 | 17.3 |
| Bottleneck adapter | 84.5 | 64.1 | 20.4 |
| (IA)³ | 81.8 | 64.1 | 17.6 |
| LoRA + Prefix | 52.7 | 44.6 | 8.2 |
| LoRA + Adapter | 85.2 | 65.0 | 20.2 |
| LoRA (AdapterHub control) | 83.2 | 64.7 | 18.5 |
| Prefix (AdapterHub control) | 70.2 | 56.8 | 13.4 |

- The average drop over all rows is 17.9 points. Best tweet score: Full fine-tuning, 66.2.
- The models that are best in-domain lose the most; zero-shot drops least because it had little to lose.

## Extra studies

### LoRA rank (`results/tables/lora_rank.csv`, `qlora_rank.csv`; seed 42)

| Dataset | Target layers | Rank | Score |
|---|---|---|---|
| Sentiment (SEntFiN) | q, v | 1 | 75.1 |
| Sentiment (SEntFiN) | q, v | 4 | 78.5 |
| Sentiment (SEntFiN) | q, v | 8 | 81.2 |
| Sentiment (SEntFiN) | q, v | 16 | 83.4 |
| Sentiment (SEntFiN) | q, v | 64 | 84.0 |
| Molecules (ChEBI-20) | q, v | 4 | 7.6 |
| Molecules (ChEBI-20) | q, v | 8 | 26.1 |
| Molecules (ChEBI-20) | q, v | 16 | 30.2 |
| Molecules (ChEBI-20) | q, v | 64 | 36.7 |
| Molecules (ChEBI-20) | q, v | 256 | 38.1 |
| Molecules (ChEBI-20) | all | 8 | 37.0 |
| Molecules (ChEBI-20) | all | 64 | 38.7 |

Sentiment gains a little from more rank; ChEBI-20 keeps improving up to rank 256, consistent with it needing more capacity.

### Number of virtual tokens (Sentiment (SEntFiN); `results/tables/virtual_tokens.csv`; seed 42)

| Virtual tokens | Prefix-Tuning | Prompt-Tuning | P-Tuning |
|---|---|---|---|
| 5 | 65.7 | 42.9 | 70.5 |
| 20 | 57.8 | 47.9 | 71.6 |
| 50 | 51.9 | 57.5 | 70.3 |
| 100 | 63.8 | 57.8 | 70.1 |

### Little training data (Sentiment (SEntFiN); `results/tables/low_data.csv`; 3 seeds per point)

| Method | 32 pairs | 128 pairs | 512 pairs | 4000 pairs |
|---|---|---|---|---|
| Full fine-tuning | 69.2 ± 2.4 | 71.8 ± 0.6 | 76.2 ± 0.9 | 85.5 ± 0.4 |
| LoRA | 69.2 ± 1.3 | 71.0 ± 0.5 | 70.5 ± 1.1 | 81.6 ± 0.5 |
| Prefix-Tuning | 45.9 ± 3.2 | 48.6 ± 3.7 | 52.5 ± 12.5 | 61.0 ± 2.8 |
| Prompt-Tuning | 42.8 ± 0.1 | 42.8 ± 0.0 (2 seeds) | 42.8 ± 0.0 (2 seeds) | 48.1 ± 0.2 |
| Bottleneck adapter | 67.5 ± 2.3 | 69.3 ± 2.9 | 73.4 ± 0.8 | 84.5 ± 0.3 |
| (IA)³ | 67.6 ± 2.1 | 68.9 ± 1.4 | 71.0 ± 1.0 | 81.8 ± 0.6 |
| SimplexLoRA | 67.7 ± 2.9 | 71.0 ± 0.5 | 72.9 ± 0.8 | 82.7 ± 0.2 |

Full fine-tuning is best at every training-set size. Two Prompt-Tuning low-data runs (128 pairs seed 43, 512 pairs seed 42) failed the training-loss guard and are excluded, so those two cells average 2 seeds.

### Forgetting (all four datasets; `results/tables/forgetting.csv`)

Each model trained on one dataset is scored on SST-2 (general sentiment) and the other three datasets; drop = zero-shot − new score (positive = forgot).

| Method | Average drop (points) |
|---|---|
| (IA)³ | 2.0 |
| Full fine-tuning | 2.6 |
| QLoRA | 2.9 |
| LoRA | 3.4 |
| DoRA | 4.2 |
| Prompt-Tuning | 5.4 |
| SimplexLoRA | 6.7 |
| Prefix-Tuning | 7.6 |
| Bottleneck adapter | 13.3 |

The full fine-tuning models for Dolly, DialogSum and ChEBI-20 were re-trained with the same code, config and seed for these probes (their weights had not been stored); the reported main scores are the original runs.

## Which technique when

- **Best quality at low cost on any task:** LoRA + Adapter (98% average, 1.13% of weights).
- **Cheapest strong option:** (IA)³ (85% average with 0.05% of the weights), which also forgets least.
- **Need to merge into the base model for full speed:** LoRA, DoRA, SimplexLoRA or (IA)³.
- **Genuinely new domain (ChEBI-20) or very little data:** full fine-tuning.
- **Avoid** Prompt-Tuning and Prefix-Tuning on a model this small, and treat LoRA + Prefix as unstable.

## What changed from v3 (PhraseBank)

- Zero-shot sentiment fell from 31.8 (PhraseBank) to 41.7 (SEntFiN) macro-F1, but trained scores are similar (full fine-tuning 83.2 → 85.5), so the task is learnable and no longer advantaged by pretraining.
- The best all-rounder changed from the bottleneck adapter to **LoRA + Adapter**, now that every method has 3 seeds on all four datasets (in v3, LoRA + Adapter had no ChEBI-20 runs and 1 seed on DialogSum).
- On sentiment, learned prompts fall much further behind (Prompt-Tuning 61.1 → 48.1, Prefix-Tuning 73.4 → 61.0), and LoRA + Prefix became unstable.
- Little data: on PhraseBank LoRA was narrowly best with 32 examples (72.1 vs 71.2); on SEntFiN full fine-tuning is best at every size (69.2 with 32 pairs).
- The ChEBI-20 conclusion (full fine-tuning keeps a clear lead) and the Dolly result (LoRA + Adapter beats full fine-tuning) are unchanged.

## Limitations

- One small model (FLAN-T5-small, 77M); results may differ for larger models.
- The learning rates were chosen once and reused; a per-dataset search might lift some methods, especially the prompt-style ones.
- SEntFiN train is capped at 4,000 of 11,458 pairs; the test set (1,436 pairs) is full.
- The same run on a different GPU type can differ by up to about 3 points; memory and speed numbers depend on the hardware.
- Models larger than 77M weights, other languages and tasks beyond these four datasets were not studied.

## Proof

All 266 reported test scores were recomputed from the saved predictions and match exactly (`proof/recompute.csv`, `proof/PROOF.md`).
