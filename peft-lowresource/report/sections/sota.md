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
{{T:SOTA-protocol rows}}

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
