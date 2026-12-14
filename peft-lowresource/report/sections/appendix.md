## Appendix A: AG News and CNN/DailyMail study (learning-rate selection and a contamination contrast)

Before switching to the datasets from our initial evaluation, we ran a first round of experiments on **AG News** (4-class topic classification; 10k train, full 7,600 test) and **CNN/DailyMail 3.0.0** (news summarization; 10k train, 500 test). The setup was the same as the main study. It is reported for two reasons:

1. **Learning-rate selection** for every method was done here, on a 1,000-example validation split held out from the AG News training set, and then transferred to the main study.
2. **These datasets are part of Flan-T5's own instruction-tuning mixture** (Flan collection; Longpre et al., 2023). Comparing them with the main study shows how much the value of PEFT depends on how *new* a task is for the model.

{{T:Learning-rate selection}}

**AG News.** BBC News (824 articles, labels mapped to AG News classes) is the out-of-domain set. The forgetting column is the CNN/DM ROUGE-L of the AG-News-trained model.

{{TA:AG News (Flan-T5-small}}

**CNN/DailyMail.** The forgetting column is the AG News accuracy of the CNN/DM-trained model.

{{TA:CNN/DailyMail (Flan-T5-small}}

**Observations.**

* **Zero-shot is already strong here:** 85.1% on AG News and 26.2 ROUGE-L on CNN/DM. Adaptation adds only +7 points (full FT) and +1.3 ROUGE-L respectively, compared with +20–53 points on the main-study tasks.
* **On CNN/DM, almost every PEFT method matches full fine-tuning** (27.1–27.6 vs 27.5 ROUGE-L). When the task is already "known", a tiny adapter is enough, and Prefix-Tuning, with 0.16% of the parameters, is the best.
* **Full fine-tuning on AG News destroys CNN/DM summarization** (26.3 → 14.1 ROUGE-L), while LoRA keeps 21.9. In this setting "LoRA forgets less" holds clearly, unlike on PhraseBank (§7.1).
* **SimplexLoRA is the best LoRA variant on AG News** (90.96 ± 0.11 vs LoRA 90.83 ± 0.03) with 8% fewer parameters.

*The AG News grid was stopped after the LoRA-family methods when we switched datasets, so only those rows are shown. CNN/DM includes all 13 methods.*
