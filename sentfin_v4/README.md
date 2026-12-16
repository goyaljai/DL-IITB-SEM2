# SEntFiN version of notebooks 1-4 (v4, 15 Dec 2026)

Financial PhraseBank is replaced by **SEntFiN 1.0** because Flan-T5 was trained on PhraseBank.
The original notebooks in notebooks/ are unchanged; these are generated from them by runpod_v4/make_code.py.

What changed:
- **1_data:** build_sentfin() replaces build_phrasebank(). Source: Hugging Face tasksource/sentfin (revision d6294b76: the SEntFiN 1.0 CSV with 13 quoting repairs, duplicate pairs removed, contradictory pairs dropped). One example per (headline, entity) pair: 14,318 pairs from 10,679 headlines. Prompt: headline + entity; answer positive / neutral / negative. Our own 80/10/10 split **by headline** (seed 42, stratified by each headline's majority label). Train is capped at a fixed label-stratified sample of 4,000 pairs (seed 42) to keep the training budget of the original plan. Split sizes: 4,000 train (of 11,458) / 1,424 val / 1,436 test. Judge checks updated (sizes, labels, no headline in two splits). The financial-tweets probe uses the same prompt with the entity "overall".
- **2, 3:** dataset name phrasebank -> sentfin (labels "SEntFiN").
- **4_experiments:** learning rates are fixed per method (CHOSEN_LR, the H1 choices: full FT 3e-4, LoRA/DoRA/QLoRA 1e-3, SimplexLoRA 2e-3, Prefix 3e-3, Prompt 3e-3, P-Tuning 3e-2, Adapter 5e-4, (IA)3 1e-2, LoRA+Prefix 1e-3, LoRA+Adapter 1e-3, LoRA AH 2e-3, Prefix AH 1e-3). H1 is now every method at seed 42 (no new grid); the judge cell is updated to match. Every plan uses sentfin where it used phrasebank.
