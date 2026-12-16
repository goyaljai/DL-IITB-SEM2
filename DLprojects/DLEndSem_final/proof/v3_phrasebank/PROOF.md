# PROOF: DL end-sem PEFT project (Flan-T5-small), results v3

Generated 15 Dec 2026 (Bangkok) from `runs_final_v3.jsonl` (= Drive `runs.jsonl`, append-only, plus the marker lines described in section 4).
Prediction files: Drive folder https://drive.google.com/drive/folders/1wHhlu7Q7yHw6ngi5b0Z1gj1FRdjPhSRO. Every score below was produced by the project notebooks' own code (the unchanged `# [shared]` cells of notebooks 1-4).

## 1. Every scheduled run, per plan

### H1: 3 learning rates for every method on PhraseBank

| run_id | lr | seed | steps | GPU | status | result | predictions |
|---|---|---|---|---|---|---|---|
| E1_phrasebank_zero_shot_s42 |  | 42 |  | Tesla T4 | ok | macro_f1 31.77 | [E1_phrasebank_zero_shot_s42.jsonl](https://drive.google.com/file/d/1HsVRaxV-HTfeWhnikBNy7cmyLSrGx9Fv/view) |
| E1_phrasebank_full_ft_lr5e-05_s42 | 5e-05 | 42 | 1215 | Tesla T4 | ok | macro_f1 81.04 | [E1_phrasebank_full_ft_lr5e-05_s42.jsonl](https://drive.google.com/file/d/1FfYmXTf6qDrSLNTNIgsmSimuCDnOdPzB/view) |
| E1_phrasebank_full_ft_lr0.0001_s42 | 0.0001 | 42 | 1215 | Tesla T4 | ok | macro_f1 81.47 | [E1_phrasebank_full_ft_lr0.0001_s42.jsonl](https://drive.google.com/file/d/1Mqul8c_JqT37iN6h4FUL0PEnFeVlCp9O/view) |
| E1_phrasebank_full_ft_lr0.0003_s42 | 0.0003 | 42 | 1215 | Tesla T4 | ok | macro_f1 83.62 | [E1_phrasebank_full_ft_lr0.0003_s42.jsonl](https://drive.google.com/file/d/1zCK0UEo_10Oalg7g0D3p6pwbenzQaCYN/view) |
| E1_phrasebank_lora_lr0.0003_s42 | 0.0003 | 42 | 1215 | Tesla T4 | ok | macro_f1 77.66 | [E1_phrasebank_lora_lr0.0003_s42.jsonl](https://drive.google.com/file/d/1BUTtkBbzRloHBnU0sZUHk1OnMFLivv-7/view) |
| E1_phrasebank_lora_lr0.001_s42 | 0.001 | 42 | 1215 | Tesla T4 | ok | macro_f1 81.72 | [E1_phrasebank_lora_lr0.001_s42.jsonl](https://drive.google.com/file/d/18i0Cc_P_M6pwG3M3onzI-fXDoGIZJsd-/view) |
| E1_phrasebank_lora_lr0.002_s42 | 0.002 | 42 | 1215 | Tesla T4 | ok | macro_f1 78.36 | [E1_phrasebank_lora_lr0.002_s42.jsonl](https://drive.google.com/file/d/1-tft9vUQ21_Cm0dT_gPPkh4g1wYmchUi/view) |
| E1_phrasebank_dora_lr0.0003_s42 | 0.0003 | 42 | 1215 | Tesla T4 | ok | macro_f1 77.88 | [E1_phrasebank_dora_lr0.0003_s42.jsonl](https://drive.google.com/file/d/1cDc4FQlKcbqeyozADm42jRP5163reViV/view) |
| E1_phrasebank_dora_lr0.001_s42 | 0.001 | 42 | 1215 | Tesla T4 | ok | macro_f1 82.15 | [E1_phrasebank_dora_lr0.001_s42.jsonl](https://drive.google.com/file/d/13REp68hy4oGQmYWm1AvsNq6tMtMu2c1k/view) |
| E1_phrasebank_dora_lr0.002_s42 | 0.002 | 42 | 1215 | Tesla T4 | ok | macro_f1 80.05 | [E1_phrasebank_dora_lr0.002_s42.jsonl](https://drive.google.com/file/d/12vPT3kFzS0v7_qGZinSd1zBk6KPJIuxw/view) |
| E1_phrasebank_qlora_lr0.0003_s42 | 0.0003 | 42 | 1215 | Tesla T4 | ok | macro_f1 77.34 | [E1_phrasebank_qlora_lr0.0003_s42.jsonl](https://drive.google.com/file/d/1YLaA3yp8cWSh70-33gqKvfPUr_oEokNS/view) |
| E1_phrasebank_qlora_lr0.001_s42 | 0.001 | 42 | 1215 | Tesla T4 | ok | macro_f1 81.13 | [E1_phrasebank_qlora_lr0.001_s42.jsonl](https://drive.google.com/file/d/1Lg12RdWWWHBsHDzrz3l1Z_Mx-T71O-Et/view) |
| E1_phrasebank_qlora_lr0.002_s42 | 0.002 | 42 | 1215 | Tesla T4 | ok | macro_f1 80.02 | [E1_phrasebank_qlora_lr0.002_s42.jsonl](https://drive.google.com/file/d/1PkdnvNuxwdfeN8UowpIv7IucqN_chy3j/view) |
| E1_phrasebank_simplexlora_lr0.0003_s42 | 0.0003 | 42 | 1215 | Tesla T4 | ok | macro_f1 77.03 | [E1_phrasebank_simplexlora_lr0.0003_s42.jsonl](https://drive.google.com/file/d/1VNDAy11HEHHYsQeIDbcyn89RqyxDL7hl/view) |
| E1_phrasebank_simplexlora_lr0.001_s42 | 0.001 | 42 | 1215 | Tesla T4 | ok | macro_f1 81.71 | [E1_phrasebank_simplexlora_lr0.001_s42.jsonl](https://drive.google.com/file/d/1gus-4YiWv7kKfY-gQZNo7M-WZrGqzKQ1/view) |
| E1_phrasebank_simplexlora_lr0.002_s42 | 0.002 | 42 | 1215 | Tesla T4 | ok | macro_f1 83.20 | [E1_phrasebank_simplexlora_lr0.002_s42.jsonl](https://drive.google.com/file/d/16YTfjzlEQpa9e0TOlsX87ssjrxoCXA11/view) |
| E1_phrasebank_prefix_lr0.001_s42 | 0.001 | 42 | 1215 | Tesla T4 | ok | macro_f1 58.60 | [E1_phrasebank_prefix_lr0.001_s42.jsonl](https://drive.google.com/file/d/1Nm5cNYimiEi7m1kMkQBvsNHikWyq8fhb/view) |
| E1_phrasebank_prefix_lr0.003_s42 | 0.003 | 42 | 1215 | Tesla T4 | ok | macro_f1 71.96 | [E1_phrasebank_prefix_lr0.003_s42.jsonl](https://drive.google.com/file/d/1VXMToPw2MIPUVU2kVGyqVmb4u1wZiT-4/view) |
| E1_phrasebank_prefix_lr0.01_s42 | 0.01 | 42 | 1215 | Tesla T4 | guard_failed (marker, see section 4) | macro_f1 70.73 | [E1_phrasebank_prefix_lr0.01_s42.jsonl](https://drive.google.com/file/d/1nh3Vl_oLW7vYJe5LoYTa8YB6lWKeDsPo/view) |
| E1_phrasebank_prompt_lr0.003_s42 | 0.003 | 42 | 1215 | Tesla T4 | ok | macro_f1 61.28 | [E1_phrasebank_prompt_lr0.003_s42.jsonl](https://drive.google.com/file/d/1QzF8wqCa7-5ibii-6fXBZT-l1pqZjoEW/view) |
| E1_phrasebank_prompt_lr0.01_s42 | 0.01 | 42 | 1215 | Tesla T4 | ok | macro_f1 59.22 | [E1_phrasebank_prompt_lr0.01_s42.jsonl](https://drive.google.com/file/d/1WiX_eHRlLX9adtaMWYFCChJhJt4DgTx7/view) |
| E1_phrasebank_prompt_lr0.03_s42 | 0.03 | 42 | 1215 | Tesla T4 | ok | macro_f1 44.13 | [E1_phrasebank_prompt_lr0.03_s42.jsonl](https://drive.google.com/file/d/1mrXz3q9WDwokEcV6saGstAhZbK5rDi0W/view) |
| E1_phrasebank_ptuning_lr0.003_s42 | 0.003 | 42 | 1215 | Tesla T4 | ok | macro_f1 70.52 | [E1_phrasebank_ptuning_lr0.003_s42.jsonl](https://drive.google.com/file/d/160r2Dv3vm8BcANA6B7oVPAAicEffgKCI/view) |
| E1_phrasebank_ptuning_lr0.01_s42 | 0.01 | 42 | 1215 | Tesla T4 | ok | macro_f1 75.48 | [E1_phrasebank_ptuning_lr0.01_s42.jsonl](https://drive.google.com/file/d/1g3Yv0Wcw7xbRL_lOE6CGIiqDycnTmH70/view) |
| E1_phrasebank_ptuning_lr0.03_s42 | 0.03 | 42 | 1215 | Tesla T4 | ok | macro_f1 74.64 | [E1_phrasebank_ptuning_lr0.03_s42.jsonl](https://drive.google.com/file/d/1kcme5xcepBnAGbmT3FyD4RWGeJYGqJrJ/view) |
| E1_phrasebank_adapter_lr0.0001_s42 | 0.0001 | 42 | 1215 | Tesla T4 | ok | macro_f1 79.24 | [E1_phrasebank_adapter_lr0.0001_s42.jsonl](https://drive.google.com/file/d/13UVZm-5eUG8lgBsNaO7q0k-_c8divOh5/view) |
| E1_phrasebank_adapter_lr0.0005_s42 | 0.0005 | 42 | 1215 | Tesla T4 | ok | macro_f1 83.43 | [E1_phrasebank_adapter_lr0.0005_s42.jsonl](https://drive.google.com/file/d/1YXAL5vPDS3oHS1XLSgAWtWzGpgzff1S9/view) |
| E1_phrasebank_adapter_lr0.001_s42 | 0.001 | 42 | 1215 | Tesla T4 | ok | macro_f1 84.29 | [E1_phrasebank_adapter_lr0.001_s42.jsonl](https://drive.google.com/file/d/1moIguWrUptiCrJNLrYghvcQb-K_6r1PI/view) |
| E1_phrasebank_ia3_lr0.001_s42 | 0.001 | 42 | 1215 | Tesla T4 | ok | macro_f1 73.13 | [E1_phrasebank_ia3_lr0.001_s42.jsonl](https://drive.google.com/file/d/1HhnZxy6VB96pdPzhziJ0Ech2-c9jn-Bi/view) |
| E1_phrasebank_ia3_lr0.003_s42 | 0.003 | 42 | 1215 | Tesla T4 | ok | macro_f1 75.60 | [E1_phrasebank_ia3_lr0.003_s42.jsonl](https://drive.google.com/file/d/13XwcSKnBNJ7I1vIlrV0H9FgxcUteb1P6/view) |
| E1_phrasebank_ia3_lr0.01_s42 | 0.01 | 42 | 1215 | Tesla T4 | ok | macro_f1 81.08 | [E1_phrasebank_ia3_lr0.01_s42.jsonl](https://drive.google.com/file/d/1EFEUTiIqzO9Qh8-f7hcBGTNwiSnh8BJt/view) |
| E1_phrasebank_lora_prefix_lr0.0003_s42 | 0.0003 | 42 | 1215 | Tesla T4 | ok | macro_f1 73.27 | [E1_phrasebank_lora_prefix_lr0.0003_s42.jsonl](https://drive.google.com/file/d/14sFCInwM4koO2RujYzHndyvebj06hAD3/view) |
| E1_phrasebank_lora_prefix_lr0.001_s42 | 0.001 | 42 | 1215 | Tesla T4 | ok | macro_f1 71.99 | [E1_phrasebank_lora_prefix_lr0.001_s42.jsonl](https://drive.google.com/file/d/1Q7en01sXr_WmeC_2IAfpuk2MmZm81UgN/view) |
| E1_phrasebank_lora_prefix_lr0.002_s42 | 0.002 | 42 | 1215 | Tesla T4 | ok | macro_f1 42.34 | [E1_phrasebank_lora_prefix_lr0.002_s42.jsonl](https://drive.google.com/file/d/17rDaorkGToQU16GECJlUtR7c_Z8flZTG/view) |
| E1_phrasebank_lora_adapter_lr0.0003_s42 | 0.0003 | 42 | 1215 | Tesla T4 | ok | macro_f1 82.65 | [E1_phrasebank_lora_adapter_lr0.0003_s42.jsonl](https://drive.google.com/file/d/1pEUQ-wTGZDhFeBZ0uzglG1h3Bs0CupNF/view) |
| E1_phrasebank_lora_adapter_lr0.001_s42 | 0.001 | 42 | 1215 | Tesla T4 | ok | macro_f1 79.43 | [E1_phrasebank_lora_adapter_lr0.001_s42.jsonl](https://drive.google.com/file/d/1NI0UritWJD7N91__QyQ9cftUWbRWr8qg/view) |
| E1_phrasebank_lora_adapter_lr0.002_s42 | 0.002 | 42 | 1215 | Tesla T4 | ok | macro_f1 82.92 | [E1_phrasebank_lora_adapter_lr0.002_s42.jsonl](https://drive.google.com/file/d/12UtYpx5d6vTUFY3slTx37m-87GWQBJgn/view) |
| E1_phrasebank_lora_ah_lr0.0003_s42 | 0.0003 | 42 | 1215 | Tesla T4 | ok | macro_f1 76.73 | [E1_phrasebank_lora_ah_lr0.0003_s42.jsonl](https://drive.google.com/file/d/1GVJhgUZ1K6yWCJ7H6e-WBz4nxZclWwbQ/view) |
| E1_phrasebank_lora_ah_lr0.001_s42 | 0.001 | 42 | 1215 | Tesla T4 | ok | macro_f1 81.86 | [E1_phrasebank_lora_ah_lr0.001_s42.jsonl](https://drive.google.com/file/d/1l0JOJt0d-QfMUxz0hKQQ-4CLcCG1BfpV/view) |
| E1_phrasebank_lora_ah_lr0.002_s42 | 0.002 | 42 | 1215 | Tesla T4 | ok | macro_f1 83.18 | [E1_phrasebank_lora_ah_lr0.002_s42.jsonl](https://drive.google.com/file/d/19hFgOpIErhPQTNes_YieV2vOSqPAvvml/view) |
| E1_phrasebank_prefix_ah_lr0.001_s42 | 0.001 | 42 | 1215 | Tesla T4 | ok | macro_f1 69.06 | [E1_phrasebank_prefix_ah_lr0.001_s42.jsonl](https://drive.google.com/file/d/1kzDxbVwXpwPlGTbG_qRR09p5XbCi24wL/view) |
| E1_phrasebank_prefix_ah_lr0.003_s42 | 0.003 | 42 | 1215 | Tesla T4 | ok | macro_f1 33.65 | [E1_phrasebank_prefix_ah_lr0.003_s42.jsonl](https://drive.google.com/file/d/1v8aRXq3iRzW0C0ypvAqnkuzgig9pkMRm/view) |
| E1_phrasebank_prefix_ah_lr0.01_s42 | 0.01 | 42 | 1215 | Tesla T4 | ok | macro_f1 24.84 | [E1_phrasebank_prefix_ah_lr0.01_s42.jsonl](https://drive.google.com/file/d/1wMRTdk2igeBfLb_Wphk5BKdcM0YFDf77/view) |

### H2: ChEBI-20 pilot: is LoRA really weak there?

| run_id | lr | seed | steps | GPU | status | result | predictions |
|---|---|---|---|---|---|---|---|
| E1_chebi_zero_shot_s42 |  | 42 |  | Tesla T4 | ok | rougeL 1.53 | [E1_chebi_zero_shot_s42.jsonl](https://drive.google.com/file/d/114o_k4jfa_PUFRcPCrgvo8UT3wiOWPZI/view) |
| PILOT_chebi_full_ft_ep1_lr0.0003_s42 | 0.0003 | 42 | 625 | Tesla T4 | ok | rougeL 36.59 | [PILOT_chebi_full_ft_ep1_lr0.0003_s42.jsonl](https://drive.google.com/file/d/1w3IPA2MHMFldiHgxOzedjSoH7TOl1BtO/view) |
| PILOT_chebi_lora_ep1_lr0.001_s42 | 0.001 | 42 | 625 | Tesla T4 | ok | rougeL 10.61 | [PILOT_chebi_lora_ep1_lr0.001_s42.jsonl](https://drive.google.com/file/d/1xhDfZUQzl8--LGqAPNWiGO2ua4uKP71s/view) |

### H3: Two more seeds on PhraseBank

| run_id | lr | seed | steps | GPU | status | result | predictions |
|---|---|---|---|---|---|---|---|
| E1_phrasebank_full_ft_lr0.0003_s43 | 0.0003 | 43 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 83.60 | [E1_phrasebank_full_ft_lr0.0003_s43.jsonl](https://drive.google.com/file/d/1WK-55f_AF-a9f5zPQRYR_I1Yqjzg0DuV/view) |
| E1_phrasebank_full_ft_lr0.0003_s44 | 0.0003 | 44 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 82.38 | [E1_phrasebank_full_ft_lr0.0003_s44.jsonl](https://drive.google.com/file/d/1phIApWlFIgQOKnUGxQORAo3fs-P6SXil/view) |
| E1_phrasebank_lora_lr0.001_s43 | 0.001 | 43 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 82.77 | [E1_phrasebank_lora_lr0.001_s43.jsonl](https://drive.google.com/file/d/1g7QY7nsYYefVy_hkxtKUiqBe0HqcAk7-/view) |
| E1_phrasebank_lora_lr0.001_s44 | 0.001 | 44 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 80.61 | [E1_phrasebank_lora_lr0.001_s44.jsonl](https://drive.google.com/file/d/1iDDIlkzW6Fg5lMvd--wokhFn-7P9ceFj/view) |
| E1_phrasebank_dora_lr0.001_s43 | 0.001 | 43 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 82.52 | [E1_phrasebank_dora_lr0.001_s43.jsonl](https://drive.google.com/file/d/1R3rPeVyR-Acj3ZrhMDetRcA2f0jsNn5X/view) |
| E1_phrasebank_dora_lr0.001_s44 | 0.001 | 44 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 80.15 | [E1_phrasebank_dora_lr0.001_s44.jsonl](https://drive.google.com/file/d/15HGFcZhjYgyx9K8CuhtbydJmuOXxQ4s3/view) |
| E1_phrasebank_qlora_lr0.001_s43 | 0.001 | 43 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 81.83 | [E1_phrasebank_qlora_lr0.001_s43.jsonl](https://drive.google.com/file/d/1Gd5Nq2Y6FQcF4x2eNq796OOerUXzA54p/view) |
| E1_phrasebank_qlora_lr0.001_s44 | 0.001 | 44 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 79.72 | [E1_phrasebank_qlora_lr0.001_s44.jsonl](https://drive.google.com/file/d/1zWAnRahXDRpKCkdRQR5l6CwViMxXaIpX/view) |
| E1_phrasebank_simplexlora_lr0.002_s43 | 0.002 | 43 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 81.82 | [E1_phrasebank_simplexlora_lr0.002_s43.jsonl](https://drive.google.com/file/d/1GID0jnBP6g-1-XoY-Y9dtyjsDbzk-Qm3/view) |
| E1_phrasebank_simplexlora_lr0.002_s44 | 0.002 | 44 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 82.28 | [E1_phrasebank_simplexlora_lr0.002_s44.jsonl](https://drive.google.com/file/d/1CAJZtS4WvBBCgnbXP4LvcBUKbUGtK1vl/view) |
| E1_phrasebank_prefix_lr0.003_s43 | 0.003 | 43 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 73.79 | [E1_phrasebank_prefix_lr0.003_s43.jsonl](https://drive.google.com/file/d/1jgpSaazYX9spGbmDV-Tg6meimRF9bsi6/view) |
| E1_phrasebank_prefix_lr0.003_s44 | 0.003 | 44 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 74.50 | [E1_phrasebank_prefix_lr0.003_s44.jsonl](https://drive.google.com/file/d/15-vS1k1sGAQaEr_Zud-GijJ_df_x3SN5/view) |
| E1_phrasebank_prompt_lr0.003_s43 | 0.003 | 43 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 60.86 | [E1_phrasebank_prompt_lr0.003_s43.jsonl](https://drive.google.com/file/d/1iluzuli6OCATncvC5ayXs1tiOrdN32Dd/view) |
| E1_phrasebank_prompt_lr0.003_s44 | 0.003 | 44 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 61.15 | [E1_phrasebank_prompt_lr0.003_s44.jsonl](https://drive.google.com/file/d/1tPRjyBLF8smHDisO5bEaJxa3gagpYmm5/view) |
| E1_phrasebank_ptuning_lr0.03_s43 | 0.03 | 43 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 77.83 | [E1_phrasebank_ptuning_lr0.03_s43.jsonl](https://drive.google.com/file/d/1g_ae0Q6bNNwnRoB3sU-g0A4GxaoVTqPS/view) |
| E1_phrasebank_ptuning_lr0.03_s44 | 0.03 | 44 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 75.25 | [E1_phrasebank_ptuning_lr0.03_s44.jsonl](https://drive.google.com/file/d/1n0m5BKBDqAU9ZSTP-EIQzP5j-l5K6jph/view) |
| E1_phrasebank_adapter_lr0.0005_s43 | 0.0005 | 43 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 83.40 | [E1_phrasebank_adapter_lr0.0005_s43.jsonl](https://drive.google.com/file/d/1HLpwgdA_MAXqGirE7QU-VIkO_2cy4c2D/view) |
| E1_phrasebank_adapter_lr0.0005_s44 | 0.0005 | 44 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 82.49 | [E1_phrasebank_adapter_lr0.0005_s44.jsonl](https://drive.google.com/file/d/1RkiwUsogWd1BMaot5cKpCZj1t686y_KG/view) |
| E1_phrasebank_ia3_lr0.01_s43 | 0.01 | 43 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 81.76 | [E1_phrasebank_ia3_lr0.01_s43.jsonl](https://drive.google.com/file/d/1ZOx1Vpu-aQaUGAfLRyDPzuP8ewrWlaAV/view) |
| E1_phrasebank_ia3_lr0.01_s44 | 0.01 | 44 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 81.15 | [E1_phrasebank_ia3_lr0.01_s44.jsonl](https://drive.google.com/file/d/10ZKQohBtlxBYSQ4OGC-reUaLW89novoX/view) |
| E1_phrasebank_lora_prefix_lr0.001_s43 | 0.001 | 43 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 73.72 | [E1_phrasebank_lora_prefix_lr0.001_s43.jsonl](https://drive.google.com/file/d/1P9yPE0k8k9MigGjXgBs9dAyzkzumUH1q/view) |
| E1_phrasebank_lora_prefix_lr0.001_s44 | 0.001 | 44 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 73.40 | [E1_phrasebank_lora_prefix_lr0.001_s44.jsonl](https://drive.google.com/file/d/16rKbNCkxYyw1zyCD3WnyExJRF2O80_CC/view) |
| E1_phrasebank_lora_adapter_lr0.001_s43 | 0.001 | 43 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 82.86 | [E1_phrasebank_lora_adapter_lr0.001_s43.jsonl](https://drive.google.com/file/d/165CrAXlpO4GRYyZDRgFvbGeAUAkHtm7D/view) |
| E1_phrasebank_lora_adapter_lr0.001_s44 | 0.001 | 44 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 83.56 | [E1_phrasebank_lora_adapter_lr0.001_s44.jsonl](https://drive.google.com/file/d/17H4lKbJSjvgLGHRpv-BOByCeLXo9tWVA/view) |
| E1_phrasebank_lora_ah_lr0.002_s43 | 0.002 | 43 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 82.28 | [E1_phrasebank_lora_ah_lr0.002_s43.jsonl](https://drive.google.com/file/d/1tgOPPwXhFj_HLUsMwq7a16FyvgoMNxFT/view) |
| E1_phrasebank_lora_ah_lr0.002_s44 | 0.002 | 44 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 83.49 | [E1_phrasebank_lora_ah_lr0.002_s44.jsonl](https://drive.google.com/file/d/1UOPr1B1qaP0EsObqy3MwTvX7wrhESxeF/view) |
| E1_phrasebank_prefix_ah_lr0.001_s43 | 0.001 | 43 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 71.28 | [E1_phrasebank_prefix_ah_lr0.001_s43.jsonl](https://drive.google.com/file/d/121-xeQ-kd0Wd53gXZLiDtjfzFSGYtR4x/view) |
| E1_phrasebank_prefix_ah_lr0.001_s44 | 0.001 | 44 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 71.42 | [E1_phrasebank_prefix_ah_lr0.001_s44.jsonl](https://drive.google.com/file/d/1-YMYJqaZS9BhCYxSEYkAUV7l7A404vf5/view) |

### H4: Every method on Dolly, 3 seeds

| run_id | lr | seed | steps | GPU | status | result | predictions |
|---|---|---|---|---|---|---|---|
| E1_dolly_zero_shot_s42 |  | 42 |  | NVIDIA GeForce RTX 4090 | ok | token_f1 25.22 | [E1_dolly_zero_shot_s42.jsonl](https://drive.google.com/file/d/17Af-lXBUy3U5uWAKVgBN8MHJSUu8YuBX/view) |
| E1_dolly_full_ft_lr0.0003_s42 | 0.0003 | 42 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 45.56 | [E1_dolly_full_ft_lr0.0003_s42.jsonl](https://drive.google.com/file/d/1bJNTFfRYoMknHiAEljTeq6TgD4Li3a-I/view) |
| E1_dolly_full_ft_lr0.0003_s43 | 0.0003 | 43 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 44.75 | [E1_dolly_full_ft_lr0.0003_s43.jsonl](https://drive.google.com/file/d/1Eddxw0Znyuh4q2jcIMNa_tUU-6M39RpB/view) |
| E1_dolly_full_ft_lr0.0003_s44 | 0.0003 | 44 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 47.09 | [E1_dolly_full_ft_lr0.0003_s44.jsonl](https://drive.google.com/file/d/17nYtG5hgXsLMfRH-MkBiRmaM8eqcOHnA/view) |
| E1_dolly_lora_lr0.001_s42 | 0.001 | 42 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 43.09 | [E1_dolly_lora_lr0.001_s42.jsonl](https://drive.google.com/file/d/1Bel7QQwGaJzQu4uzUcJoNSKUdsYXxL0h/view) |
| E1_dolly_lora_lr0.001_s43 | 0.001 | 43 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 43.02 | [E1_dolly_lora_lr0.001_s43.jsonl](https://drive.google.com/file/d/1GSJ0fe-yeaQPWVb-Jfw6PS-weF_cCuYC/view) |
| E1_dolly_lora_lr0.001_s44 | 0.001 | 44 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 42.79 | [E1_dolly_lora_lr0.001_s44.jsonl](https://drive.google.com/file/d/1il23BWvsFQK56doGdW0KIJLzkGlsiMbd/view) |
| E1_dolly_dora_lr0.001_s42 | 0.001 | 42 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 44.82 | [E1_dolly_dora_lr0.001_s42.jsonl](https://drive.google.com/file/d/1GDxDPMd2O7RGqWJ0zavk-ngu43Yz1rvF/view) |
| E1_dolly_dora_lr0.001_s43 | 0.001 | 43 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 42.02 | [E1_dolly_dora_lr0.001_s43.jsonl](https://drive.google.com/file/d/1Y3pdLifCnAt033gJUhrQgAUPE9A-aYYP/view) |
| E1_dolly_dora_lr0.001_s44 | 0.001 | 44 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 42.66 | [E1_dolly_dora_lr0.001_s44.jsonl](https://drive.google.com/file/d/19MGyjaajiGbG9uz58ozjh69MxXSuS9n3/view) |
| E1_dolly_qlora_lr0.001_s42 | 0.001 | 42 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 41.37 | [E1_dolly_qlora_lr0.001_s42.jsonl](https://drive.google.com/file/d/16Dx-kLW5X4LkV-OrKTIROXgjwIA98QaE/view) |
| E1_dolly_qlora_lr0.001_s43 | 0.001 | 43 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 41.84 | [E1_dolly_qlora_lr0.001_s43.jsonl](https://drive.google.com/file/d/1OkycUuvYeQoA0c7S3ps9HbX74Lwfa9lp/view) |
| E1_dolly_qlora_lr0.001_s44 | 0.001 | 44 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 42.27 | [E1_dolly_qlora_lr0.001_s44.jsonl](https://drive.google.com/file/d/15rJ-h8R-d5UQrJvJ4BvBOaN-C1mkYj_A/view) |
| E1_dolly_simplexlora_lr0.002_s42 | 0.002 | 42 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 42.58 | [E1_dolly_simplexlora_lr0.002_s42.jsonl](https://drive.google.com/file/d/1D5aCin-7cV7_86527-psl6FJggfzm-Zp/view) |
| E1_dolly_simplexlora_lr0.002_s43 | 0.002 | 43 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 46.36 | [E1_dolly_simplexlora_lr0.002_s43.jsonl](https://drive.google.com/file/d/1V7LbketP3M3trdZn88LX6Dq8Ta9rivNr/view) |
| E1_dolly_simplexlora_lr0.002_s44 | 0.002 | 44 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 44.75 | [E1_dolly_simplexlora_lr0.002_s44.jsonl](https://drive.google.com/file/d/1HpjoeQbR_ANh3Y8-owMHVuoz4gDJmSsQ/view) |
| E1_dolly_prefix_lr0.003_s42 | 0.003 | 42 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 17.26 | [E1_dolly_prefix_lr0.003_s42.jsonl](https://drive.google.com/file/d/1FNAWlvTE-4o74pkV2Yd74eGgJwDTiG7o/view) |
| E1_dolly_prefix_lr0.003_s43 | 0.003 | 43 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 17.92 | [E1_dolly_prefix_lr0.003_s43.jsonl](https://drive.google.com/file/d/1jFsUeSCVEdE4IEldDQmhFdvqNj9Aersf/view) |
| E1_dolly_prefix_lr0.003_s44 | 0.003 | 44 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 17.90 | [E1_dolly_prefix_lr0.003_s44.jsonl](https://drive.google.com/file/d/14S2vaQT54M21D2JxgvTqEmUNJA_Y9I0k/view) |
| E1_dolly_prompt_lr0.003_s42 | 0.003 | 42 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 21.00 | [E1_dolly_prompt_lr0.003_s42.jsonl](https://drive.google.com/file/d/1yRulG1bHowG5CA6TuWqweZX7tiihXYuH/view) |
| E1_dolly_prompt_lr0.003_s43 | 0.003 | 43 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 21.47 | [E1_dolly_prompt_lr0.003_s43.jsonl](https://drive.google.com/file/d/1uWVELLjrgQ4u7qpI9ypVD0MPG8vsY0rY/view) |
| E1_dolly_prompt_lr0.003_s44 | 0.003 | 44 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 21.43 | [E1_dolly_prompt_lr0.003_s44.jsonl](https://drive.google.com/file/d/1XpgqCDPGwdw1KnhBCX1A1hDGpB6ahMip/view) |
| E1_dolly_ptuning_lr0.03_s42 | 0.03 | 42 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 36.37 | [E1_dolly_ptuning_lr0.03_s42.jsonl](https://drive.google.com/file/d/1ul2Jp7i-tV_UmIOBdssog1uVL-Np3Puv/view) |
| E1_dolly_ptuning_lr0.03_s43 | 0.03 | 43 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 38.78 | [E1_dolly_ptuning_lr0.03_s43.jsonl](https://drive.google.com/file/d/1IYWPUcxDLKDT8HsvT1crlUH8_J66uPBN/view) |
| E1_dolly_ptuning_lr0.03_s44 | 0.03 | 44 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 39.49 | [E1_dolly_ptuning_lr0.03_s44.jsonl](https://drive.google.com/file/d/19QkBmoiT_rClF1rOqnjEqMLqdAL_GHG1/view) |
| E1_dolly_adapter_lr0.0005_s42 | 0.0005 | 42 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 40.40 | [E1_dolly_adapter_lr0.0005_s42.jsonl](https://drive.google.com/file/d/1ih8uNez_dX44VmDcW-mssyuPYe5BSXL-/view) |
| E1_dolly_adapter_lr0.0005_s43 | 0.0005 | 43 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 45.16 | [E1_dolly_adapter_lr0.0005_s43.jsonl](https://drive.google.com/file/d/1qkTprvEhLB97FOGWBRNk9TD02oy0zR_v/view) |
| E1_dolly_adapter_lr0.0005_s44 | 0.0005 | 44 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 44.24 | [E1_dolly_adapter_lr0.0005_s44.jsonl](https://drive.google.com/file/d/1edledqtCG9Ru3ebMAaV6UyX4jGVfMEn_/view) |
| E1_dolly_ia3_lr0.01_s42 | 0.01 | 42 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 43.27 | [E1_dolly_ia3_lr0.01_s42.jsonl](https://drive.google.com/file/d/1p4TpP4LPFshoy0qeWu-NoF_uM46n0SuJ/view) |
| E1_dolly_ia3_lr0.01_s43 | 0.01 | 43 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 41.88 | [E1_dolly_ia3_lr0.01_s43.jsonl](https://drive.google.com/file/d/103_qJ9OBdeB1TARgrlG4WswQicMrakoB/view) |
| E1_dolly_ia3_lr0.01_s44 | 0.01 | 44 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 42.72 | [E1_dolly_ia3_lr0.01_s44.jsonl](https://drive.google.com/file/d/1ML9kBnloIX6zo1Qantmu23Rp_B7t7QQF/view) |
| E1_dolly_lora_prefix_lr0.001_s42 | 0.001 | 42 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 17.47 | [E1_dolly_lora_prefix_lr0.001_s42.jsonl](https://drive.google.com/file/d/1abQ8rash5_P1h6UF4szbBE39CmH06ZdD/view) |
| E1_dolly_lora_prefix_lr0.001_s43 | 0.001 | 43 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 19.98 | [E1_dolly_lora_prefix_lr0.001_s43.jsonl](https://drive.google.com/file/d/14kj4Y-q_4R7OeKcwVfpUMccs95WvubLp/view) |
| E1_dolly_lora_prefix_lr0.001_s44 | 0.001 | 44 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 18.16 | [E1_dolly_lora_prefix_lr0.001_s44.jsonl](https://drive.google.com/file/d/1heQciL7APB99U6qC0i2qpIlhzIQ9UYs0/view) |
| E1_dolly_lora_adapter_lr0.001_s42 | 0.001 | 42 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 46.91 | [E1_dolly_lora_adapter_lr0.001_s42.jsonl](https://drive.google.com/file/d/1-ttREV2pc7twQvnj8dcrRFV_kPu4lH35/view) |
| E1_dolly_lora_adapter_lr0.001_s43 | 0.001 | 43 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 44.99 | [E1_dolly_lora_adapter_lr0.001_s43.jsonl](https://drive.google.com/file/d/1a0s58M3ahNLS_GSHh_tGo7hm83B1v8i4/view) |
| E1_dolly_lora_adapter_lr0.001_s44 | 0.001 | 44 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 48.37 | [E1_dolly_lora_adapter_lr0.001_s44.jsonl](https://drive.google.com/file/d/12GNABe57sBugXzhjVbTXq4ct18ARAX-o/view) |
| E1_dolly_lora_ah_lr0.002_s42 | 0.002 | 42 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 42.02 | [E1_dolly_lora_ah_lr0.002_s42.jsonl](https://drive.google.com/file/d/1t_ZFYHyG4lG8tF2vFkW7YYHgmDul3a21/view) |
| E1_dolly_lora_ah_lr0.002_s43 | 0.002 | 43 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 43.50 | [E1_dolly_lora_ah_lr0.002_s43.jsonl](https://drive.google.com/file/d/15XEyazRyKXfvv7m-wRDDYnoh4THX3NPI/view) |
| E1_dolly_lora_ah_lr0.002_s44 | 0.002 | 44 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 40.45 | [E1_dolly_lora_ah_lr0.002_s44.jsonl](https://drive.google.com/file/d/124Ex8cwp1_20ivU5FjUuASTyj04gIfGX/view) |
| E1_dolly_prefix_ah_lr0.001_s42 | 0.001 | 42 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 18.31 | [E1_dolly_prefix_ah_lr0.001_s42.jsonl](https://drive.google.com/file/d/1q0AbhgIgpmwKnOoO_qjRWv_l4D6XnhPO/view) |
| E1_dolly_prefix_ah_lr0.001_s43 | 0.001 | 43 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 17.22 | [E1_dolly_prefix_ah_lr0.001_s43.jsonl](https://drive.google.com/file/d/1yW5OYoLEVlpemYVQtNBaoB3eC9PbiX0V/view) |
| E1_dolly_prefix_ah_lr0.001_s44 | 0.001 | 44 | 480 | NVIDIA GeForce RTX 4090 | ok | token_f1 19.76 | [E1_dolly_prefix_ah_lr0.001_s44.jsonl](https://drive.google.com/file/d/1wQL0R97XdY03X6eOp3LbBHly2bqnx_91/view) |

### H5: Main methods on DialogSum

| run_id | lr | seed | steps | GPU | status | result | predictions |
|---|---|---|---|---|---|---|---|
| E1_dialogsum_zero_shot_s42 |  | 42 |  | Tesla T4 | ok | rougeL 14.84 | [E1_dialogsum_zero_shot_s42.jsonl](https://drive.google.com/file/d/1C55byNthYgKuw8z_64Zbvr1PfvIqttzq/view) |
| E1_dialogsum_full_ft_lr0.0003_s42 | 0.0003 | 42 | 1558 | Tesla T4 | ok | rougeL 41.01 | [E1_dialogsum_full_ft_lr0.0003_s42.jsonl](https://drive.google.com/file/d/1Lf7X1cKRTTYoPjxBWu4egV0IIiADXIai/view) |
| E1_dialogsum_lora_lr0.001_s42 | 0.001 | 42 | 1558 | Tesla T4 | ok | rougeL 38.82 | [E1_dialogsum_lora_lr0.001_s42.jsonl](https://drive.google.com/file/d/1-15sGL-2T_6cSev5z5V778ucdDGGw1xi/view) |
| E1_dialogsum_dora_lr0.001_s42 | 0.001 | 42 | 1558 | Tesla T4 | ok | rougeL 38.84 | [E1_dialogsum_dora_lr0.001_s42.jsonl](https://drive.google.com/file/d/1RvbHAeUDin9hDyJYsWQumkYTcnoGi2Tt/view) |
| E1_dialogsum_qlora_lr0.001_s42 | 0.001 | 42 | 1558 | Tesla T4 | ok | rougeL 38.82 | [E1_dialogsum_qlora_lr0.001_s42.jsonl](https://drive.google.com/file/d/10QFR1KvxP0fJ798kBu3YeBE3MLRBbdnY/view) |
| E1_dialogsum_prefix_lr0.003_s42 | 0.003 | 42 | 1558 | NVIDIA GeForce RTX 4090 | ok | rougeL 21.17 | [E1_dialogsum_prefix_lr0.003_s42.jsonl](https://drive.google.com/file/d/1etRJZ-1ZgLijYPgFX7ovbViqmhI3RCDL/view) |
| E1_dialogsum_prompt_lr0.003_s42 | 0.003 | 42 | 1558 | Tesla T4 | ok | rougeL 14.72 | [E1_dialogsum_prompt_lr0.003_s42.jsonl](https://drive.google.com/file/d/1Jjo8o4Nhfj_j5fhatqW4q1s6nhoBqndk/view) |
| E1_dialogsum_adapter_lr0.0005_s42 | 0.0005 | 42 | 1558 | Tesla T4 | ok | rougeL 39.46 | [E1_dialogsum_adapter_lr0.0005_s42.jsonl](https://drive.google.com/file/d/1UiJ0QFMTaz_Z60P_rIsmtJB2ZDLT79QK/view) |
| E1_dialogsum_ia3_lr0.01_s42 | 0.01 | 42 | 1558 | NVIDIA GeForce RTX 4090 | ok | rougeL 38.24 | [E1_dialogsum_ia3_lr0.01_s42.jsonl](https://drive.google.com/file/d/1xzvroBU08HuwFmTP86wvWG41lEzkDWIt/view) |
| E1_dialogsum_simplexlora_lr0.002_s42 | 0.002 | 42 | 1558 | NVIDIA GeForce RTX 4090 | ok | rougeL 38.99 | [E1_dialogsum_simplexlora_lr0.002_s42.jsonl](https://drive.google.com/file/d/13R9TEbkEqc2fGIVZ3AGHXB4LodbYmnXr/view) |

### H6: Main methods on ChEBI-20

| run_id | lr | seed | steps | GPU | status | result | predictions |
|---|---|---|---|---|---|---|---|
| E1_chebi_zero_shot_s42 |  | 42 |  | Tesla T4 | ok | rougeL 1.53 | [E1_chebi_zero_shot_s42.jsonl](https://drive.google.com/file/d/114o_k4jfa_PUFRcPCrgvo8UT3wiOWPZI/view) |
| E1_chebi_full_ft_lr0.0003_s42 | 0.0003 | 42 | 1250 | Tesla T4 | ok | rougeL 40.48 | [E1_chebi_full_ft_lr0.0003_s42.jsonl](https://drive.google.com/file/d/1v15GABv_OFJcPdBxAeNVw-7CNM2yrBoE/view) |
| E1_chebi_lora_lr0.001_s42 | 0.001 | 42 | 1250 | Tesla T4 | ok | rougeL 26.09 | [E1_chebi_lora_lr0.001_s42.jsonl](https://drive.google.com/file/d/1k3_JVqgeu6-2Qty2KVU2zvL3osZoTqDf/view) |
| E1_chebi_dora_lr0.001_s42 | 0.001 | 42 | 1250 | Tesla T4 | ok | rougeL 28.84 | [E1_chebi_dora_lr0.001_s42.jsonl](https://drive.google.com/file/d/1MQoXZ1fRxWrfPZgf_-1N4je7YR5l0Pj2/view) |
| E1_chebi_qlora_lr0.001_s42 | 0.001 | 42 | 1250 | Tesla T4 | ok | rougeL 28.74 | [E1_chebi_qlora_lr0.001_s42.jsonl](https://drive.google.com/file/d/1zX_-ldAQWGztx74BOA20-lGL8zhrjdGY/view) |
| E1_chebi_prefix_lr0.003_s42 | 0.003 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | rougeL 16.89 | [E1_chebi_prefix_lr0.003_s42.jsonl](https://drive.google.com/file/d/1cKGt3J4MVT2ic07k32_I6M-92PvDVGGa/view) |
| E1_chebi_prompt_lr0.003_s42 | 0.003 | 42 | 1250 | Tesla T4 | ok | rougeL 0.88 | [E1_chebi_prompt_lr0.003_s42.jsonl](https://drive.google.com/file/d/12N7kFrhCxmIHP8u42LoneI7rAz4JIU-4/view) |
| E1_chebi_adapter_lr0.0005_s42 | 0.0005 | 42 | 1250 | Tesla T4 | ok | rougeL 32.97 | [E1_chebi_adapter_lr0.0005_s42.jsonl](https://drive.google.com/file/d/1D5BFAGN0fO626K8Yjk7aW5C5QxHsHhl6/view) |
| E1_chebi_ia3_lr0.01_s42 | 0.01 | 42 | 1250 | Tesla T4 | ok | rougeL 30.26 | [E1_chebi_ia3_lr0.01_s42.jsonl](https://drive.google.com/file/d/16lMm7YQz6ZV2NTNXj54R2z0Xv1lfi_Md/view) |
| E1_chebi_simplexlora_lr0.002_s42 | 0.002 | 42 | 1250 | Tesla T4 | ok | rougeL 28.38 | [E1_chebi_simplexlora_lr0.002_s42.jsonl](https://drive.google.com/file/d/10A6H7-_qyxW0u0it1ciobS8wssjjvzzK/view) |

### H7: Memory vs batch size (full FT, LoRA, QLoRA)

| run_id | lr | seed | steps | GPU | status | result | predictions |
|---|---|---|---|---|---|---|---|
| E3_dialogsum_full_ft_bs8_steps100_mem_lr0.0003_s42 | 0.0003 | 42 | 100 | NVIDIA GeForce RTX 4090 | ok | peak 4572 MB |  |
| E3_dialogsum_full_ft_bs16_steps100_mem_lr0.0003_s42 | 0.0003 | 42 | 100 | NVIDIA GeForce RTX 4090 | ok | peak 8199 MB |  |
| E3_dialogsum_full_ft_bs32_steps100_mem_lr0.0003_s42 | 0.0003 | 42 | 100 | NVIDIA GeForce RTX 4090 | ok | peak 15460 MB |  |
| E3_dialogsum_lora_bs8_steps100_mem_lr0.001_s42 | 0.001 | 42 | 100 | NVIDIA GeForce RTX 4090 | ok | peak 3647 MB |  |
| E3_dialogsum_lora_bs16_steps100_mem_lr0.001_s42 | 0.001 | 42 | 100 | NVIDIA GeForce RTX 4090 | ok | peak 6952 MB |  |
| E3_dialogsum_lora_bs32_steps100_mem_lr0.001_s42 | 0.001 | 42 | 100 | NVIDIA GeForce RTX 4090 | ok | peak 13573 MB |  |
| E3_dialogsum_qlora_bs8_steps100_mem_lr0.001_s42 | 0.001 | 42 | 100 | NVIDIA GeForce RTX 4090 | ok | peak 3534 MB |  |
| E3_dialogsum_qlora_bs16_steps100_mem_lr0.001_s42 | 0.001 | 42 | 100 | NVIDIA GeForce RTX 4090 | ok | peak 6836 MB |  |
| E3_dialogsum_qlora_bs32_steps100_mem_lr0.001_s42 | 0.001 | 42 | 100 | NVIDIA GeForce RTX 4090 | ok | peak 13455 MB |  |

### H8: Speed of every finished model, merged and unmerged

| run_id | lr | seed | steps | GPU | status | result | predictions |
|---|---|---|---|---|---|---|---|
| E8_speed_phrasebank_zero_shot |  | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 26 ms (bs1, unmerged) |  |
| E8_speed_phrasebank_full_ft | 0.0003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 26 ms (bs1, unmerged) |  |
| E8_speed_phrasebank_lora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 36 ms (bs1, unmerged) |  |
| E8_speed_phrasebank_dora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 49 ms (bs1, unmerged) |  |
| E8_speed_phrasebank_qlora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 50 ms (bs1, unmerged) |  |
| E8_speed_phrasebank_simplexlora | 0.002 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 32 ms (bs1, unmerged) |  |
| E8_speed_phrasebank_prefix | 0.01 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 36 ms (bs1, unmerged) |  |
| E8_speed_phrasebank_prompt | 0.003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 27 ms (bs1, unmerged) |  |
| E8_speed_phrasebank_ptuning | 0.03 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 27 ms (bs1, unmerged) |  |
| E8_speed_phrasebank_adapter | 0.0005 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 37 ms (bs1, unmerged) |  |
| E8_speed_phrasebank_ia3 | 0.01 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 30 ms (bs1, unmerged) |  |
| E8_speed_phrasebank_lora_prefix | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 49 ms (bs1, unmerged) |  |
| E8_speed_phrasebank_lora_adapter | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 46 ms (bs1, unmerged) |  |
| E8_speed_phrasebank_lora_ah | 0.002 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 41 ms (bs1, unmerged) |  |
| E8_speed_phrasebank_prefix_ah | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 68 ms (bs1, unmerged) |  |
| E8_speed_dialogsum_zero_shot |  | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 88 ms (bs1, unmerged) |  |
| E8_speed_dialogsum_full_ft | 0.0003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 87 ms (bs1, unmerged) |  |
| E8_speed_dialogsum_lora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 110 ms (bs1, unmerged) |  |
| E8_speed_dialogsum_dora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 166 ms (bs1, unmerged) |  |
| E8_speed_dialogsum_qlora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 187 ms (bs1, unmerged) |  |
| E8_speed_dialogsum_simplexlora | 0.002 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 460 ms (bs1, unmerged) |  |
| E8_speed_dialogsum_prefix | 0.003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 809 ms (bs1, unmerged) |  |
| E8_speed_dialogsum_prompt | 0.003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 134 ms (bs1, unmerged) |  |
| E8_speed_dialogsum_ptuning | 0.03 | 42 |  | NVIDIA GeForce RTX 4090 | ok (marker, see section 4) | answer 151 ms (bs1, unmerged) |  |
| E8_speed_dialogsum_adapter | 0.0005 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 116 ms (bs1, unmerged) |  |
| E8_speed_dialogsum_ia3 | 0.01 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 382 ms (bs1, unmerged) |  |
| E8_speed_dialogsum_lora_prefix | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 617 ms (bs1, unmerged) |  |
| E8_speed_dialogsum_lora_adapter | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 671 ms (bs1, unmerged) |  |
| E8_speed_dialogsum_lora_ah | 0.002 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 558 ms (bs1, unmerged) |  |
| E8_speed_dialogsum_prefix_ah | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 550 ms (bs1, unmerged) |  |

### H9a: Remaining methods on DialogSum and ChEBI-20

| run_id | lr | seed | steps | GPU | status | result | predictions |
|---|---|---|---|---|---|---|---|
| E1_dialogsum_ptuning_lr0.03_s42 | 0.03 | 42 | 1558 | NVIDIA GeForce RTX 4090 | ok | rougeL 36.33 | [E1_dialogsum_ptuning_lr0.03_s42.jsonl](https://drive.google.com/file/d/1QNZ64ZFvEPynOdlZbYSmUMtGv0i_qMGJ/view) |
| E1_dialogsum_lora_prefix_lr0.001_s42 | 0.001 | 42 | 1558 | NVIDIA GeForce RTX 4090 | ok | rougeL 33.24 | [E1_dialogsum_lora_prefix_lr0.001_s42.jsonl](https://drive.google.com/file/d/1S527GqbJJneqJP4Ow5sZM3RMYy52RsLg/view) |
| E1_dialogsum_lora_adapter_lr0.001_s42 | 0.001 | 42 | 1558 | NVIDIA GeForce RTX 4090 | ok | rougeL 40.03 | [E1_dialogsum_lora_adapter_lr0.001_s42.jsonl](https://drive.google.com/file/d/1cBuVoqBW5YS2dftj56io4Nmkt_pmZrfO/view) |
| E1_dialogsum_lora_ah_lr0.002_s42 | 0.002 | 42 | 1558 | NVIDIA GeForce RTX 4090 | ok | rougeL 39.58 | [E1_dialogsum_lora_ah_lr0.002_s42.jsonl](https://drive.google.com/file/d/1GTM-V8lOqpIMjn9SGS4OhJ_pfX7OECWu/view) |
| E1_dialogsum_prefix_ah_lr0.001_s42 | 0.001 | 42 | 1558 | NVIDIA GeForce RTX 4090 | ok | rougeL 33.34 | [E1_dialogsum_prefix_ah_lr0.001_s42.jsonl](https://drive.google.com/file/d/15AdvuVv5kxkiCBwUPYwk8SFwVwAVhdOC/view) |
| E1_chebi_ptuning_lr0.03_s42 | | | | | NOT RUN | | |
| E1_chebi_lora_prefix_lr0.001_s42 | | | | | NOT RUN | | |
| E1_chebi_lora_adapter_lr0.001_s42 | | | | | NOT RUN | | |
| E1_chebi_lora_ah_lr0.002_s42 | | | | | NOT RUN | | |
| E1_chebi_prefix_ah_lr0.001_s42 | | | | | NOT RUN | | |

### H9b: LoRA rank study and QLoRA ranks

| run_id | lr | seed | steps | GPU | status | result | predictions |
|---|---|---|---|---|---|---|---|
| E2_phrasebank_lora_r1_lr0.001_s42 | 0.001 | 42 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 76.78 | [E2_phrasebank_lora_r1_lr0.001_s42.jsonl](https://drive.google.com/file/d/1iSYTQERj4dSrvpUOkS693zomyHnCiXIH/view) |
| E2_phrasebank_lora_r4_lr0.001_s42 | 0.001 | 42 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 79.62 | [E2_phrasebank_lora_r4_lr0.001_s42.jsonl](https://drive.google.com/file/d/1OoEjyJ4rV_sEmXXBUK9GZb6o9nin0fF8/view) |
| E2_phrasebank_lora_r16_lr0.001_s42 | 0.001 | 42 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 79.77 | [E2_phrasebank_lora_r16_lr0.001_s42.jsonl](https://drive.google.com/file/d/1iN0sORvcBZDHdoVwRrbDzu4Lk1gKb4g-/view) |
| E2_phrasebank_lora_r64_lr0.001_s42 | 0.001 | 42 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 78.21 | [E2_phrasebank_lora_r64_lr0.001_s42.jsonl](https://drive.google.com/file/d/1Rg_A1Qcm76ADryBCDLhnSswf5McL6dbU/view) |
| E2_chebi_lora_r4_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | rougeL 7.64 | [E2_chebi_lora_r4_lr0.001_s42.jsonl](https://drive.google.com/file/d/10EyewxSiZRZ13VHO0Nsg_QTM_GKQpdfL/view) |
| E2_chebi_lora_r16_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | rougeL 30.25 | [E2_chebi_lora_r16_lr0.001_s42.jsonl](https://drive.google.com/file/d/1DN245yUtmXdh405iNCeYaWIbDwj079Ey/view) |
| E2_chebi_lora_r64_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | rougeL 36.71 | [E2_chebi_lora_r64_lr0.001_s42.jsonl](https://drive.google.com/file/d/17FXbG7t9wInNmmRm3CQdbfMRVBJ3a3IM/view) |
| E2_chebi_lora_r256_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | rougeL 38.06 | [E2_chebi_lora_r256_lr0.001_s42.jsonl](https://drive.google.com/file/d/1YBlWaB80n2KMXKD3XimOSGTZjIDs4Y4J/view) |
| E2_chebi_lora_r8_tgtall_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | rougeL 37.03 | [E2_chebi_lora_r8_tgtall_lr0.001_s42.jsonl](https://drive.google.com/file/d/1zPlwnxKwA3MyPBKIQV74LOENeBVJDf9u/view) |
| E2_chebi_lora_r64_tgtall_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | rougeL 38.73 | [E2_chebi_lora_r64_tgtall_lr0.001_s42.jsonl](https://drive.google.com/file/d/1G3pNHVlFPt7W1mSZQ65wFT1uOMnYjmFG/view) |
| E3_phrasebank_qlora_r4_lr0.001_s42 | 0.001 | 42 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 80.54 | [E3_phrasebank_qlora_r4_lr0.001_s42.jsonl](https://drive.google.com/file/d/1IH-RYZ9sKOCgjax0h0RiE34q1U43untn/view) |
| E3_phrasebank_qlora_r16_lr0.001_s42 | 0.001 | 42 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 79.76 | [E3_phrasebank_qlora_r16_lr0.001_s42.jsonl](https://drive.google.com/file/d/1sX3-TORWoR8s_3snhAoLAX2u7NwVdhKm/view) |

### H9c: Number of virtual tokens

| run_id | lr | seed | steps | GPU | status | result | predictions |
|---|---|---|---|---|---|---|---|
| E4_phrasebank_prefix_vt5_lr0.003_s42 | 0.003 | 42 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 72.72 | [E4_phrasebank_prefix_vt5_lr0.003_s42.jsonl](https://drive.google.com/file/d/116jBpnp7yFhOlh-q2NYJes-vGaMXGM9q/view) |
| E4_phrasebank_prefix_vt50_lr0.003_s42 | 0.003 | 42 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 63.76 | [E4_phrasebank_prefix_vt50_lr0.003_s42.jsonl](https://drive.google.com/file/d/1qRHopx_jwMrj-aO9Xn6DCNcbCofbOwm_/view) |
| E4_phrasebank_prefix_vt100_lr0.003_s42 | 0.003 | 42 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 41.19 | [E4_phrasebank_prefix_vt100_lr0.003_s42.jsonl](https://drive.google.com/file/d/1aMW5QTe-IxtVCEoZRSK3RT4HK3z3D1go/view) |
| E4_phrasebank_prompt_vt5_lr0.003_s42 | 0.003 | 42 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 33.13 | [E4_phrasebank_prompt_vt5_lr0.003_s42.jsonl](https://drive.google.com/file/d/1JOdbtEohHvI21qHAGN5ORfDwu8mSbl4t/view) |
| E4_phrasebank_prompt_vt50_lr0.003_s42 | 0.003 | 42 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 61.93 | [E4_phrasebank_prompt_vt50_lr0.003_s42.jsonl](https://drive.google.com/file/d/1KcQG5wCEbGpVrgyU9SWKLN23Qy-fx1k6/view) |
| E4_phrasebank_prompt_vt100_lr0.003_s42 | 0.003 | 42 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 54.45 | [E4_phrasebank_prompt_vt100_lr0.003_s42.jsonl](https://drive.google.com/file/d/1V40jR4pInxBzhKsFu5UfoqB1EEQh9JrW/view) |
| E4_phrasebank_ptuning_vt5_lr0.03_s42 | 0.03 | 42 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 75.81 | [E4_phrasebank_ptuning_vt5_lr0.03_s42.jsonl](https://drive.google.com/file/d/1KrRFXFEQBmiwnNMG9Mk788CuiPLSs-i_/view) |
| E4_phrasebank_ptuning_vt50_lr0.03_s42 | 0.03 | 42 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 73.14 | [E4_phrasebank_ptuning_vt50_lr0.03_s42.jsonl](https://drive.google.com/file/d/1NlhH-Krk3NgLShnHrVqPYQdDjB0rpBp2/view) |
| E4_phrasebank_ptuning_vt100_lr0.03_s42 | 0.03 | 42 | 1215 | NVIDIA GeForce RTX 4090 | ok | macro_f1 75.55 | [E4_phrasebank_ptuning_vt100_lr0.03_s42.jsonl](https://drive.google.com/file/d/1NzPAXhPagfpIE4waxROA_xvCud--5adK/view) |

### H9d: Little training data (32 / 128 / 512 examples)

| run_id | lr | seed | steps | GPU | status | result | predictions |
|---|---|---|---|---|---|---|---|
| E5_phrasebank_full_ft_min200_n32_lr0.0003_s42 | 0.0003 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 72.25 | [E5_phrasebank_full_ft_min200_n32_lr0.0003_s42.jsonl](https://drive.google.com/file/d/1oXxOlgPU8BNDAyqrsYm38gZ01tjvPEXn/view) |
| E5_phrasebank_full_ft_min200_n32_lr0.0003_s43 | 0.0003 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 72.05 | [E5_phrasebank_full_ft_min200_n32_lr0.0003_s43.jsonl](https://drive.google.com/file/d/1QlgEAbEw1ZXMLoKvHMTm6oaFmGisUKX0/view) |
| E5_phrasebank_full_ft_min200_n32_lr0.0003_s44 | 0.0003 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 69.28 | [E5_phrasebank_full_ft_min200_n32_lr0.0003_s44.jsonl](https://drive.google.com/file/d/1G-1eQ-Q3iOOncoJMCTBIQb3r15jkTd1m/view) |
| E5_phrasebank_lora_min200_n32_lr0.001_s42 | 0.001 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 71.13 | [E5_phrasebank_lora_min200_n32_lr0.001_s42.jsonl](https://drive.google.com/file/d/1jzRYKFapzKTBp82W575_ezgN-_3XGpaL/view) |
| E5_phrasebank_lora_min200_n32_lr0.001_s43 | 0.001 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 72.03 | [E5_phrasebank_lora_min200_n32_lr0.001_s43.jsonl](https://drive.google.com/file/d/1_Ff2_uJXjoKwUd4fZRUKmhQTp_iorDBl/view) |
| E5_phrasebank_lora_min200_n32_lr0.001_s44 | 0.001 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 73.22 | [E5_phrasebank_lora_min200_n32_lr0.001_s44.jsonl](https://drive.google.com/file/d/1PLb4eZQ-1YoZlR0EA2T05bpmoW6-7Ke4/view) |
| E5_phrasebank_prefix_min200_n32_lr0.003_s42 | 0.003 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 54.25 | [E5_phrasebank_prefix_min200_n32_lr0.003_s42.jsonl](https://drive.google.com/file/d/18olCbFai83p8rQ0GG8ekLgwKeINtXzUh/view) |
| E5_phrasebank_prefix_min200_n32_lr0.003_s43 | 0.003 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 38.51 | [E5_phrasebank_prefix_min200_n32_lr0.003_s43.jsonl](https://drive.google.com/file/d/1OeZASwodk1LQPUg2OIxckZTc6xcKAOtb/view) |
| E5_phrasebank_prefix_min200_n32_lr0.003_s44 | 0.003 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 70.55 | [E5_phrasebank_prefix_min200_n32_lr0.003_s44.jsonl](https://drive.google.com/file/d/1hNOsUwNX3YzsEOqrU7BgxynATdj6tA-Z/view) |
| E5_phrasebank_prompt_min200_n32_lr0.003_s42 | 0.003 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 32.26 | [E5_phrasebank_prompt_min200_n32_lr0.003_s42.jsonl](https://drive.google.com/file/d/1bmP0grlBCpb4Q1jLw95CDEY43AkvZdNe/view) |
| E5_phrasebank_prompt_min200_n32_lr0.003_s43 | 0.003 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 32.26 | [E5_phrasebank_prompt_min200_n32_lr0.003_s43.jsonl](https://drive.google.com/file/d/1IQr8D0V6tq3qvLtmi4FLkOg_Hj1_EyXF/view) |
| E5_phrasebank_prompt_min200_n32_lr0.003_s44 | 0.003 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 32.26 | [E5_phrasebank_prompt_min200_n32_lr0.003_s44.jsonl](https://drive.google.com/file/d/114PL1rmu0w9IA-r6teIQN9_fo3HDns9e/view) |
| E5_phrasebank_adapter_min200_n32_lr0.0005_s42 | 0.0005 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 71.32 | [E5_phrasebank_adapter_min200_n32_lr0.0005_s42.jsonl](https://drive.google.com/file/d/1eZqtIgwCjD0luTk1Xuq6NncJnPIcP8MX/view) |
| E5_phrasebank_adapter_min200_n32_lr0.0005_s43 | 0.0005 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 72.44 | [E5_phrasebank_adapter_min200_n32_lr0.0005_s43.jsonl](https://drive.google.com/file/d/1wERixk_bNYDb6bT3NDJZLJf-4sSTjwPw/view) |
| E5_phrasebank_adapter_min200_n32_lr0.0005_s44 | 0.0005 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 69.47 | [E5_phrasebank_adapter_min200_n32_lr0.0005_s44.jsonl](https://drive.google.com/file/d/1b8bQE-P8WtuJ2u6qQnIvsULGsKQX8-l3/view) |
| E5_phrasebank_ia3_min200_n32_lr0.01_s42 | 0.01 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 69.32 | [E5_phrasebank_ia3_min200_n32_lr0.01_s42.jsonl](https://drive.google.com/file/d/1ZIcKjvAgYHSQtsH6enc92W4nQ4BjIeBn/view) |
| E5_phrasebank_ia3_min200_n32_lr0.01_s43 | 0.01 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 72.86 | [E5_phrasebank_ia3_min200_n32_lr0.01_s43.jsonl](https://drive.google.com/file/d/1GMY7-beddXSDhW5BrUFqo30s-4iR8P4B/view) |
| E5_phrasebank_ia3_min200_n32_lr0.01_s44 | 0.01 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 72.48 | [E5_phrasebank_ia3_min200_n32_lr0.01_s44.jsonl](https://drive.google.com/file/d/1zvr1I2CkK9DoIkIjiGweFaZi8l02-cos/view) |
| E5_phrasebank_simplexlora_min200_n32_lr0.002_s42 | 0.002 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 67.99 | [E5_phrasebank_simplexlora_min200_n32_lr0.002_s42.jsonl](https://drive.google.com/file/d/1MiHL7_s1aCLQEsoLOoyVzBfo-URzrj7I/view) |
| E5_phrasebank_simplexlora_min200_n32_lr0.002_s43 | 0.002 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 73.06 | [E5_phrasebank_simplexlora_min200_n32_lr0.002_s43.jsonl](https://drive.google.com/file/d/1k0wL-J3Njfi2OcAlUN3u4IxOvf15ZFBn/view) |
| E5_phrasebank_simplexlora_min200_n32_lr0.002_s44 | 0.002 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 73.04 | [E5_phrasebank_simplexlora_min200_n32_lr0.002_s44.jsonl](https://drive.google.com/file/d/1vTpbvC4KEuUrCdN4VVJQg7oVj13DOiKk/view) |
| E5_phrasebank_full_ft_min200_n128_lr0.0003_s42 | 0.0003 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 77.28 | [E5_phrasebank_full_ft_min200_n128_lr0.0003_s42.jsonl](https://drive.google.com/file/d/1JKvhv8hckQwKmC8fI8oWxi_8Q6KY1MLm/view) |
| E5_phrasebank_full_ft_min200_n128_lr0.0003_s43 | 0.0003 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 74.44 | [E5_phrasebank_full_ft_min200_n128_lr0.0003_s43.jsonl](https://drive.google.com/file/d/1mAj-r37XXrnjIGmaIoVjAxKvAcgZmwfD/view) |
| E5_phrasebank_full_ft_min200_n128_lr0.0003_s44 | 0.0003 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 75.35 | [E5_phrasebank_full_ft_min200_n128_lr0.0003_s44.jsonl](https://drive.google.com/file/d/1Xsf0CU5qr9SsFJA7RUfpCqLjxjn1lOTK/view) |
| E5_phrasebank_lora_min200_n128_lr0.001_s42 | 0.001 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 74.00 | [E5_phrasebank_lora_min200_n128_lr0.001_s42.jsonl](https://drive.google.com/file/d/1XLGoBin1GQgVofQDIyMJnxBXSDBFdn4H/view) |
| E5_phrasebank_lora_min200_n128_lr0.001_s43 | 0.001 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 72.48 | [E5_phrasebank_lora_min200_n128_lr0.001_s43.jsonl](https://drive.google.com/file/d/1lc6iDniOKk_2ToTArCUREP5AjgNO6-nq/view) |
| E5_phrasebank_lora_min200_n128_lr0.001_s44 | 0.001 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 73.22 | [E5_phrasebank_lora_min200_n128_lr0.001_s44.jsonl](https://drive.google.com/file/d/1SmObLdydecAiPsNO54KYp5XlDMySxZtc/view) |
| E5_phrasebank_prefix_min200_n128_lr0.003_s42 | 0.003 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 69.98 | [E5_phrasebank_prefix_min200_n128_lr0.003_s42.jsonl](https://drive.google.com/file/d/1MbYTZOt36kjsLTaEahwUlk5JHQWkzzCM/view) |
| E5_phrasebank_prefix_min200_n128_lr0.003_s43 | 0.003 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 71.38 | [E5_phrasebank_prefix_min200_n128_lr0.003_s43.jsonl](https://drive.google.com/file/d/1qdQozb-XgStXgcWWAfFjrnWvCnh-m1AQ/view) |
| E5_phrasebank_prefix_min200_n128_lr0.003_s44 | 0.003 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 70.35 | [E5_phrasebank_prefix_min200_n128_lr0.003_s44.jsonl](https://drive.google.com/file/d/1MAIu5dkwGX5u313GIdX-VoFBb7-CKIyS/view) |
| E5_phrasebank_prompt_min200_n128_lr0.003_s42 | 0.003 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 32.26 | [E5_phrasebank_prompt_min200_n128_lr0.003_s42.jsonl](https://drive.google.com/file/d/1GWIKs6DPaQwGjIbg-uH6_nmMHRJOjZ0R/view) |
| E5_phrasebank_prompt_min200_n128_lr0.003_s43 | 0.003 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 32.26 | [E5_phrasebank_prompt_min200_n128_lr0.003_s43.jsonl](https://drive.google.com/file/d/1Bv9ku9d1Nb7Ez1mpdAfV3a-9xWpvIWmP/view) |
| E5_phrasebank_prompt_min200_n128_lr0.003_s44 | 0.003 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 32.26 | [E5_phrasebank_prompt_min200_n128_lr0.003_s44.jsonl](https://drive.google.com/file/d/1j460veAh0oaTdWLsozfDZWOhLM38iY-d/view) |
| E5_phrasebank_adapter_min200_n128_lr0.0005_s42 | 0.0005 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 75.33 | [E5_phrasebank_adapter_min200_n128_lr0.0005_s42.jsonl](https://drive.google.com/file/d/1pLdoGs9nJRtyhnmPRfEhHlpvbpmQ0UNw/view) |
| E5_phrasebank_adapter_min200_n128_lr0.0005_s43 | 0.0005 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 72.73 | [E5_phrasebank_adapter_min200_n128_lr0.0005_s43.jsonl](https://drive.google.com/file/d/11j2G0_okMVjtEmm1tWhPtwmuolPiCH2m/view) |
| E5_phrasebank_adapter_min200_n128_lr0.0005_s44 | 0.0005 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 73.01 | [E5_phrasebank_adapter_min200_n128_lr0.0005_s44.jsonl](https://drive.google.com/file/d/1m3ka4VVdEvNxGeiILRoIPKk7O5eAtcDL/view) |
| E5_phrasebank_ia3_min200_n128_lr0.01_s42 | 0.01 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 74.60 | [E5_phrasebank_ia3_min200_n128_lr0.01_s42.jsonl](https://drive.google.com/file/d/198OhCXLyNhOy1ObeHx7mlDQ4sDWKtS21/view) |
| E5_phrasebank_ia3_min200_n128_lr0.01_s43 | 0.01 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 73.91 | [E5_phrasebank_ia3_min200_n128_lr0.01_s43.jsonl](https://drive.google.com/file/d/1umZW27vEEUSJQAZUsVO47AhL4hKvUP-x/view) |
| E5_phrasebank_ia3_min200_n128_lr0.01_s44 | 0.01 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 74.26 | [E5_phrasebank_ia3_min200_n128_lr0.01_s44.jsonl](https://drive.google.com/file/d/1wIHEH1XT_TygAGMFV0INio5-4fpBwCVy/view) |
| E5_phrasebank_simplexlora_min200_n128_lr0.002_s42 | 0.002 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 74.90 | [E5_phrasebank_simplexlora_min200_n128_lr0.002_s42.jsonl](https://drive.google.com/file/d/12mXfuU1vs3Z4KSzbs4m6qaLCTFOs_EJr/view) |
| E5_phrasebank_simplexlora_min200_n128_lr0.002_s43 | 0.002 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 73.60 | [E5_phrasebank_simplexlora_min200_n128_lr0.002_s43.jsonl](https://drive.google.com/file/d/1lK5lzluSyC3V0DPFTQeBw2AqKSRNLIwy/view) |
| E5_phrasebank_simplexlora_min200_n128_lr0.002_s44 | 0.002 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 75.70 | [E5_phrasebank_simplexlora_min200_n128_lr0.002_s44.jsonl](https://drive.google.com/file/d/1JaQf6PIEmlHp7q6Jc69QiVngFc3XZ2uB/view) |
| E5_phrasebank_full_ft_min200_n512_lr0.0003_s42 | 0.0003 | 42 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 78.89 | [E5_phrasebank_full_ft_min200_n512_lr0.0003_s42.jsonl](https://drive.google.com/file/d/1z6y3S3JBFEKrUXWaAPKJfZhTJ-c9NHwD/view) |
| E5_phrasebank_full_ft_min200_n512_lr0.0003_s43 | 0.0003 | 43 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 77.44 | [E5_phrasebank_full_ft_min200_n512_lr0.0003_s43.jsonl](https://drive.google.com/file/d/1B6HMFxqftW8WEuv3Cn-bME_5xe2E5MH1/view) |
| E5_phrasebank_full_ft_min200_n512_lr0.0003_s44 | 0.0003 | 44 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 77.25 | [E5_phrasebank_full_ft_min200_n512_lr0.0003_s44.jsonl](https://drive.google.com/file/d/14bCXzok7F1EjXseiynCZbKJ6duRycGdo/view) |
| E5_phrasebank_lora_min200_n512_lr0.001_s42 | 0.001 | 42 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 74.40 | [E5_phrasebank_lora_min200_n512_lr0.001_s42.jsonl](https://drive.google.com/file/d/1mseiCZF0Rg0bdnfW6ZmpNJmHnv1TJdKJ/view) |
| E5_phrasebank_lora_min200_n512_lr0.001_s43 | 0.001 | 43 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 75.02 | [E5_phrasebank_lora_min200_n512_lr0.001_s43.jsonl](https://drive.google.com/file/d/1kAV9nj_srl-UVzD_q5pXOhhl0yyDhvUB/view) |
| E5_phrasebank_lora_min200_n512_lr0.001_s44 | 0.001 | 44 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 74.74 | [E5_phrasebank_lora_min200_n512_lr0.001_s44.jsonl](https://drive.google.com/file/d/1TpWMv3oHfkBgW2Q2R7Axmxzxpo7VaUHl/view) |
| E5_phrasebank_prefix_min200_n512_lr0.003_s42 | 0.003 | 42 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 38.48 | [E5_phrasebank_prefix_min200_n512_lr0.003_s42.jsonl](https://drive.google.com/file/d/1wgr9fBSWqNxwofFhgT5ioKVm4BJb4v2p/view) |
| E5_phrasebank_prefix_min200_n512_lr0.003_s43 | 0.003 | 43 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 59.47 | [E5_phrasebank_prefix_min200_n512_lr0.003_s43.jsonl](https://drive.google.com/file/d/1l7JRNUzOoyBED4SI465DNxOnH5wZlFGj/view) |
| E5_phrasebank_prefix_min200_n512_lr0.003_s44 | 0.003 | 44 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 31.56 | [E5_phrasebank_prefix_min200_n512_lr0.003_s44.jsonl](https://drive.google.com/file/d/1VoVKWbfBOXDj2ZEINXp6_0XTLV1RlPv1/view) |
| E5_phrasebank_prompt_min200_n512_lr0.003_s42 | 0.003 | 42 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 32.26 | [E5_phrasebank_prompt_min200_n512_lr0.003_s42.jsonl](https://drive.google.com/file/d/1PPv2-kwcWasgNP1jyE6xyz-4SOd22qvy/view) |
| E5_phrasebank_prompt_min200_n512_lr0.003_s43 | 0.003 | 43 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 32.26 | [E5_phrasebank_prompt_min200_n512_lr0.003_s43.jsonl](https://drive.google.com/file/d/1u5uIC9IoLXgqaK3T3KzxDCEjc40VhrUs/view) |
| E5_phrasebank_prompt_min200_n512_lr0.003_s44 | 0.003 | 44 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 32.26 | [E5_phrasebank_prompt_min200_n512_lr0.003_s44.jsonl](https://drive.google.com/file/d/1POOULdzRoTDWunkgfKqlkQ3SoHNULSLu/view) |
| E5_phrasebank_adapter_min200_n512_lr0.0005_s42 | 0.0005 | 42 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 76.49 | [E5_phrasebank_adapter_min200_n512_lr0.0005_s42.jsonl](https://drive.google.com/file/d/1OTUIQLKbhAmV3t9hNQUegw7x6IcwDUBx/view) |
| E5_phrasebank_adapter_min200_n512_lr0.0005_s43 | 0.0005 | 43 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 77.28 | [E5_phrasebank_adapter_min200_n512_lr0.0005_s43.jsonl](https://drive.google.com/file/d/1o3sN9IcXagPW41hXPvtlymreyDkFoTAy/view) |
| E5_phrasebank_adapter_min200_n512_lr0.0005_s44 | 0.0005 | 44 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 76.17 | [E5_phrasebank_adapter_min200_n512_lr0.0005_s44.jsonl](https://drive.google.com/file/d/1BpDgKttK47R4tgng5RX6ZIAcYt3U9gEz/view) |
| E5_phrasebank_ia3_min200_n512_lr0.01_s42 | 0.01 | 42 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 74.67 | [E5_phrasebank_ia3_min200_n512_lr0.01_s42.jsonl](https://drive.google.com/file/d/1m_-FkYYIA71DoZuk7LQTMBv-WAkfUKTS/view) |
| E5_phrasebank_ia3_min200_n512_lr0.01_s43 | 0.01 | 43 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 73.51 | [E5_phrasebank_ia3_min200_n512_lr0.01_s43.jsonl](https://drive.google.com/file/d/1jb2O2zAbzEaF0n1rRFHCBi-IpHVJEQPd/view) |
| E5_phrasebank_ia3_min200_n512_lr0.01_s44 | 0.01 | 44 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 74.81 | [E5_phrasebank_ia3_min200_n512_lr0.01_s44.jsonl](https://drive.google.com/file/d/1vEM2BU_eQ-NfB_vFik0tBvCzPkgzRc98/view) |
| E5_phrasebank_simplexlora_min200_n512_lr0.002_s42 | 0.002 | 42 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 77.11 | [E5_phrasebank_simplexlora_min200_n512_lr0.002_s42.jsonl](https://drive.google.com/file/d/1kHe7rXzNoCtaVvxb7ZgGqeeMh4uBQaAX/view) |
| E5_phrasebank_simplexlora_min200_n512_lr0.002_s43 | 0.002 | 43 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 76.15 | [E5_phrasebank_simplexlora_min200_n512_lr0.002_s43.jsonl](https://drive.google.com/file/d/1lYqMKoMXY8cBtBHA5LR0I0s3rcgm6qxC/view) |
| E5_phrasebank_simplexlora_min200_n512_lr0.002_s44 | 0.002 | 44 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 75.91 | [E5_phrasebank_simplexlora_min200_n512_lr0.002_s44.jsonl](https://drive.google.com/file/d/1bivmHhogAbdEV6D7TngeExwpN-J_Oo6v/view) |

### H9e: Forgetting probes (no training)

| run_id | lr | seed | steps | GPU | status | result | predictions |
|---|---|---|---|---|---|---|---|
| E6_forgetting_all_zero_shot |  | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 88.4, phrasebank 33.7, dolly 25.2, dialogsum 18.3, chebi 1.8 |  |
| E6_forgetting_phrasebank_full_ft | 0.0003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 56.8, dolly 10.1, dialogsum 14.5, chebi 1.2 |  |
| E6_forgetting_phrasebank_lora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 80.7, dolly 14.8, dialogsum 15.3, chebi 3.2 |  |
| E6_forgetting_phrasebank_dora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 80.6, dolly 12.6, dialogsum 14.6, chebi 4.2 |  |
| E6_forgetting_phrasebank_qlora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 78.7, dolly 15.4, dialogsum 15.2, chebi 2.4 |  |
| E6_forgetting_phrasebank_prefix | 0.003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 86.2, dolly 0.1, dialogsum 0.0, chebi 0.0 |  |
| E6_forgetting_phrasebank_prompt | 0.003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 86.2, dolly 0.0, dialogsum 0.0, chebi 0.0 |  |
| E6_forgetting_phrasebank_adapter | 0.0005 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 63.3, dolly 0.1, dialogsum 0.0, chebi 0.0 |  |
| E6_forgetting_phrasebank_ia3 | 0.01 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 82.9, dolly 17.4, dialogsum 16.2, chebi 0.9 |  |
| E6_forgetting_phrasebank_simplexlora | 0.002 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 78.0, dolly 0.3, dialogsum 1.1, chebi 0.0 |  |
| E6_forgetting_dolly_full_ft | 0.0003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 87.6, phrasebank 34.9, dialogsum 23.6, chebi 2.2 |  |
| E6_forgetting_dolly_lora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 86.9, phrasebank 35.0, dialogsum 22.4, chebi 2.1 |  |
| E6_forgetting_dolly_dora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 86.7, phrasebank 35.1, dialogsum 21.6, chebi 1.4 |  |
| E6_forgetting_dolly_qlora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 86.7, phrasebank 35.2, dialogsum 21.4, chebi 2.1 |  |
| E6_forgetting_dolly_prefix | 0.003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 86.8, phrasebank 41.0, dialogsum 17.3, chebi 3.2 |  |
| E6_forgetting_dolly_prompt | 0.003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 86.7, phrasebank 27.4, dialogsum 17.7, chebi 1.0 |  |
| E6_forgetting_dolly_adapter | 0.0005 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 87.3, phrasebank 34.9, dialogsum 19.2, chebi 1.2 |  |
| E6_forgetting_dolly_ia3 | 0.01 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 86.8, phrasebank 33.7, dialogsum 22.4, chebi 1.4 |  |
| E6_forgetting_dolly_simplexlora | 0.002 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 86.8, phrasebank 35.0, dialogsum 22.9, chebi 1.6 |  |
| E6_forgetting_dialogsum_full_ft | 0.0003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 86.7, phrasebank 27.4, dolly 24.9, chebi 2.3 |  |
| E6_forgetting_dialogsum_lora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 87.8, phrasebank 29.3, dolly 23.3, chebi 1.6 |  |
| E6_forgetting_dialogsum_dora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 87.6, phrasebank 30.3, dolly 23.5, chebi 1.5 |  |
| E6_forgetting_dialogsum_qlora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 87.4, phrasebank 29.4, dolly 21.0, chebi 1.5 |  |
| E6_forgetting_dialogsum_prefix | 0.003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 71.2, phrasebank 34.5, dolly 13.0, chebi 8.2 |  |
| E6_forgetting_dialogsum_prompt | 0.003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 87.4, phrasebank 32.7, dolly 19.1, chebi 1.4 |  |
| E6_forgetting_dialogsum_adapter | 0.0005 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 86.9, phrasebank 35.6, dolly 24.3, chebi 2.8 |  |
| E6_forgetting_dialogsum_ia3 | 0.01 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 85.7, phrasebank 37.1, dolly 23.5, chebi 1.2 |  |
| E6_forgetting_dialogsum_simplexlora | 0.002 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 87.5, phrasebank 28.4, dolly 24.8, chebi 1.4 |  |
| E6_forgetting_chebi_full_ft | 0.0003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 87.4, phrasebank 33.9, dolly 15.5, dialogsum 14.5 |  |
| E6_forgetting_chebi_lora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 85.1, phrasebank 18.8, dolly 16.8, dialogsum 19.6 |  |
| E6_forgetting_chebi_dora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 84.5, phrasebank 19.5, dolly 17.5, dialogsum 18.7 |  |
| E6_forgetting_chebi_qlora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 86.2, phrasebank 24.4, dolly 17.5, dialogsum 19.6 |  |
| E6_forgetting_chebi_prefix | 0.003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 84.5, phrasebank 35.4, dolly 4.4, dialogsum 12.2 |  |
| E6_forgetting_chebi_prompt | 0.003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 87.6, phrasebank 34.6, dolly 12.3, dialogsum 17.0 |  |
| E6_forgetting_chebi_adapter | 0.0005 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 0.0, phrasebank 0.0, dolly 4.4, dialogsum 8.0 |  |
| E6_forgetting_chebi_ia3 | 0.01 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 85.0, phrasebank 28.4, dolly 16.2, dialogsum 15.9 |  |
| E6_forgetting_chebi_simplexlora | 0.002 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 75.8, phrasebank 11.9, dolly 9.1, dialogsum 14.8 |  |

### Follow-up, replacement and diverged runs (outside the plans' final spec lists)

| run_id | plan tag | lr | seed | GPU | status | result | predictions |
|---|---|---|---|---|---|---|---|
| E1_chebi_adapter_lr0.0005_s43 | V3C1 | 0.0005 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 36.33 | [E1_chebi_adapter_lr0.0005_s43.jsonl](https://drive.google.com/file/d/1VrD6a3twSevT3XBdDWFkcG1YDSTd9w0N/view) |
| E1_chebi_adapter_lr0.0005_s44 | V3C2 | 0.0005 | 44 | NVIDIA GeForce RTX 4090 | ok | rougeL 29.79 | [E1_chebi_adapter_lr0.0005_s44.jsonl](https://drive.google.com/file/d/1UfT18AvS8fA6Auet0JbofI_i2CWrWyM-/view) |
| E1_chebi_dora_lr0.001_s43 | V3C1 | 0.001 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 21.87 | [E1_chebi_dora_lr0.001_s43.jsonl](https://drive.google.com/file/d/1-3WRqkXWTodxLU1f0grRXeaIoIkdLQoi/view) |
| E1_chebi_dora_lr0.001_s44 | V3C2 | 0.001 | 44 | NVIDIA GeForce RTX 4090 | ok | rougeL 14.85 | [E1_chebi_dora_lr0.001_s44.jsonl](https://drive.google.com/file/d/1SECK3r8LRaBU7qd5SrEG7YoAeaZo-WfV/view) |
| E1_chebi_full_ft_lr0.0003_s43 | V3C1 | 0.0003 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 39.86 | [E1_chebi_full_ft_lr0.0003_s43.jsonl](https://drive.google.com/file/d/12wmdqRDoFyBr8EZmfZiXcZnuPxHAUO9U/view) |
| E1_chebi_full_ft_lr0.0003_s44 | V3C2 | 0.0003 | 44 | NVIDIA GeForce RTX 4090 | ok | rougeL 39.64 | [E1_chebi_full_ft_lr0.0003_s44.jsonl](https://drive.google.com/file/d/1WsF06wT9FxzEzDWHuKkcIWiVemgHTnoN/view) |
| E1_chebi_ia3_lr0.01_s43 | V3C1 | 0.01 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 30.09 | [E1_chebi_ia3_lr0.01_s43.jsonl](https://drive.google.com/file/d/1h54g0qmtf7tYArKrbksUtotwhCswJwqZ/view) |
| E1_chebi_ia3_lr0.01_s44 | V3C2 | 0.01 | 44 | NVIDIA GeForce RTX 4090 | ok | rougeL 29.89 | [E1_chebi_ia3_lr0.01_s44.jsonl](https://drive.google.com/file/d/1i_tBw2R0coC6i4ijBlH9mpbI0stMMHow/view) |
| E1_chebi_lora_lr0.001_s43 | V3C1 | 0.001 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 17.85 | [E1_chebi_lora_lr0.001_s43.jsonl](https://drive.google.com/file/d/1oLZTrFEWgDz1E4-uX7ukadw1_DY8grTI/view) |
| E1_chebi_lora_lr0.001_s44 | V3C2 | 0.001 | 44 | NVIDIA GeForce RTX 4090 | ok | rougeL 19.52 | [E1_chebi_lora_lr0.001_s44.jsonl](https://drive.google.com/file/d/1RW4R12AMOyZ63Q-26WrFIeV4SanhPa-d/view) |
| E1_chebi_prefix_lr0.001_s42 | V2P1 | 0.001 | 42 | NVIDIA GeForce RTX 4090 | ok | rougeL 10.90 | [E1_chebi_prefix_lr0.001_s42.jsonl](https://drive.google.com/file/d/1DxV1zkjkv5lWDH8kyCtB7IawNLGeRQfr/view) |
| E1_chebi_prefix_lr0.003_s43 | V3C1 | 0.003 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 13.15 | [E1_chebi_prefix_lr0.003_s43.jsonl](https://drive.google.com/file/d/1aJzQ8jm4jYWz1i9eLmPi_gjYwY10wfFB/view) |
| E1_chebi_prefix_lr0.003_s44 | V3C2 | 0.003 | 44 | NVIDIA GeForce RTX 4090 | ok | rougeL 13.07 | [E1_chebi_prefix_lr0.003_s44.jsonl](https://drive.google.com/file/d/1v5BUhkEebtau-qGicBx7TCTm3XKhC8iv/view) |
| E1_chebi_prefix_lr0.01_s42 | H6 | 0.01 | 42 | Tesla T4 | guard_failed | the loss did not go down (start 3.0719, end 4.0216) |  |
| E1_chebi_prompt_lr0.003_s43 | V3C1 | 0.003 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 0.87 | [E1_chebi_prompt_lr0.003_s43.jsonl](https://drive.google.com/file/d/1kfwiTLRLxB4ZfouKlJLsRHKM3c_6cufn/view) |
| E1_chebi_prompt_lr0.003_s44 | V3C2 | 0.003 | 44 | NVIDIA GeForce RTX 4090 | ok | rougeL 0.89 | [E1_chebi_prompt_lr0.003_s44.jsonl](https://drive.google.com/file/d/1OEZmoGM5y-XyAjePY8dboAn-CNbE-LIZ/view) |
| E1_chebi_qlora_lr0.001_s43 | V3C1 | 0.001 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 31.70 | [E1_chebi_qlora_lr0.001_s43.jsonl](https://drive.google.com/file/d/1b_bhbD49ZpEFqtT5VFXkmhx1YmDIuOz2/view) |
| E1_chebi_qlora_lr0.001_s44 | V3C2 | 0.001 | 44 | NVIDIA GeForce RTX 4090 | ok | rougeL 22.82 | [E1_chebi_qlora_lr0.001_s44.jsonl](https://drive.google.com/file/d/1-t0aXuW5cHFJdxxKUmy4E66lb-KnT4CN/view) |
| E1_chebi_simplexlora_lr0.002_s43 | V3C1 | 0.002 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 33.34 | [E1_chebi_simplexlora_lr0.002_s43.jsonl](https://drive.google.com/file/d/1eF4vYOgrH2lyukXC4ef4hlPLq5tAn2Cu/view) |
| E1_chebi_simplexlora_lr0.002_s44 | V3C2 | 0.002 | 44 | NVIDIA GeForce RTX 4090 | ok | rougeL 32.16 | [E1_chebi_simplexlora_lr0.002_s44.jsonl](https://drive.google.com/file/d/1nZleB_UhBwgKx2D6Y_n3Bgn1yrfP-BMl/view) |
| E1_dialogsum_adapter_lr0.0005_s43 | V2D1 | 0.0005 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 39.42 | [E1_dialogsum_adapter_lr0.0005_s43.jsonl](https://drive.google.com/file/d/1oxoGFY9Y5I5GfY6TZ0fs4aFriUguiwxk/view) |
| E1_dialogsum_adapter_lr0.0005_s44 | V2D2 | 0.0005 | 44 | NVIDIA L40S | ok | rougeL 39.79 | [E1_dialogsum_adapter_lr0.0005_s44.jsonl](https://drive.google.com/file/d/1aj-iC4876zo9pQNaB4qaunAZL_5dq0Ez/view) |
| E1_dialogsum_dora_lr0.001_s43 | V2D1 | 0.001 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 38.28 | [E1_dialogsum_dora_lr0.001_s43.jsonl](https://drive.google.com/file/d/1h8c0dPmTcgUAVBVG51dfb8ub73sn8Y0j/view) |
| E1_dialogsum_dora_lr0.001_s44 | V2D2 | 0.001 | 44 | NVIDIA L40S | ok | rougeL 38.74 | [E1_dialogsum_dora_lr0.001_s44.jsonl](https://drive.google.com/file/d/1qrWIlQ3ZbszCXDiBd830qrenHkEvHQ_X/view) |
| E1_dialogsum_full_ft_lr0.0003_s43 | V2D1 | 0.0003 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 41.15 | [E1_dialogsum_full_ft_lr0.0003_s43.jsonl](https://drive.google.com/file/d/1Qvo1NeD9lvP1Cme3PovxBr2kZaWR_DUD/view) |
| E1_dialogsum_full_ft_lr0.0003_s44 | V2D2 | 0.0003 | 44 | NVIDIA L40S | ok | rougeL 40.47 | [E1_dialogsum_full_ft_lr0.0003_s44.jsonl](https://drive.google.com/file/d/1jMf8TpgPpXPeGt5UySXDZmEoErnmgMmH/view) |
| E1_dialogsum_ia3_lr0.01_s43 | V2D1 | 0.01 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 38.57 | [E1_dialogsum_ia3_lr0.01_s43.jsonl](https://drive.google.com/file/d/16sF0IAvRu5VzNmtZKkEr41Og3B5vaiV1/view) |
| E1_dialogsum_ia3_lr0.01_s44 | V2D2 | 0.01 | 44 | NVIDIA L40S | ok | rougeL 38.03 | [E1_dialogsum_ia3_lr0.01_s44.jsonl](https://drive.google.com/file/d/1FXtAb9U2_aQjXZkGr7741BEcrXeWbR5H/view) |
| E1_dialogsum_lora_lr0.001_s43 | V2D1 | 0.001 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 38.54 | [E1_dialogsum_lora_lr0.001_s43.jsonl](https://drive.google.com/file/d/1vj67_TLOQquQqtvQpOA74lZ82usD3mFI/view) |
| E1_dialogsum_lora_lr0.001_s44 | V2D2 | 0.001 | 44 | NVIDIA L40S | ok | rougeL 38.78 | [E1_dialogsum_lora_lr0.001_s44.jsonl](https://drive.google.com/file/d/1HGnK4c6nsleYdTR8XyjBbrry4-2DXEwV/view) |
| E1_dialogsum_prefix_lr0.001_s42 | V2P1 | 0.001 | 42 | NVIDIA GeForce RTX 4090 | ok | rougeL 21.24 | [E1_dialogsum_prefix_lr0.001_s42.jsonl](https://drive.google.com/file/d/11rKRvNhECx8BkPic-hkfTQdpetvc2-aU/view) |
| E1_dialogsum_prefix_lr0.001_s43 | V2P1 | 0.001 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 22.98 | [E1_dialogsum_prefix_lr0.001_s43.jsonl](https://drive.google.com/file/d/1PVjfKZMI0_UP6YiS1230KHqtW9iHzJa7/view) |
| E1_dialogsum_prefix_lr0.001_s44 | V2P1 | 0.001 | 44 | NVIDIA GeForce RTX 4090 | ok | rougeL 23.24 | [E1_dialogsum_prefix_lr0.001_s44.jsonl](https://drive.google.com/file/d/10yeauB9k0Hb_78XoTsen3eVbxUAq12wG/view) |
| E1_dialogsum_prefix_lr0.003_s43 | V2P3 | 0.003 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 20.26 | [E1_dialogsum_prefix_lr0.003_s43.jsonl](https://drive.google.com/file/d/1So2N-7D1CZedJ9tZsaEaAqKItDnUWoKG/view) |
| E1_dialogsum_prefix_lr0.003_s44 | V2P3 | 0.003 | 44 | NVIDIA GeForce RTX 4090 | ok | rougeL 23.34 | [E1_dialogsum_prefix_lr0.003_s44.jsonl](https://drive.google.com/file/d/14Vqz6mK9L4eN9_IZNQfaeM_K0ukrWgb_/view) |
| E1_dialogsum_prefix_lr0.01_s42 | H5 | 0.01 | 42 | Tesla T4 | guard_failed | the loss did not go down (start 1.9841, end 3.0027) |  |
| E1_dialogsum_prompt_lr0.003_s43 | V2D1 | 0.003 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 14.74 | [E1_dialogsum_prompt_lr0.003_s43.jsonl](https://drive.google.com/file/d/1WmJulqJuotQWChM_djsqy0jjdW6oDfVP/view) |
| E1_dialogsum_prompt_lr0.003_s44 | V2D2 | 0.003 | 44 | NVIDIA L40S | ok | rougeL 15.52 | [E1_dialogsum_prompt_lr0.003_s44.jsonl](https://drive.google.com/file/d/1ZIocbrSwm0a_9jvGwuy4cquMAeDmRmQQ/view) |
| E1_dialogsum_qlora_lr0.001_s43 | V2D1 | 0.001 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 38.99 | [E1_dialogsum_qlora_lr0.001_s43.jsonl](https://drive.google.com/file/d/17diHmh3a0rqVPgLqBDTVAEnl9bM_Tog-/view) |
| E1_dialogsum_qlora_lr0.001_s44 | V2D2 | 0.001 | 44 | NVIDIA L40S | ok | rougeL 38.39 | [E1_dialogsum_qlora_lr0.001_s44.jsonl](https://drive.google.com/file/d/1nhDYIY9Z3gvBYsZtPk1Y7OLn4LMKSYwz/view) |
| E1_dialogsum_simplexlora_lr0.002_s43 | V2D1 | 0.002 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 39.38 | [E1_dialogsum_simplexlora_lr0.002_s43.jsonl](https://drive.google.com/file/d/11bflHcYolt3Va9AhnURgBkPvOEJ6lLC7/view) |
| E1_dialogsum_simplexlora_lr0.002_s44 | V2D2 | 0.002 | 44 | NVIDIA L40S | ok | rougeL 38.92 | [E1_dialogsum_simplexlora_lr0.002_s44.jsonl](https://drive.google.com/file/d/16jTD71yjndBrjADWOj6YCWwNqd9OCtGH/view) |
| E1_dolly_prefix_lr0.001_s42 | V2P1 | 0.001 | 42 | NVIDIA GeForce RTX 4090 | ok | token_f1 18.16 | [E1_dolly_prefix_lr0.001_s42.jsonl](https://drive.google.com/file/d/1R9k1PlW6wTE2imd_QZl4U2OFDYmXU7pg/view) |
| E1_dolly_prefix_lr0.001_s43 | V2P1 | 0.001 | 43 | NVIDIA GeForce RTX 4090 | ok | token_f1 19.60 | [E1_dolly_prefix_lr0.001_s43.jsonl](https://drive.google.com/file/d/1OZXn_0RLCnn_LgbMBCh83OqeI15KNtMM/view) |
| E1_dolly_prefix_lr0.001_s44 | V2P1 | 0.001 | 44 | NVIDIA GeForce RTX 4090 | ok | token_f1 18.22 | [E1_dolly_prefix_lr0.001_s44.jsonl](https://drive.google.com/file/d/1K0dow-dXB744TS--pOEKTUr-mjc0_xHE/view) |
| E1_dolly_prefix_lr0.01_s42 | H4 | 0.01 | 42 | NVIDIA GeForce RTX 4090 | guard_failed | the loss did not go down (start 2.2120, end 6.1126) |  |
| E1_dolly_prefix_lr0.01_s43 | H4 | 0.01 | 43 | NVIDIA GeForce RTX 4090 | guard_failed | the loss did not go down (start 2.1350, end 2.1919) |  |
| E1_dolly_prefix_lr0.01_s44 | H4 | 0.01 | 44 | NVIDIA GeForce RTX 4090 | guard_failed | the loss did not go down (start 1.9172, end 3.8667) |  |
| E1_phrasebank_prefix_lr0.001_s43 | V2P1 | 0.001 | 43 | NVIDIA GeForce RTX 4090 | ok | macro_f1 72.66 | [E1_phrasebank_prefix_lr0.001_s43.jsonl](https://drive.google.com/file/d/1lkIDOrxdT0WDqzpbNBzvGfuIet2M2L4N/view) |
| E1_phrasebank_prefix_lr0.001_s44 | V2P1 | 0.001 | 44 | NVIDIA GeForce RTX 4090 | ok | macro_f1 73.74 | [E1_phrasebank_prefix_lr0.001_s44.jsonl](https://drive.google.com/file/d/1gAptl42HVf-evi85VtPccHJcjgfsh9-5/view) |
| E1_phrasebank_prefix_lr0.01_s43 | H3 | 0.01 | 43 | NVIDIA GeForce RTX 4090 | ok | macro_f1 71.08 | [E1_phrasebank_prefix_lr0.01_s43.jsonl](https://drive.google.com/file/d/12rvAG86XF33yk3h3fPF8L91hyQ7qTM7P/view) |
| E1_phrasebank_prefix_lr0.01_s44 | H3 | 0.01 | 44 | NVIDIA GeForce RTX 4090 | ok | macro_f1 59.22 | [E1_phrasebank_prefix_lr0.01_s44.jsonl](https://drive.google.com/file/d/1qxSTBBwQVUrq0Ak-dG2ZL_WV_rY_Idy5/view) |

### Slot counts (scheduled = executed)

| plan | scheduled | executed | ok | not runnable |
|---|---|---|---|---|
| H1 | 43 | 43 | 42 | 0 |
| H2 | 3 | 3 | 3 | 0 |
| H3 | 28 | 28 | 28 | 0 |
| H4 | 43 | 43 | 43 | 0 |
| H5 | 10 | 10 | 10 | 0 |
| H6 | 10 | 10 | 10 | 0 |
| H7 | 9 | 9 | 9 | 0 |
| H8 | 30 | 30 | 30 | 0 |
| H9a | 10 | 5 | 5 | 0 |
| H9b | 12 | 12 | 12 | 0 |
| H9c | 9 | 9 | 9 | 0 |
| H9d | 63 | 63 | 63 | 0 |
| H9e | 37 | 37 | 37 | 0 |

## 2. Scores recomputed from the saved prediction files

Every ok training run with a test score: **289 runs; MATCH: 289**. Full table: `recompute.csv`.
Classification: Macro-F1 from the answers with the project's label mapping. Extraction: token F1. Summaries and molecules: ROUGE-L (best over references).

| run_id | metric | logged | recomputed | diff |
|---|---|---|---|---|
| SMOKE_phrasebank_zero_shot_ep8_le16_lt64_s42 | macro_f1 | 44.4444 | 44.4444 | 0.0 |
| SMOKE_phrasebank_full_ft_ep8_le16_lt64_lr0.0001_s42 | macro_f1 | 20.2899 | 20.2899 | 0.0 |
| SMOKE_phrasebank_lora_ep8_le16_lt64_lr0.001_s42 | macro_f1 | 20.2899 | 20.2899 | 0.0 |
| SMOKE_phrasebank_dora_ep8_le16_lt64_lr0.001_s42 | macro_f1 | 20.2899 | 20.2899 | 0.0 |
| SMOKE_phrasebank_qlora_ep8_le16_lt64_lr0.001_s42 | macro_f1 | 20.2899 | 20.2899 | 0.0 |
| SMOKE_phrasebank_simplexlora_ep8_le16_lt64_lr0.001_s42 | macro_f1 | 20.2899 | 20.2899 | 0.0 |
| SMOKE_phrasebank_prefix_ep8_le16_lt64_lr0.003_s42 | macro_f1 | 34.5455 | 34.5455 | 0.0 |
| SMOKE_phrasebank_prompt_ep8_le16_lt64_lr0.01_s42 | macro_f1 | 38.5281 | 38.5281 | 0.0 |
| SMOKE_phrasebank_ptuning_ep8_le16_lt64_lr0.01_s42 | macro_f1 | 34.5455 | 34.5455 | 0.0 |
| SMOKE_phrasebank_adapter_ep8_le16_lt64_lr0.0005_s42 | macro_f1 | 42.2222 | 42.2222 | 0.0 |
| SMOKE_phrasebank_ia3_ep8_le16_lt64_lr0.003_s42 | macro_f1 | 20.2899 | 20.2899 | 0.0 |
| SMOKE_phrasebank_lora_prefix_ep8_le16_lt64_lr0.001_s42 | macro_f1 | 28.4600 | 28.4600 | 0.0 |
| SMOKE_phrasebank_lora_adapter_ep8_le16_lt64_lr0.001_s42 | macro_f1 | 40.7407 | 40.7407 | 0.0 |
| SMOKE_phrasebank_lora_ah_ep8_le16_lt64_lr0.001_s42 | macro_f1 | 20.2899 | 20.2899 | 0.0 |
| SMOKE_phrasebank_prefix_ah_ep8_le16_lt64_lr0.003_s42 | macro_f1 | 20.2899 | 20.2899 | 0.0 |
| SMOKE_dolly_lora_ep4_le16_lt64_lr0.001_s42 | token_f1 | 25.1335 | 25.1335 | 0.0 |
| SMOKE_dialogsum_lora_ep4_le16_lt64_lr0.001_s42 | rougeL | 18.8695 | 18.8695 | 0.0 |
| SMOKE_chebi_lora_ep4_le16_lt64_lr0.001_s42 | rougeL | 4.6713 | 4.6713 | 0.0 |
| E1_phrasebank_zero_shot_s42 | macro_f1 | 31.7686 | 31.7686 | 0.0 |
| E1_phrasebank_full_ft_lr5e-05_s42 | macro_f1 | 81.0380 | 81.0380 | 0.0 |
| E1_phrasebank_full_ft_lr0.0001_s42 | macro_f1 | 81.4664 | 81.4664 | 0.0 |
| E1_phrasebank_full_ft_lr0.0003_s42 | macro_f1 | 83.6160 | 83.6160 | 0.0 |
| E1_phrasebank_lora_lr0.0003_s42 | macro_f1 | 77.6609 | 77.6609 | 0.0 |
| E1_phrasebank_lora_lr0.001_s42 | macro_f1 | 81.7154 | 81.7154 | 0.0 |
| E1_phrasebank_lora_lr0.002_s42 | macro_f1 | 78.3628 | 78.3628 | 0.0 |
| E1_phrasebank_dora_lr0.0003_s42 | macro_f1 | 77.8774 | 77.8774 | 0.0 |
| E1_phrasebank_dora_lr0.001_s42 | macro_f1 | 82.1506 | 82.1506 | 0.0 |
| E1_phrasebank_dora_lr0.002_s42 | macro_f1 | 80.0481 | 80.0481 | 0.0 |
| E1_phrasebank_qlora_lr0.0003_s42 | macro_f1 | 77.3382 | 77.3382 | 0.0 |
| E1_phrasebank_qlora_lr0.001_s42 | macro_f1 | 81.1346 | 81.1346 | 0.0 |
| E1_phrasebank_qlora_lr0.002_s42 | macro_f1 | 80.0191 | 80.0191 | 0.0 |
| E1_phrasebank_simplexlora_lr0.0003_s42 | macro_f1 | 77.0349 | 77.0349 | 0.0 |
| E1_phrasebank_simplexlora_lr0.001_s42 | macro_f1 | 81.7115 | 81.7115 | 0.0 |
| E1_phrasebank_simplexlora_lr0.002_s42 | macro_f1 | 83.2044 | 83.2044 | 0.0 |
| E1_phrasebank_prefix_lr0.001_s42 | macro_f1 | 58.5999 | 58.5999 | 0.0 |
| E1_phrasebank_prefix_lr0.003_s42 | macro_f1 | 71.9630 | 71.9630 | 0.0 |
| E1_phrasebank_prompt_lr0.003_s42 | macro_f1 | 61.2757 | 61.2757 | 0.0 |
| E1_phrasebank_prompt_lr0.01_s42 | macro_f1 | 59.2186 | 59.2186 | 0.0 |
| E1_phrasebank_prompt_lr0.03_s42 | macro_f1 | 44.1333 | 44.1333 | 0.0 |
| E1_phrasebank_ptuning_lr0.003_s42 | macro_f1 | 70.5241 | 70.5241 | 0.0 |
| E1_phrasebank_ptuning_lr0.01_s42 | macro_f1 | 75.4781 | 75.4781 | 0.0 |
| E1_phrasebank_ptuning_lr0.03_s42 | macro_f1 | 74.6432 | 74.6432 | 0.0 |
| E1_phrasebank_adapter_lr0.0001_s42 | macro_f1 | 79.2389 | 79.2389 | 0.0 |
| E1_phrasebank_adapter_lr0.0005_s42 | macro_f1 | 83.4285 | 83.4285 | 0.0 |
| E1_phrasebank_adapter_lr0.001_s42 | macro_f1 | 84.2863 | 84.2863 | 0.0 |
| E1_phrasebank_ia3_lr0.001_s42 | macro_f1 | 73.1316 | 73.1316 | 0.0 |
| E1_phrasebank_ia3_lr0.003_s42 | macro_f1 | 75.6050 | 75.6050 | 0.0 |
| E1_phrasebank_ia3_lr0.01_s42 | macro_f1 | 81.0820 | 81.0820 | 0.0 |
| E1_phrasebank_lora_prefix_lr0.0003_s42 | macro_f1 | 73.2659 | 73.2659 | 0.0 |
| E1_phrasebank_lora_prefix_lr0.001_s42 | macro_f1 | 71.9894 | 71.9894 | 0.0 |
| E1_phrasebank_lora_prefix_lr0.002_s42 | macro_f1 | 42.3367 | 42.3367 | 0.0 |
| E1_phrasebank_lora_adapter_lr0.0003_s42 | macro_f1 | 82.6461 | 82.6461 | 0.0 |
| E1_phrasebank_lora_adapter_lr0.001_s42 | macro_f1 | 79.4326 | 79.4326 | 0.0 |
| E1_phrasebank_lora_adapter_lr0.002_s42 | macro_f1 | 82.9228 | 82.9228 | 0.0 |
| E1_phrasebank_lora_ah_lr0.0003_s42 | macro_f1 | 76.7312 | 76.7312 | 0.0 |
| E1_phrasebank_lora_ah_lr0.001_s42 | macro_f1 | 81.8560 | 81.8560 | 0.0 |
| E1_phrasebank_lora_ah_lr0.002_s42 | macro_f1 | 83.1805 | 83.1805 | 0.0 |
| E1_phrasebank_prefix_ah_lr0.001_s42 | macro_f1 | 69.0630 | 69.0630 | 0.0 |
| E1_phrasebank_prefix_ah_lr0.003_s42 | macro_f1 | 33.6538 | 33.6538 | 0.0 |
| E1_phrasebank_prefix_ah_lr0.01_s42 | macro_f1 | 24.8383 | 24.8383 | 0.0 |
| E1_chebi_zero_shot_s42 | rougeL | 1.5314 | 1.5314 | -2.220446 |
| PILOT_chebi_full_ft_ep1_lr0.0003_s42 | rougeL | 36.5920 | 36.5920 | 0.0 |
| PILOT_chebi_lora_ep1_lr0.001_s42 | rougeL | 10.6106 | 10.6106 | 1.7763568 |
| E1_chebi_full_ft_lr0.0003_s42 | rougeL | 40.4801 | 40.4801 | 0.0 |
| E1_chebi_lora_lr0.001_s42 | rougeL | 26.0911 | 26.0911 | 3.5527136 |
| E1_chebi_dora_lr0.001_s42 | rougeL | 28.8435 | 28.8435 | 3.5527136 |
| E1_chebi_qlora_lr0.001_s42 | rougeL | 28.7444 | 28.7444 | 0.0 |
| E1_chebi_prompt_lr0.003_s42 | rougeL | 0.8781 | 0.8781 | -2.220446 |
| E1_chebi_adapter_lr0.0005_s42 | rougeL | 32.9725 | 32.9725 | 0.0 |
| E1_chebi_ia3_lr0.01_s42 | rougeL | 30.2601 | 30.2601 | -3.552713 |
| E1_chebi_simplexlora_lr0.002_s42 | rougeL | 28.3787 | 28.3787 | 0.0 |
| E1_dialogsum_zero_shot_s42 | rougeL | 14.8380 | 14.8380 | 0.0 |
| E1_dialogsum_full_ft_lr0.0003_s42 | rougeL | 41.0102 | 41.0102 | 0.0 |
| E1_dialogsum_lora_lr0.001_s42 | rougeL | 38.8156 | 38.8156 | 0.0 |
| E1_dialogsum_dora_lr0.001_s42 | rougeL | 38.8359 | 38.8359 | 0.0 |
| E1_dialogsum_qlora_lr0.001_s42 | rougeL | 38.8249 | 38.8249 | 0.0 |
| E1_dolly_zero_shot_s42 | token_f1 | 25.2151 | 25.2151 | 0.0 |
| E1_dolly_full_ft_lr0.0003_s44 | token_f1 | 47.0898 | 47.0898 | 0.0 |
| E1_dolly_lora_lr0.001_s44 | token_f1 | 42.7858 | 42.7858 | 0.0 |
| E1_dolly_full_ft_lr0.0003_s42 | token_f1 | 45.5586 | 45.5586 | 0.0 |
| E1_dolly_lora_lr0.001_s42 | token_f1 | 43.0927 | 43.0927 | 0.0 |
| E1_dolly_full_ft_lr0.0003_s43 | token_f1 | 44.7480 | 44.7480 | 0.0 |
| E1_dolly_lora_lr0.001_s43 | token_f1 | 43.0210 | 43.0210 | 0.0 |
| E1_dialogsum_prompt_lr0.003_s42 | rougeL | 14.7198 | 14.7198 | 0.0 |
| E1_phrasebank_full_ft_lr0.0003_s43 | macro_f1 | 83.6032 | 83.6032 | 0.0 |
| E1_phrasebank_full_ft_lr0.0003_s44 | macro_f1 | 82.3831 | 82.3831 | 0.0 |
| E1_dolly_dora_lr0.001_s44 | token_f1 | 42.6554 | 42.6554 | 0.0 |
| E1_dolly_dora_lr0.001_s42 | token_f1 | 44.8234 | 44.8234 | 0.0 |
| E1_dolly_qlora_lr0.001_s42 | token_f1 | 41.3724 | 41.3724 | 0.0 |
| E1_dolly_dora_lr0.001_s43 | token_f1 | 42.0164 | 42.0164 | 0.0 |
| E1_phrasebank_lora_lr0.001_s43 | macro_f1 | 82.7660 | 82.7660 | 0.0 |
| E1_phrasebank_lora_lr0.001_s44 | macro_f1 | 80.6125 | 80.6125 | 0.0 |
| E1_dolly_qlora_lr0.001_s44 | token_f1 | 42.2689 | 42.2689 | 0.0 |
| E1_dolly_simplexlora_lr0.002_s44 | token_f1 | 44.7487 | 44.7487 | 0.0 |
| E1_dolly_simplexlora_lr0.002_s42 | token_f1 | 42.5774 | 42.5774 | 0.0 |
| E1_dolly_qlora_lr0.001_s43 | token_f1 | 41.8379 | 41.8379 | 0.0 |
| E1_phrasebank_dora_lr0.001_s43 | macro_f1 | 82.5160 | 82.5160 | 0.0 |
| E1_dolly_prompt_lr0.003_s44 | token_f1 | 21.4331 | 21.4331 | 0.0 |
| E1_dolly_prompt_lr0.003_s42 | token_f1 | 21.0006 | 21.0006 | 0.0 |
| E1_dolly_ptuning_lr0.03_s42 | token_f1 | 36.3747 | 36.3747 | 0.0 |
| E1_dolly_simplexlora_lr0.002_s43 | token_f1 | 46.3581 | 46.3581 | 0.0 |
| E1_phrasebank_dora_lr0.001_s44 | macro_f1 | 80.1548 | 80.1548 | 0.0 |
| E1_phrasebank_qlora_lr0.001_s43 | macro_f1 | 81.8274 | 81.8274 | 0.0 |
| E1_dolly_adapter_lr0.0005_s42 | token_f1 | 40.3959 | 40.3959 | 0.0 |
| E1_dolly_ptuning_lr0.03_s44 | token_f1 | 39.4947 | 39.4947 | 0.0 |
| E1_dolly_adapter_lr0.0005_s44 | token_f1 | 44.2396 | 44.2396 | 0.0 |
| E1_dolly_prompt_lr0.003_s43 | token_f1 | 21.4714 | 21.4714 | 0.0 |
| E1_dolly_ptuning_lr0.03_s43 | token_f1 | 38.7837 | 38.7837 | 0.0 |
| E1_phrasebank_qlora_lr0.001_s44 | macro_f1 | 79.7183 | 79.7183 | 0.0 |
| E1_dolly_ia3_lr0.01_s42 | token_f1 | 43.2691 | 43.2691 | 0.0 |
| E1_dolly_lora_prefix_lr0.001_s42 | token_f1 | 17.4685 | 17.4685 | 0.0 |
| E1_dolly_ia3_lr0.01_s44 | token_f1 | 42.7211 | 42.7211 | 0.0 |
| E1_dolly_adapter_lr0.0005_s43 | token_f1 | 45.1642 | 45.1642 | 0.0 |
| E1_dolly_ia3_lr0.01_s43 | token_f1 | 41.8787 | 41.8787 | 0.0 |
| E1_phrasebank_simplexlora_lr0.002_s43 | macro_f1 | 81.8165 | 81.8165 | 0.0 |
| E1_phrasebank_simplexlora_lr0.002_s44 | macro_f1 | 82.2800 | 82.2800 | 0.0 |
| E1_phrasebank_prefix_lr0.01_s43 | macro_f1 | 71.0799 | 71.0799 | 0.0 |
| E1_phrasebank_prefix_lr0.01_s44 | macro_f1 | 59.2215 | 59.2215 | 0.0 |
| E1_phrasebank_prompt_lr0.003_s43 | macro_f1 | 60.8575 | 60.8575 | 0.0 |
| E1_phrasebank_prompt_lr0.003_s44 | macro_f1 | 61.1549 | 61.1549 | 0.0 |
| E1_dolly_lora_prefix_lr0.001_s44 | token_f1 | 18.1563 | 18.1563 | 0.0 |
| E1_dolly_lora_adapter_lr0.001_s44 | token_f1 | 48.3692 | 48.3692 | 0.0 |
| E1_dolly_lora_ah_lr0.002_s44 | token_f1 | 40.4524 | 40.4524 | 0.0 |
| E1_dolly_lora_adapter_lr0.001_s42 | token_f1 | 46.9137 | 46.9137 | 0.0 |
| E1_dolly_lora_ah_lr0.002_s42 | token_f1 | 42.0213 | 42.0213 | 0.0 |
| E1_dolly_prefix_ah_lr0.001_s42 | token_f1 | 18.3072 | 18.3072 | 0.0 |
| E1_dolly_lora_prefix_lr0.001_s43 | token_f1 | 19.9763 | 19.9763 | 0.0 |
| E1_dolly_lora_adapter_lr0.001_s43 | token_f1 | 44.9880 | 44.9880 | 0.0 |
| E1_phrasebank_ptuning_lr0.03_s43 | macro_f1 | 77.8310 | 77.8310 | 0.0 |
| E1_phrasebank_ptuning_lr0.03_s44 | macro_f1 | 75.2534 | 75.2534 | 0.0 |
| E1_phrasebank_adapter_lr0.0005_s43 | macro_f1 | 83.4033 | 83.4033 | 0.0 |
| E1_dolly_prefix_ah_lr0.001_s44 | token_f1 | 19.7596 | 19.7596 | 0.0 |
| E1_dolly_lora_ah_lr0.002_s43 | token_f1 | 43.4981 | 43.4981 | 0.0 |
| E1_dolly_prefix_ah_lr0.001_s43 | token_f1 | 17.2197 | 17.2197 | 0.0 |
| E1_dialogsum_simplexlora_lr0.002_s42 | rougeL | 38.9888 | 38.9888 | 0.0 |
| E1_phrasebank_adapter_lr0.0005_s44 | macro_f1 | 82.4925 | 82.4925 | 0.0 |
| E1_phrasebank_ia3_lr0.01_s43 | macro_f1 | 81.7645 | 81.7645 | 0.0 |
| E1_phrasebank_ia3_lr0.01_s44 | macro_f1 | 81.1518 | 81.1518 | 0.0 |
| E1_phrasebank_lora_prefix_lr0.001_s43 | macro_f1 | 73.7185 | 73.7185 | 0.0 |
| E1_phrasebank_lora_prefix_lr0.001_s44 | macro_f1 | 73.3995 | 73.3995 | 0.0 |
| E1_phrasebank_lora_adapter_lr0.001_s43 | macro_f1 | 82.8636 | 82.8636 | 0.0 |
| E1_dialogsum_ia3_lr0.01_s42 | rougeL | 38.2393 | 38.2393 | 0.0 |
| E1_phrasebank_lora_adapter_lr0.001_s44 | macro_f1 | 83.5573 | 83.5573 | 0.0 |
| E1_phrasebank_lora_ah_lr0.002_s43 | macro_f1 | 82.2812 | 82.2812 | 0.0 |
| E1_dialogsum_adapter_lr0.0005_s42 | rougeL | 39.4622 | 39.4622 | 0.0 |
| E1_phrasebank_lora_ah_lr0.002_s44 | macro_f1 | 83.4899 | 83.4899 | 0.0 |
| E1_phrasebank_prefix_ah_lr0.001_s43 | macro_f1 | 71.2754 | 71.2754 | 0.0 |
| E1_phrasebank_prefix_ah_lr0.001_s44 | macro_f1 | 71.4180 | 71.4180 | 0.0 |
| E1_dolly_prefix_lr0.001_s42 | token_f1 | 18.1628 | 18.1628 | 0.0 |
| E1_dolly_prefix_lr0.003_s42 | token_f1 | 17.2632 | 17.2632 | 0.0 |
| E1_dialogsum_prefix_lr0.001_s42 | rougeL | 21.2404 | 21.2404 | 0.0 |
| E1_dialogsum_full_ft_lr0.0003_s44 | rougeL | 40.4733 | 40.4733 | 0.0 |
| E1_dialogsum_prefix_lr0.003_s42 | rougeL | 21.1677 | 21.1677 | 0.0 |
| E1_chebi_prefix_lr0.003_s42 | rougeL | 16.8878 | 16.8878 | -3.552713 |
| E1_chebi_prefix_lr0.001_s42 | rougeL | 10.9028 | 10.9028 | 0.0 |
| E1_phrasebank_prefix_lr0.001_s43 | macro_f1 | 72.6579 | 72.6579 | 0.0 |
| E1_dialogsum_lora_lr0.001_s44 | rougeL | 38.7802 | 38.7802 | 0.0 |
| E1_phrasebank_prefix_lr0.003_s43 | macro_f1 | 73.7904 | 73.7904 | 0.0 |
| E1_phrasebank_prefix_lr0.003_s44 | macro_f1 | 74.4982 | 74.4982 | 0.0 |
| E1_phrasebank_prefix_lr0.001_s44 | macro_f1 | 73.7391 | 73.7391 | 0.0 |
| E1_dialogsum_dora_lr0.001_s44 | rougeL | 38.7439 | 38.7439 | 0.0 |
| E1_dolly_prefix_lr0.003_s43 | token_f1 | 17.9204 | 17.9204 | 0.0 |
| E1_dolly_prefix_lr0.001_s43 | token_f1 | 19.6036 | 19.6036 | 0.0 |
| E1_dolly_prefix_lr0.001_s44 | token_f1 | 18.2201 | 18.2201 | 0.0 |
| E1_dialogsum_qlora_lr0.001_s44 | rougeL | 38.3935 | 38.3935 | 0.0 |
| E1_dolly_prefix_lr0.003_s44 | token_f1 | 17.9012 | 17.9012 | 0.0 |
| E1_dialogsum_prefix_lr0.001_s43 | rougeL | 22.9758 | 22.9758 | 0.0 |
| E1_dialogsum_simplexlora_lr0.002_s44 | rougeL | 38.9217 | 38.9217 | 0.0 |
| E1_dialogsum_prefix_lr0.003_s43 | rougeL | 20.2612 | 20.2612 | 0.0 |
| E1_dialogsum_prefix_lr0.001_s44 | rougeL | 23.2421 | 23.2421 | 0.0 |
| E1_dialogsum_adapter_lr0.0005_s44 | rougeL | 39.7910 | 39.7910 | 0.0 |
| E1_dialogsum_full_ft_lr0.0003_s43 | rougeL | 41.1505 | 41.1505 | 0.0 |
| E1_dialogsum_prefix_lr0.003_s44 | rougeL | 23.3448 | 23.3448 | 0.0 |
| E1_dialogsum_ia3_lr0.01_s44 | rougeL | 38.0334 | 38.0334 | 0.0 |
| E1_dialogsum_lora_lr0.001_s43 | rougeL | 38.5398 | 38.5398 | 0.0 |
| E1_dialogsum_prompt_lr0.003_s44 | rougeL | 15.5228 | 15.5228 | 0.0 |
| E1_dialogsum_dora_lr0.001_s43 | rougeL | 38.2833 | 38.2833 | 0.0 |
| E1_dialogsum_qlora_lr0.001_s43 | rougeL | 38.9935 | 38.9935 | 0.0 |
| E1_dialogsum_simplexlora_lr0.002_s43 | rougeL | 39.3769 | 39.3769 | 0.0 |
| E1_dialogsum_adapter_lr0.0005_s43 | rougeL | 39.4204 | 39.4204 | 0.0 |
| E1_dialogsum_ia3_lr0.01_s43 | rougeL | 38.5724 | 38.5724 | 0.0 |
| E1_dialogsum_prompt_lr0.003_s43 | rougeL | 14.7416 | 14.7416 | 0.0 |
| E5_phrasebank_full_ft_min200_n32_lr0.0003_s42 | macro_f1 | 72.2547 | 72.2547 | 0.0 |
| E5_phrasebank_full_ft_min200_n32_lr0.0003_s43 | macro_f1 | 72.0456 | 72.0456 | 0.0 |
| E5_phrasebank_lora_min200_n32_lr0.001_s42 | macro_f1 | 71.1265 | 71.1265 | 0.0 |
| E5_phrasebank_lora_min200_n32_lr0.001_s44 | macro_f1 | 73.2178 | 73.2178 | 0.0 |
| E5_phrasebank_prefix_min200_n32_lr0.003_s43 | macro_f1 | 38.5112 | 38.5112 | 0.0 |
| E5_phrasebank_prompt_min200_n32_lr0.003_s42 | macro_f1 | 32.2590 | 32.2590 | 0.0 |
| E2_phrasebank_lora_r1_lr0.001_s42 | macro_f1 | 76.7802 | 76.7802 | 0.0 |
| E5_phrasebank_full_ft_min200_n32_lr0.0003_s44 | macro_f1 | 69.2844 | 69.2844 | 0.0 |
| E5_phrasebank_lora_min200_n32_lr0.001_s43 | macro_f1 | 72.0290 | 72.0290 | 0.0 |
| E5_phrasebank_prefix_min200_n32_lr0.003_s42 | macro_f1 | 54.2462 | 54.2462 | 0.0 |
| E5_phrasebank_prefix_min200_n32_lr0.003_s44 | macro_f1 | 70.5508 | 70.5508 | 0.0 |
| E5_phrasebank_prompt_min200_n32_lr0.003_s43 | macro_f1 | 32.2590 | 32.2590 | 0.0 |
| E5_phrasebank_adapter_min200_n32_lr0.0005_s42 | macro_f1 | 71.3213 | 71.3213 | 0.0 |
| E5_phrasebank_adapter_min200_n32_lr0.0005_s44 | macro_f1 | 69.4716 | 69.4716 | 0.0 |
| E5_phrasebank_ia3_min200_n32_lr0.01_s43 | macro_f1 | 72.8588 | 72.8588 | 0.0 |
| E5_phrasebank_simplexlora_min200_n32_lr0.002_s42 | macro_f1 | 67.9929 | 67.9929 | 0.0 |
| E5_phrasebank_simplexlora_min200_n32_lr0.002_s44 | macro_f1 | 73.0367 | 73.0367 | 0.0 |
| E5_phrasebank_full_ft_min200_n128_lr0.0003_s43 | macro_f1 | 74.4421 | 74.4421 | 0.0 |
| E5_phrasebank_lora_min200_n128_lr0.001_s42 | macro_f1 | 74.0047 | 74.0047 | 0.0 |
| E5_phrasebank_lora_min200_n128_lr0.001_s44 | macro_f1 | 73.2176 | 73.2176 | 0.0 |
| E5_phrasebank_prompt_min200_n32_lr0.003_s44 | macro_f1 | 32.2590 | 32.2590 | 0.0 |
| E5_phrasebank_adapter_min200_n32_lr0.0005_s43 | macro_f1 | 72.4428 | 72.4428 | 0.0 |
| E5_phrasebank_ia3_min200_n32_lr0.01_s42 | macro_f1 | 69.3208 | 69.3208 | 0.0 |
| E5_phrasebank_ia3_min200_n32_lr0.01_s44 | macro_f1 | 72.4789 | 72.4789 | 0.0 |
| E5_phrasebank_simplexlora_min200_n32_lr0.002_s43 | macro_f1 | 73.0636 | 73.0636 | 0.0 |
| E1_chebi_full_ft_lr0.0003_s44 | rougeL | 39.6402 | 39.6402 | 7.1054273 |
| E2_phrasebank_lora_r4_lr0.001_s42 | macro_f1 | 79.6161 | 79.6161 | 0.0 |
| E5_phrasebank_prefix_min200_n128_lr0.003_s43 | macro_f1 | 71.3829 | 71.3829 | 0.0 |
| E5_phrasebank_prompt_min200_n128_lr0.003_s42 | macro_f1 | 32.2590 | 32.2590 | 0.0 |
| E5_phrasebank_prompt_min200_n128_lr0.003_s44 | macro_f1 | 32.2590 | 32.2590 | 0.0 |
| E5_phrasebank_adapter_min200_n128_lr0.0005_s43 | macro_f1 | 72.7323 | 72.7323 | 0.0 |
| E5_phrasebank_ia3_min200_n128_lr0.01_s42 | macro_f1 | 74.6039 | 74.6039 | 0.0 |
| E5_phrasebank_ia3_min200_n128_lr0.01_s44 | macro_f1 | 74.2632 | 74.2632 | 0.0 |
| E5_phrasebank_simplexlora_min200_n128_lr0.002_s43 | macro_f1 | 73.6023 | 73.6023 | 0.0 |
| E5_phrasebank_full_ft_min200_n512_lr0.0003_s42 | macro_f1 | 78.8868 | 78.8868 | 0.0 |
| E5_phrasebank_full_ft_min200_n512_lr0.0003_s44 | macro_f1 | 77.2536 | 77.2536 | 0.0 |
| E5_phrasebank_lora_min200_n512_lr0.001_s43 | macro_f1 | 75.0216 | 75.0216 | 0.0 |
| E5_phrasebank_prefix_min200_n512_lr0.003_s42 | macro_f1 | 38.4831 | 38.4831 | 0.0 |
| E5_phrasebank_prefix_min200_n512_lr0.003_s44 | macro_f1 | 31.5599 | 31.5599 | 0.0 |
| E5_phrasebank_prompt_min200_n512_lr0.003_s43 | macro_f1 | 32.2590 | 32.2590 | 0.0 |
| E5_phrasebank_adapter_min200_n512_lr0.0005_s42 | macro_f1 | 76.4910 | 76.4910 | 0.0 |
| E5_phrasebank_adapter_min200_n512_lr0.0005_s44 | macro_f1 | 76.1741 | 76.1741 | 0.0 |
| E5_phrasebank_full_ft_min200_n128_lr0.0003_s42 | macro_f1 | 77.2799 | 77.2799 | 0.0 |
| E5_phrasebank_full_ft_min200_n128_lr0.0003_s44 | macro_f1 | 75.3462 | 75.3462 | 0.0 |
| E5_phrasebank_lora_min200_n128_lr0.001_s43 | macro_f1 | 72.4820 | 72.4820 | 0.0 |
| E1_chebi_lora_lr0.001_s44 | rougeL | 19.5212 | 19.5212 | 3.5527136 |
| E2_phrasebank_lora_r16_lr0.001_s42 | macro_f1 | 79.7663 | 79.7663 | 0.0 |
| E2_phrasebank_lora_r64_lr0.001_s42 | macro_f1 | 78.2140 | 78.2140 | 0.0 |
| E5_phrasebank_ia3_min200_n512_lr0.01_s43 | macro_f1 | 73.5094 | 73.5094 | 0.0 |
| E5_phrasebank_simplexlora_min200_n512_lr0.002_s42 | macro_f1 | 77.1070 | 77.1070 | 0.0 |
| E5_phrasebank_simplexlora_min200_n512_lr0.002_s44 | macro_f1 | 75.9121 | 75.9121 | 0.0 |
| E1_chebi_full_ft_lr0.0003_s43 | rougeL | 39.8620 | 39.8620 | 0.0 |
| E5_phrasebank_prefix_min200_n128_lr0.003_s42 | macro_f1 | 69.9784 | 69.9784 | 0.0 |
| E5_phrasebank_prefix_min200_n128_lr0.003_s44 | macro_f1 | 70.3544 | 70.3544 | 0.0 |
| E5_phrasebank_prompt_min200_n128_lr0.003_s43 | macro_f1 | 32.2590 | 32.2590 | 0.0 |
| E5_phrasebank_adapter_min200_n128_lr0.0005_s42 | macro_f1 | 75.3302 | 75.3302 | 0.0 |
| E5_phrasebank_adapter_min200_n128_lr0.0005_s44 | macro_f1 | 73.0124 | 73.0124 | 0.0 |
| E5_phrasebank_ia3_min200_n128_lr0.01_s43 | macro_f1 | 73.9066 | 73.9066 | 0.0 |
| E5_phrasebank_simplexlora_min200_n128_lr0.002_s42 | macro_f1 | 74.8957 | 74.8957 | 0.0 |
| E5_phrasebank_simplexlora_min200_n128_lr0.002_s44 | macro_f1 | 75.6976 | 75.6976 | 0.0 |
| E5_phrasebank_full_ft_min200_n512_lr0.0003_s43 | macro_f1 | 77.4375 | 77.4375 | 0.0 |
| E5_phrasebank_lora_min200_n512_lr0.001_s42 | macro_f1 | 74.3986 | 74.3986 | 0.0 |
| E5_phrasebank_lora_min200_n512_lr0.001_s44 | macro_f1 | 74.7391 | 74.7391 | 0.0 |
| E5_phrasebank_prefix_min200_n512_lr0.003_s43 | macro_f1 | 59.4738 | 59.4738 | 0.0 |
| E1_chebi_dora_lr0.001_s44 | rougeL | 14.8534 | 14.8534 | 1.7763568 |
| E2_chebi_lora_r4_lr0.001_s42 | rougeL | 7.6399 | 7.6399 | -1.776356 |
| E1_chebi_lora_lr0.001_s43 | rougeL | 17.8548 | 17.8548 | -3.552713 |
| E5_phrasebank_prompt_min200_n512_lr0.003_s42 | macro_f1 | 32.2590 | 32.2590 | 0.0 |
| E5_phrasebank_prompt_min200_n512_lr0.003_s44 | macro_f1 | 32.2590 | 32.2590 | 0.0 |
| E5_phrasebank_adapter_min200_n512_lr0.0005_s43 | macro_f1 | 77.2755 | 77.2755 | 0.0 |
| E5_phrasebank_ia3_min200_n512_lr0.01_s42 | macro_f1 | 74.6695 | 74.6695 | 0.0 |
| E5_phrasebank_ia3_min200_n512_lr0.01_s44 | macro_f1 | 74.8106 | 74.8106 | 0.0 |
| E5_phrasebank_simplexlora_min200_n512_lr0.002_s43 | macro_f1 | 76.1540 | 76.1540 | 0.0 |
| E2_chebi_lora_r16_lr0.001_s42 | rougeL | 30.2455 | 30.2455 | 0.0 |
| E1_chebi_dora_lr0.001_s43 | rougeL | 21.8682 | 21.8682 | 0.0 |
| E1_chebi_qlora_lr0.001_s44 | rougeL | 22.8241 | 22.8241 | -3.552713 |
| E1_chebi_qlora_lr0.001_s43 | rougeL | 31.6980 | 31.6980 | 0.0 |
| E1_chebi_simplexlora_lr0.002_s44 | rougeL | 32.1609 | 32.1609 | 0.0 |
| E1_chebi_adapter_lr0.0005_s44 | rougeL | 29.7920 | 29.7920 | 3.5527136 |
| E2_chebi_lora_r64_lr0.001_s42 | rougeL | 36.7057 | 36.7057 | 7.1054273 |
| E2_chebi_lora_r256_lr0.001_s42 | rougeL | 38.0592 | 38.0592 | 0.0 |
| E1_dialogsum_ptuning_lr0.03_s42 | rougeL | 36.3311 | 36.3311 | 0.0 |
| E2_chebi_lora_r8_tgtall_lr0.001_s42 | rougeL | 37.0275 | 37.0275 | 7.1054273 |
| E1_chebi_simplexlora_lr0.002_s43 | rougeL | 33.3363 | 33.3363 | 7.1054273 |
| E1_chebi_ia3_lr0.01_s44 | rougeL | 29.8931 | 29.8931 | 0.0 |
| E1_chebi_prompt_lr0.003_s44 | rougeL | 0.8864 | 0.8864 | 1.1102230 |
| E2_chebi_lora_r64_tgtall_lr0.001_s42 | rougeL | 38.7317 | 38.7317 | -7.105427 |
| E1_chebi_adapter_lr0.0005_s43 | rougeL | 36.3333 | 36.3333 | 0.0 |
| E1_chebi_prefix_lr0.003_s44 | rougeL | 13.0717 | 13.0717 | 1.7763568 |
| E3_phrasebank_qlora_r4_lr0.001_s42 | macro_f1 | 80.5413 | 80.5413 | 0.0 |
| E3_phrasebank_qlora_r16_lr0.001_s42 | macro_f1 | 79.7565 | 79.7565 | 0.0 |
| E4_phrasebank_prefix_vt5_lr0.003_s42 | macro_f1 | 72.7159 | 72.7159 | 0.0 |
| E4_phrasebank_prefix_vt50_lr0.003_s42 | macro_f1 | 63.7568 | 63.7568 | 0.0 |
| E1_chebi_ia3_lr0.01_s43 | rougeL | 30.0897 | 30.0897 | 3.5527136 |
| E4_phrasebank_prefix_vt100_lr0.003_s42 | macro_f1 | 41.1881 | 41.1881 | 0.0 |
| E4_phrasebank_prompt_vt5_lr0.003_s42 | macro_f1 | 33.1327 | 33.1327 | 0.0 |
| E1_chebi_prompt_lr0.003_s43 | rougeL | 0.8691 | 0.8691 | -2.220446 |
| E4_phrasebank_prompt_vt50_lr0.003_s42 | macro_f1 | 61.9294 | 61.9294 | 0.0 |
| E4_phrasebank_prompt_vt100_lr0.003_s42 | macro_f1 | 54.4469 | 54.4469 | 0.0 |
| E4_phrasebank_ptuning_vt5_lr0.03_s42 | macro_f1 | 75.8107 | 75.8107 | 0.0 |
| E4_phrasebank_ptuning_vt50_lr0.03_s42 | macro_f1 | 73.1410 | 73.1410 | 0.0 |
| E4_phrasebank_ptuning_vt100_lr0.03_s42 | macro_f1 | 75.5486 | 75.5486 | 0.0 |
| E1_chebi_prefix_lr0.003_s43 | rougeL | 13.1490 | 13.1490 | 1.7763568 |
| E1_dialogsum_prefix_ah_lr0.001_s42 | rougeL | 33.3435 | 33.3435 | 0.0 |
| E1_dialogsum_lora_ah_lr0.002_s42 | rougeL | 39.5802 | 39.5802 | 0.0 |
| E1_dialogsum_lora_adapter_lr0.001_s42 | rougeL | 40.0326 | 40.0326 | 0.0 |
| E1_dialogsum_lora_prefix_lr0.001_s42 | rougeL | 33.2399 | 33.2399 | 0.0 |

## 3. Reproducibility: the same run re-executed on RunPod

Same code, data, config and seed, re-run from scratch on a fresh pod (15 Dec). These re-executions were not merged into runs.jsonl, because they share the original run_id.

| run_id | why re-run | original GPU | original | re-run GPU | re-run | difference |
|---|---|---|---|---|---|---|
| E1_phrasebank_lora_lr0.001_s42 | reproducibility sample (V3R) | Tesla T4 | macro_f1 81.72 | NVIDIA GeForce RTX 4090 | 79.85 | -1.87 |
| E1_dolly_lora_lr0.001_s42 | reproducibility sample (V3R2) | NVIDIA GeForce RTX 4090 | token_f1 43.09 | NVIDIA GeForce RTX 4090 | 43.09 | +0.00 |
| E1_chebi_lora_lr0.001_s42 | reproducibility sample (V3R2) | Tesla T4 | rougeL 26.09 | NVIDIA GeForce RTX 4090 | 29.30 | +3.20 |
| E1_phrasebank_full_ft_lr0.0003_s42 | re-trained to save the model for H9e (V3E) | Tesla T4 | macro_f1 83.62 | NVIDIA GeForce RTX 4090 | 81.04 | -2.57 |
| E1_dolly_full_ft_lr0.0003_s42 | re-trained to save the model for H9e (V3E) | NVIDIA GeForce RTX 4090 | token_f1 45.56 | NVIDIA GeForce RTX 4090 | 45.56 | +0.00 |
| E1_dialogsum_full_ft_lr0.0003_s42 | re-trained to save the model for H9e (V3E) | Tesla T4 | rougeL 41.01 | NVIDIA GeForce RTX 4090 | 41.44 | +0.43 |
| E1_chebi_full_ft_lr0.0003_s42 | re-trained to save the model for H9e (V3E) | Tesla T4 | rougeL 40.48 | NVIDIA GeForce RTX 4090 | 40.35 | -0.13 |

A re-run on the same GPU type is expected to match closely. Runs first done on a Tesla T4 can differ slightly on an RTX 4090 (different CUDA kernels and floating-point order).

## 4. Excluded or replaced runs, and why

| run_id | what happened | how it is counted |
|---|---|---|
| E1_dolly_prefix_lr0.01_s42 | executed; the loss did not go down (start 2.2120, end 6.1126) | executed and diverged at lr 0.01; the slot is reported with the lr 0.003 run |
| E1_dolly_prefix_lr0.01_s43 | executed; the loss did not go down (start 2.1350, end 2.1919) | executed and diverged at lr 0.01; the slot is reported with the lr 0.003 run |
| E1_dolly_prefix_lr0.01_s44 | executed; the loss did not go down (start 1.9172, end 3.8667) | executed and diverged at lr 0.01; the slot is reported with the lr 0.003 run |
| E1_dialogsum_prefix_lr0.01_s42 | executed; the loss did not go down (start 1.9841, end 3.0027) | executed and diverged at lr 0.01; the slot is reported with the lr 0.003 run |
| E1_chebi_prefix_lr0.01_s42 | executed; the loss did not go down (start 3.0719, end 4.0216) | executed and diverged at lr 0.01; the slot is reported with the lr 0.003 run |
| E1_phrasebank_prefix_lr0.01_s42 | executed fine (PhraseBank test macro-F1 70.73) | excluded from learning-rate selection only: lr 0.01 diverged on the three generation datasets, so prefix uses lr 0.003 everywhere |
| E1_*_prefix_lr0.001_* (9 runs) | executed; the alternative learning rate in the prefix lr 0.001 vs 0.003 comparison | kept in runs.jsonl, not reported (0.003 had the better mean validation score) |
| H8 speed runs whose trained model file was not on the pod | timed with an untrained model of identical architecture | speed does not depend on weight values; labelled STAND-IN in the pod log |


## 5. Not run
- H9a ChEBI-20 half (P-Tuning, LoRA + Prefix, LoRA + Adapter, LoRA (AdapterHub control), Prefix (AdapterHub control) on ChEBI-20, seed 42): 5 runs not executed. They are an optional extension outside the H1-H8 and H9b-H9e scope. The DialogSum half of H9a ran because H8 needed those models.
