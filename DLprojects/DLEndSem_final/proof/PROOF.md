# PROOF: DL end-sem PEFT project (Flan-T5-small), results v4 (sentiment = SEntFiN 1.0)

Generated 15 Dec 2026 (Bangkok) from runs_final_v4.jsonl = runs_final_v3.jsonl without its PhraseBank and forgetting records, plus every record of the v4 RunPod pods (SEntFiN reruns, DialogSum and ChEBI-20 extra seeds, new forgetting probes). Old run files are unchanged.
Prediction files: v3 runs in Drive folder https://drive.google.com/drive/folders/1wHhlu7Q7yHw6ngi5b0Z1gj1FRdjPhSRO; v4 runs in the repo (results/predictions/) and in predictions_v4.zip in the Drive final_outputs_v4 folder. Every score below was produced by the project notebooks' own code (the unchanged `# [shared]` cells of notebooks 1-4).

## 1. Every scheduled run, per plan

### H1: Every method on SEntFiN, seed 42, chosen learning rate

| run_id | lr | seed | steps | GPU | status | result | predictions |
|---|---|---|---|---|---|---|---|
| E1_sentfin_zero_shot_s42 |  | 42 |  | NVIDIA GeForce RTX 4090 | ok | macro_f1 41.71 | results/predictions/E1_sentfin_zero_shot_s42.jsonl |
| E1_sentfin_full_ft_lr0.0003_s42 | 0.0003 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 85.33 | results/predictions/E1_sentfin_full_ft_lr0.0003_s42.jsonl |
| E1_sentfin_lora_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 81.23 | results/predictions/E1_sentfin_lora_lr0.001_s42.jsonl |
| E1_sentfin_dora_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 81.67 | results/predictions/E1_sentfin_dora_lr0.001_s42.jsonl |
| E1_sentfin_qlora_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 81.17 | results/predictions/E1_sentfin_qlora_lr0.001_s42.jsonl |
| E1_sentfin_simplexlora_lr0.002_s42 | 0.002 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 82.86 | results/predictions/E1_sentfin_simplexlora_lr0.002_s42.jsonl |
| E1_sentfin_prefix_lr0.003_s42 | 0.003 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 57.77 | results/predictions/E1_sentfin_prefix_lr0.003_s42.jsonl |
| E1_sentfin_prompt_lr0.003_s42 | 0.003 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 47.93 | results/predictions/E1_sentfin_prompt_lr0.003_s42.jsonl |
| E1_sentfin_ptuning_lr0.03_s42 | 0.03 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 71.62 | results/predictions/E1_sentfin_ptuning_lr0.03_s42.jsonl |
| E1_sentfin_adapter_lr0.0005_s42 | 0.0005 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 84.30 | results/predictions/E1_sentfin_adapter_lr0.0005_s42.jsonl |
| E1_sentfin_ia3_lr0.01_s42 | 0.01 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 81.14 | results/predictions/E1_sentfin_ia3_lr0.01_s42.jsonl |
| E1_sentfin_lora_prefix_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 64.22 | results/predictions/E1_sentfin_lora_prefix_lr0.001_s42.jsonl |
| E1_sentfin_lora_adapter_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 84.42 | results/predictions/E1_sentfin_lora_adapter_lr0.001_s42.jsonl |
| E1_sentfin_lora_ah_lr0.002_s42 | 0.002 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 83.64 | results/predictions/E1_sentfin_lora_ah_lr0.002_s42.jsonl |
| E1_sentfin_prefix_ah_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 69.44 | results/predictions/E1_sentfin_prefix_ah_lr0.001_s42.jsonl |

### H2: ChEBI-20 pilot: is LoRA really weak there?

| run_id | lr | seed | steps | GPU | status | result | predictions |
|---|---|---|---|---|---|---|---|
| E1_chebi_zero_shot_s42 |  | 42 |  | Tesla T4 | ok | rougeL 1.53 | [E1_chebi_zero_shot_s42.jsonl](https://drive.google.com/file/d/114o_k4jfa_PUFRcPCrgvo8UT3wiOWPZI/view) |
| PILOT_chebi_full_ft_ep1_lr0.0003_s42 | 0.0003 | 42 | 625 | Tesla T4 | ok | rougeL 36.59 | [PILOT_chebi_full_ft_ep1_lr0.0003_s42.jsonl](https://drive.google.com/file/d/1w3IPA2MHMFldiHgxOzedjSoH7TOl1BtO/view) |
| PILOT_chebi_lora_ep1_lr0.001_s42 | 0.001 | 42 | 625 | Tesla T4 | ok | rougeL 10.61 | [PILOT_chebi_lora_ep1_lr0.001_s42.jsonl](https://drive.google.com/file/d/1xhDfZUQzl8--LGqAPNWiGO2ua4uKP71s/view) |

### H3: Two more seeds on SEntFiN

| run_id | lr | seed | steps | GPU | status | result | predictions |
|---|---|---|---|---|---|---|---|
| E1_sentfin_full_ft_lr0.0003_s43 | 0.0003 | 43 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 85.19 | results/predictions/E1_sentfin_full_ft_lr0.0003_s43.jsonl |
| E1_sentfin_full_ft_lr0.0003_s44 | 0.0003 | 44 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 86.00 | results/predictions/E1_sentfin_full_ft_lr0.0003_s44.jsonl |
| E1_sentfin_lora_lr0.001_s43 | 0.001 | 43 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 81.46 | results/predictions/E1_sentfin_lora_lr0.001_s43.jsonl |
| E1_sentfin_lora_lr0.001_s44 | 0.001 | 44 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 82.14 | results/predictions/E1_sentfin_lora_lr0.001_s44.jsonl |
| E1_sentfin_dora_lr0.001_s43 | 0.001 | 43 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 80.97 | results/predictions/E1_sentfin_dora_lr0.001_s43.jsonl |
| E1_sentfin_dora_lr0.001_s44 | 0.001 | 44 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 81.90 | results/predictions/E1_sentfin_dora_lr0.001_s44.jsonl |
| E1_sentfin_qlora_lr0.001_s43 | 0.001 | 43 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 81.53 | results/predictions/E1_sentfin_qlora_lr0.001_s43.jsonl |
| E1_sentfin_qlora_lr0.001_s44 | 0.001 | 44 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 82.71 | results/predictions/E1_sentfin_qlora_lr0.001_s44.jsonl |
| E1_sentfin_simplexlora_lr0.002_s43 | 0.002 | 43 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 82.53 | results/predictions/E1_sentfin_simplexlora_lr0.002_s43.jsonl |
| E1_sentfin_simplexlora_lr0.002_s44 | 0.002 | 44 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 82.82 | results/predictions/E1_sentfin_simplexlora_lr0.002_s44.jsonl |
| E1_sentfin_prefix_lr0.003_s43 | 0.003 | 43 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 62.44 | results/predictions/E1_sentfin_prefix_lr0.003_s43.jsonl |
| E1_sentfin_prefix_lr0.003_s44 | 0.003 | 44 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 62.78 | results/predictions/E1_sentfin_prefix_lr0.003_s44.jsonl |
| E1_sentfin_prompt_lr0.003_s43 | 0.003 | 43 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 48.23 | results/predictions/E1_sentfin_prompt_lr0.003_s43.jsonl |
| E1_sentfin_prompt_lr0.003_s44 | 0.003 | 44 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 48.23 | results/predictions/E1_sentfin_prompt_lr0.003_s44.jsonl |
| E1_sentfin_ptuning_lr0.03_s43 | 0.03 | 43 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 68.52 | results/predictions/E1_sentfin_ptuning_lr0.03_s43.jsonl |
| E1_sentfin_ptuning_lr0.03_s44 | 0.03 | 44 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 68.23 | results/predictions/E1_sentfin_ptuning_lr0.03_s44.jsonl |
| E1_sentfin_adapter_lr0.0005_s43 | 0.0005 | 43 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 84.43 | results/predictions/E1_sentfin_adapter_lr0.0005_s43.jsonl |
| E1_sentfin_adapter_lr0.0005_s44 | 0.0005 | 44 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 84.91 | results/predictions/E1_sentfin_adapter_lr0.0005_s44.jsonl |
| E1_sentfin_ia3_lr0.01_s43 | 0.01 | 43 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 82.25 | results/predictions/E1_sentfin_ia3_lr0.01_s43.jsonl |
| E1_sentfin_ia3_lr0.01_s44 | 0.01 | 44 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 81.95 | results/predictions/E1_sentfin_ia3_lr0.01_s44.jsonl |
| E1_sentfin_lora_prefix_lr0.001_s43 | 0.001 | 43 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 23.65 | results/predictions/E1_sentfin_lora_prefix_lr0.001_s43.jsonl |
| E1_sentfin_lora_prefix_lr0.001_s44 | 0.001 | 44 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 70.30 | results/predictions/E1_sentfin_lora_prefix_lr0.001_s44.jsonl |
| E1_sentfin_lora_adapter_lr0.001_s43 | 0.001 | 43 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 85.18 | results/predictions/E1_sentfin_lora_adapter_lr0.001_s43.jsonl |
| E1_sentfin_lora_adapter_lr0.001_s44 | 0.001 | 44 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 86.06 | results/predictions/E1_sentfin_lora_adapter_lr0.001_s44.jsonl |
| E1_sentfin_lora_ah_lr0.002_s43 | 0.002 | 43 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 82.54 | results/predictions/E1_sentfin_lora_ah_lr0.002_s43.jsonl |
| E1_sentfin_lora_ah_lr0.002_s44 | 0.002 | 44 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 83.48 | results/predictions/E1_sentfin_lora_ah_lr0.002_s44.jsonl |
| E1_sentfin_prefix_ah_lr0.001_s43 | 0.001 | 43 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 72.70 | results/predictions/E1_sentfin_prefix_ah_lr0.001_s43.jsonl |
| E1_sentfin_prefix_ah_lr0.001_s44 | 0.001 | 44 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 68.44 | results/predictions/E1_sentfin_prefix_ah_lr0.001_s44.jsonl |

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
| E3_dialogsum_full_ft_bs8_steps100_mem_lr0.0003_s42 | 0.0003 | 42 | 100 | NVIDIA GeForce RTX 4090 | ok | peak 4572 MB | E3_dialogsum_full_ft_bs8_steps100_mem_lr0.0003_s42.jsonl |
| E3_dialogsum_full_ft_bs16_steps100_mem_lr0.0003_s42 | 0.0003 | 42 | 100 | NVIDIA GeForce RTX 4090 | ok | peak 8199 MB | E3_dialogsum_full_ft_bs16_steps100_mem_lr0.0003_s42.jsonl |
| E3_dialogsum_full_ft_bs32_steps100_mem_lr0.0003_s42 | 0.0003 | 42 | 100 | NVIDIA GeForce RTX 4090 | ok | peak 15460 MB | E3_dialogsum_full_ft_bs32_steps100_mem_lr0.0003_s42.jsonl |
| E3_dialogsum_lora_bs8_steps100_mem_lr0.001_s42 | 0.001 | 42 | 100 | NVIDIA GeForce RTX 4090 | ok | peak 3647 MB | E3_dialogsum_lora_bs8_steps100_mem_lr0.001_s42.jsonl |
| E3_dialogsum_lora_bs16_steps100_mem_lr0.001_s42 | 0.001 | 42 | 100 | NVIDIA GeForce RTX 4090 | ok | peak 6952 MB | E3_dialogsum_lora_bs16_steps100_mem_lr0.001_s42.jsonl |
| E3_dialogsum_lora_bs32_steps100_mem_lr0.001_s42 | 0.001 | 42 | 100 | NVIDIA GeForce RTX 4090 | ok | peak 13573 MB | E3_dialogsum_lora_bs32_steps100_mem_lr0.001_s42.jsonl |
| E3_dialogsum_qlora_bs8_steps100_mem_lr0.001_s42 | 0.001 | 42 | 100 | NVIDIA GeForce RTX 4090 | ok | peak 3534 MB | E3_dialogsum_qlora_bs8_steps100_mem_lr0.001_s42.jsonl |
| E3_dialogsum_qlora_bs16_steps100_mem_lr0.001_s42 | 0.001 | 42 | 100 | NVIDIA GeForce RTX 4090 | ok | peak 6836 MB | E3_dialogsum_qlora_bs16_steps100_mem_lr0.001_s42.jsonl |
| E3_dialogsum_qlora_bs32_steps100_mem_lr0.001_s42 | 0.001 | 42 | 100 | NVIDIA GeForce RTX 4090 | ok | peak 13455 MB | E3_dialogsum_qlora_bs32_steps100_mem_lr0.001_s42.jsonl |

### H8: Speed of every finished model, merged and unmerged

| run_id | lr | seed | steps | GPU | status | result | predictions |
|---|---|---|---|---|---|---|---|
| E8_speed_sentfin_zero_shot |  | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 24 ms (bs1, unmerged) | E8_speed_sentfin_zero_shot.jsonl |
| E8_speed_sentfin_full_ft | 0.0003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 23 ms (bs1, unmerged) | E8_speed_sentfin_full_ft.jsonl |
| E8_speed_sentfin_lora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 29 ms (bs1, unmerged) | E8_speed_sentfin_lora.jsonl |
| E8_speed_sentfin_dora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 43 ms (bs1, unmerged) | E8_speed_sentfin_dora.jsonl |
| E8_speed_sentfin_qlora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 45 ms (bs1, unmerged) | E8_speed_sentfin_qlora.jsonl |
| E8_speed_sentfin_simplexlora | 0.002 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 29 ms (bs1, unmerged) | E8_speed_sentfin_simplexlora.jsonl |
| E8_speed_sentfin_prefix | 0.003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 25 ms (bs1, unmerged) | E8_speed_sentfin_prefix.jsonl |
| E8_speed_sentfin_prompt | 0.003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 23 ms (bs1, unmerged) | E8_speed_sentfin_prompt.jsonl |
| E8_speed_sentfin_ptuning | 0.03 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 24 ms (bs1, unmerged) | E8_speed_sentfin_ptuning.jsonl |
| E8_speed_sentfin_adapter | 0.0005 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 33 ms (bs1, unmerged) | E8_speed_sentfin_adapter.jsonl |
| E8_speed_sentfin_ia3 | 0.01 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 27 ms (bs1, unmerged) | E8_speed_sentfin_ia3.jsonl |
| E8_speed_sentfin_lora_prefix | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 43 ms (bs1, unmerged) | E8_speed_sentfin_lora_prefix.jsonl |
| E8_speed_sentfin_lora_adapter | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 42 ms (bs1, unmerged) | E8_speed_sentfin_lora_adapter.jsonl |
| E8_speed_sentfin_lora_ah | 0.002 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 36 ms (bs1, unmerged) | E8_speed_sentfin_lora_ah.jsonl |
| E8_speed_sentfin_prefix_ah | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 36 ms (bs1, unmerged) | E8_speed_sentfin_prefix_ah.jsonl |
| E8_speed_dialogsum_zero_shot |  | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 88 ms (bs1, unmerged) | E8_speed_dialogsum_zero_shot.jsonl |
| E8_speed_dialogsum_full_ft | 0.0003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 87 ms (bs1, unmerged) | E8_speed_dialogsum_full_ft.jsonl |
| E8_speed_dialogsum_lora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 110 ms (bs1, unmerged) | E8_speed_dialogsum_lora.jsonl |
| E8_speed_dialogsum_dora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 166 ms (bs1, unmerged) | E8_speed_dialogsum_dora.jsonl |
| E8_speed_dialogsum_qlora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 187 ms (bs1, unmerged) | E8_speed_dialogsum_qlora.jsonl |
| E8_speed_dialogsum_simplexlora | 0.002 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 460 ms (bs1, unmerged) | E8_speed_dialogsum_simplexlora.jsonl |
| E8_speed_dialogsum_prefix | 0.003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 809 ms (bs1, unmerged) | E8_speed_dialogsum_prefix.jsonl |
| E8_speed_dialogsum_prompt | 0.003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 134 ms (bs1, unmerged) | E8_speed_dialogsum_prompt.jsonl |
| E8_speed_dialogsum_ptuning | 0.03 | 42 |  | NVIDIA GeForce RTX 4090 | ok (marker, see section 4) | answer 151 ms (bs1, unmerged) | E8_speed_dialogsum_ptuning.jsonl |
| E8_speed_dialogsum_adapter | 0.0005 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 116 ms (bs1, unmerged) | E8_speed_dialogsum_adapter.jsonl |
| E8_speed_dialogsum_ia3 | 0.01 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 382 ms (bs1, unmerged) | E8_speed_dialogsum_ia3.jsonl |
| E8_speed_dialogsum_lora_prefix | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 617 ms (bs1, unmerged) | E8_speed_dialogsum_lora_prefix.jsonl |
| E8_speed_dialogsum_lora_adapter | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 671 ms (bs1, unmerged) | E8_speed_dialogsum_lora_adapter.jsonl |
| E8_speed_dialogsum_lora_ah | 0.002 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 558 ms (bs1, unmerged) | E8_speed_dialogsum_lora_ah.jsonl |
| E8_speed_dialogsum_prefix_ah | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | answer 550 ms (bs1, unmerged) | E8_speed_dialogsum_prefix_ah.jsonl |

### H9a: Remaining methods on DialogSum and ChEBI-20

| run_id | lr | seed | steps | GPU | status | result | predictions |
|---|---|---|---|---|---|---|---|
| E1_dialogsum_ptuning_lr0.03_s42 | 0.03 | 42 | 1558 | NVIDIA GeForce RTX 4090 | ok | rougeL 36.33 | [E1_dialogsum_ptuning_lr0.03_s42.jsonl](https://drive.google.com/file/d/1QNZ64ZFvEPynOdlZbYSmUMtGv0i_qMGJ/view) |
| E1_dialogsum_lora_prefix_lr0.001_s42 | 0.001 | 42 | 1558 | NVIDIA GeForce RTX 4090 | ok | rougeL 33.24 | [E1_dialogsum_lora_prefix_lr0.001_s42.jsonl](https://drive.google.com/file/d/1S527GqbJJneqJP4Ow5sZM3RMYy52RsLg/view) |
| E1_dialogsum_lora_adapter_lr0.001_s42 | 0.001 | 42 | 1558 | NVIDIA GeForce RTX 4090 | ok | rougeL 40.03 | [E1_dialogsum_lora_adapter_lr0.001_s42.jsonl](https://drive.google.com/file/d/1cBuVoqBW5YS2dftj56io4Nmkt_pmZrfO/view) |
| E1_dialogsum_lora_ah_lr0.002_s42 | 0.002 | 42 | 1558 | NVIDIA GeForce RTX 4090 | ok | rougeL 39.58 | [E1_dialogsum_lora_ah_lr0.002_s42.jsonl](https://drive.google.com/file/d/1GTM-V8lOqpIMjn9SGS4OhJ_pfX7OECWu/view) |
| E1_dialogsum_prefix_ah_lr0.001_s42 | 0.001 | 42 | 1558 | NVIDIA GeForce RTX 4090 | ok | rougeL 33.34 | [E1_dialogsum_prefix_ah_lr0.001_s42.jsonl](https://drive.google.com/file/d/15AdvuVv5kxkiCBwUPYwk8SFwVwAVhdOC/view) |
| E1_chebi_ptuning_lr0.03_s42 | 0.03 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | rougeL 9.72 | results/predictions/E1_chebi_ptuning_lr0.03_s42.jsonl |
| E1_chebi_lora_prefix_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | rougeL 35.32 | results/predictions/E1_chebi_lora_prefix_lr0.001_s42.jsonl |
| E1_chebi_lora_adapter_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | rougeL 36.39 | results/predictions/E1_chebi_lora_adapter_lr0.001_s42.jsonl |
| E1_chebi_lora_ah_lr0.002_s42 | 0.002 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | rougeL 34.73 | results/predictions/E1_chebi_lora_ah_lr0.002_s42.jsonl |
| E1_chebi_prefix_ah_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | rougeL 35.03 | results/predictions/E1_chebi_prefix_ah_lr0.001_s42.jsonl |

### H9b: LoRA rank study and QLoRA ranks

| run_id | lr | seed | steps | GPU | status | result | predictions |
|---|---|---|---|---|---|---|---|
| E2_sentfin_lora_r1_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 75.09 | results/predictions/E2_sentfin_lora_r1_lr0.001_s42.jsonl |
| E2_sentfin_lora_r4_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 78.52 | results/predictions/E2_sentfin_lora_r4_lr0.001_s42.jsonl |
| E2_sentfin_lora_r16_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 83.35 | results/predictions/E2_sentfin_lora_r16_lr0.001_s42.jsonl |
| E2_sentfin_lora_r64_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 83.97 | results/predictions/E2_sentfin_lora_r64_lr0.001_s42.jsonl |
| E2_chebi_lora_r4_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | rougeL 7.64 | [E2_chebi_lora_r4_lr0.001_s42.jsonl](https://drive.google.com/file/d/10EyewxSiZRZ13VHO0Nsg_QTM_GKQpdfL/view) |
| E2_chebi_lora_r16_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | rougeL 30.25 | [E2_chebi_lora_r16_lr0.001_s42.jsonl](https://drive.google.com/file/d/1DN245yUtmXdh405iNCeYaWIbDwj079Ey/view) |
| E2_chebi_lora_r64_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | rougeL 36.71 | [E2_chebi_lora_r64_lr0.001_s42.jsonl](https://drive.google.com/file/d/17FXbG7t9wInNmmRm3CQdbfMRVBJ3a3IM/view) |
| E2_chebi_lora_r256_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | rougeL 38.06 | [E2_chebi_lora_r256_lr0.001_s42.jsonl](https://drive.google.com/file/d/1YBlWaB80n2KMXKD3XimOSGTZjIDs4Y4J/view) |
| E2_chebi_lora_r8_tgtall_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | rougeL 37.03 | [E2_chebi_lora_r8_tgtall_lr0.001_s42.jsonl](https://drive.google.com/file/d/1zPlwnxKwA3MyPBKIQV74LOENeBVJDf9u/view) |
| E2_chebi_lora_r64_tgtall_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | rougeL 38.73 | [E2_chebi_lora_r64_tgtall_lr0.001_s42.jsonl](https://drive.google.com/file/d/1G3pNHVlFPt7W1mSZQ65wFT1uOMnYjmFG/view) |
| E3_sentfin_qlora_r4_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 79.60 | results/predictions/E3_sentfin_qlora_r4_lr0.001_s42.jsonl |
| E3_sentfin_qlora_r16_lr0.001_s42 | 0.001 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 82.63 | results/predictions/E3_sentfin_qlora_r16_lr0.001_s42.jsonl |

### H9c: Number of virtual tokens

| run_id | lr | seed | steps | GPU | status | result | predictions |
|---|---|---|---|---|---|---|---|
| E4_sentfin_prefix_vt5_lr0.003_s42 | 0.003 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 65.72 | results/predictions/E4_sentfin_prefix_vt5_lr0.003_s42.jsonl |
| E4_sentfin_prefix_vt50_lr0.003_s42 | 0.003 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 51.86 | results/predictions/E4_sentfin_prefix_vt50_lr0.003_s42.jsonl |
| E4_sentfin_prefix_vt100_lr0.003_s42 | 0.003 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 63.77 | results/predictions/E4_sentfin_prefix_vt100_lr0.003_s42.jsonl |
| E4_sentfin_prompt_vt5_lr0.003_s42 | 0.003 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 42.85 | results/predictions/E4_sentfin_prompt_vt5_lr0.003_s42.jsonl |
| E4_sentfin_prompt_vt50_lr0.003_s42 | 0.003 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 57.46 | results/predictions/E4_sentfin_prompt_vt50_lr0.003_s42.jsonl |
| E4_sentfin_prompt_vt100_lr0.003_s42 | 0.003 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 57.82 | results/predictions/E4_sentfin_prompt_vt100_lr0.003_s42.jsonl |
| E4_sentfin_ptuning_vt5_lr0.03_s42 | 0.03 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 70.45 | results/predictions/E4_sentfin_ptuning_vt5_lr0.03_s42.jsonl |
| E4_sentfin_ptuning_vt50_lr0.03_s42 | 0.03 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 70.30 | results/predictions/E4_sentfin_ptuning_vt50_lr0.03_s42.jsonl |
| E4_sentfin_ptuning_vt100_lr0.03_s42 | 0.03 | 42 | 1250 | NVIDIA GeForce RTX 4090 | ok | macro_f1 70.09 | results/predictions/E4_sentfin_ptuning_vt100_lr0.03_s42.jsonl |

### H9d: Little training data (32 / 128 / 512 examples)

| run_id | lr | seed | steps | GPU | status | result | predictions |
|---|---|---|---|---|---|---|---|
| E5_sentfin_full_ft_min200_n32_lr0.0003_s42 | 0.0003 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 66.65 | results/predictions/E5_sentfin_full_ft_min200_n32_lr0.0003_s42.jsonl |
| E5_sentfin_full_ft_min200_n32_lr0.0003_s43 | 0.0003 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 71.48 | results/predictions/E5_sentfin_full_ft_min200_n32_lr0.0003_s43.jsonl |
| E5_sentfin_full_ft_min200_n32_lr0.0003_s44 | 0.0003 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 69.55 | results/predictions/E5_sentfin_full_ft_min200_n32_lr0.0003_s44.jsonl |
| E5_sentfin_lora_min200_n32_lr0.001_s42 | 0.001 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 68.64 | results/predictions/E5_sentfin_lora_min200_n32_lr0.001_s42.jsonl |
| E5_sentfin_lora_min200_n32_lr0.001_s43 | 0.001 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 70.65 | results/predictions/E5_sentfin_lora_min200_n32_lr0.001_s43.jsonl |
| E5_sentfin_lora_min200_n32_lr0.001_s44 | 0.001 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 68.21 | results/predictions/E5_sentfin_lora_min200_n32_lr0.001_s44.jsonl |
| E5_sentfin_prefix_min200_n32_lr0.003_s42 | 0.003 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 42.82 | results/predictions/E5_sentfin_prefix_min200_n32_lr0.003_s42.jsonl |
| E5_sentfin_prefix_min200_n32_lr0.003_s43 | 0.003 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 45.59 | results/predictions/E5_sentfin_prefix_min200_n32_lr0.003_s43.jsonl |
| E5_sentfin_prefix_min200_n32_lr0.003_s44 | 0.003 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 49.20 | results/predictions/E5_sentfin_prefix_min200_n32_lr0.003_s44.jsonl |
| E5_sentfin_prompt_min200_n32_lr0.003_s42 | 0.003 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 42.74 | results/predictions/E5_sentfin_prompt_min200_n32_lr0.003_s42.jsonl |
| E5_sentfin_prompt_min200_n32_lr0.003_s43 | 0.003 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 42.74 | results/predictions/E5_sentfin_prompt_min200_n32_lr0.003_s43.jsonl |
| E5_sentfin_prompt_min200_n32_lr0.003_s44 | 0.003 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 42.88 | results/predictions/E5_sentfin_prompt_min200_n32_lr0.003_s44.jsonl |
| E5_sentfin_adapter_min200_n32_lr0.0005_s42 | 0.0005 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 65.81 | results/predictions/E5_sentfin_adapter_min200_n32_lr0.0005_s42.jsonl |
| E5_sentfin_adapter_min200_n32_lr0.0005_s43 | 0.0005 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 66.56 | results/predictions/E5_sentfin_adapter_min200_n32_lr0.0005_s43.jsonl |
| E5_sentfin_adapter_min200_n32_lr0.0005_s44 | 0.0005 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 70.17 | results/predictions/E5_sentfin_adapter_min200_n32_lr0.0005_s44.jsonl |
| E5_sentfin_ia3_min200_n32_lr0.01_s42 | 0.01 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 65.45 | results/predictions/E5_sentfin_ia3_min200_n32_lr0.01_s42.jsonl |
| E5_sentfin_ia3_min200_n32_lr0.01_s43 | 0.01 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 69.57 | results/predictions/E5_sentfin_ia3_min200_n32_lr0.01_s43.jsonl |
| E5_sentfin_ia3_min200_n32_lr0.01_s44 | 0.01 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 67.86 | results/predictions/E5_sentfin_ia3_min200_n32_lr0.01_s44.jsonl |
| E5_sentfin_simplexlora_min200_n32_lr0.002_s42 | 0.002 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 64.56 | results/predictions/E5_sentfin_simplexlora_min200_n32_lr0.002_s42.jsonl |
| E5_sentfin_simplexlora_min200_n32_lr0.002_s43 | 0.002 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 70.24 | results/predictions/E5_sentfin_simplexlora_min200_n32_lr0.002_s43.jsonl |
| E5_sentfin_simplexlora_min200_n32_lr0.002_s44 | 0.002 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 68.17 | results/predictions/E5_sentfin_simplexlora_min200_n32_lr0.002_s44.jsonl |
| E5_sentfin_full_ft_min200_n128_lr0.0003_s42 | 0.0003 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 72.14 | results/predictions/E5_sentfin_full_ft_min200_n128_lr0.0003_s42.jsonl |
| E5_sentfin_full_ft_min200_n128_lr0.0003_s43 | 0.0003 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 71.15 | results/predictions/E5_sentfin_full_ft_min200_n128_lr0.0003_s43.jsonl |
| E5_sentfin_full_ft_min200_n128_lr0.0003_s44 | 0.0003 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 72.22 | results/predictions/E5_sentfin_full_ft_min200_n128_lr0.0003_s44.jsonl |
| E5_sentfin_lora_min200_n128_lr0.001_s42 | 0.001 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 70.45 | results/predictions/E5_sentfin_lora_min200_n128_lr0.001_s42.jsonl |
| E5_sentfin_lora_min200_n128_lr0.001_s43 | 0.001 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 71.34 | results/predictions/E5_sentfin_lora_min200_n128_lr0.001_s43.jsonl |
| E5_sentfin_lora_min200_n128_lr0.001_s44 | 0.001 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 71.16 | results/predictions/E5_sentfin_lora_min200_n128_lr0.001_s44.jsonl |
| E5_sentfin_prefix_min200_n128_lr0.003_s42 | 0.003 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 44.30 | results/predictions/E5_sentfin_prefix_min200_n128_lr0.003_s42.jsonl |
| E5_sentfin_prefix_min200_n128_lr0.003_s43 | 0.003 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 50.98 | results/predictions/E5_sentfin_prefix_min200_n128_lr0.003_s43.jsonl |
| E5_sentfin_prefix_min200_n128_lr0.003_s44 | 0.003 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 50.41 | results/predictions/E5_sentfin_prefix_min200_n128_lr0.003_s44.jsonl |
| E5_sentfin_prompt_min200_n128_lr0.003_s42 | 0.003 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 42.80 | results/predictions/E5_sentfin_prompt_min200_n128_lr0.003_s42.jsonl |
| E5_sentfin_prompt_min200_n128_lr0.003_s43 | 0.003 | 43 |  | NVIDIA GeForce RTX 4090 | guard_failed |  | E5_sentfin_prompt_min200_n128_lr0.003_s43.jsonl |
| E5_sentfin_prompt_min200_n128_lr0.003_s44 | 0.003 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 42.87 | results/predictions/E5_sentfin_prompt_min200_n128_lr0.003_s44.jsonl |
| E5_sentfin_adapter_min200_n128_lr0.0005_s42 | 0.0005 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 67.13 | results/predictions/E5_sentfin_adapter_min200_n128_lr0.0005_s42.jsonl |
| E5_sentfin_adapter_min200_n128_lr0.0005_s43 | 0.0005 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 68.17 | results/predictions/E5_sentfin_adapter_min200_n128_lr0.0005_s43.jsonl |
| E5_sentfin_adapter_min200_n128_lr0.0005_s44 | 0.0005 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 72.68 | results/predictions/E5_sentfin_adapter_min200_n128_lr0.0005_s44.jsonl |
| E5_sentfin_ia3_min200_n128_lr0.01_s42 | 0.01 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 68.57 | results/predictions/E5_sentfin_ia3_min200_n128_lr0.01_s42.jsonl |
| E5_sentfin_ia3_min200_n128_lr0.01_s43 | 0.01 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 67.65 | results/predictions/E5_sentfin_ia3_min200_n128_lr0.01_s43.jsonl |
| E5_sentfin_ia3_min200_n128_lr0.01_s44 | 0.01 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 70.36 | results/predictions/E5_sentfin_ia3_min200_n128_lr0.01_s44.jsonl |
| E5_sentfin_simplexlora_min200_n128_lr0.002_s42 | 0.002 | 42 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 71.43 | results/predictions/E5_sentfin_simplexlora_min200_n128_lr0.002_s42.jsonl |
| E5_sentfin_simplexlora_min200_n128_lr0.002_s43 | 0.002 | 43 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 70.47 | results/predictions/E5_sentfin_simplexlora_min200_n128_lr0.002_s43.jsonl |
| E5_sentfin_simplexlora_min200_n128_lr0.002_s44 | 0.002 | 44 | 200 | NVIDIA GeForce RTX 4090 | ok | macro_f1 71.01 | results/predictions/E5_sentfin_simplexlora_min200_n128_lr0.002_s44.jsonl |
| E5_sentfin_full_ft_min200_n512_lr0.0003_s42 | 0.0003 | 42 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 75.17 | results/predictions/E5_sentfin_full_ft_min200_n512_lr0.0003_s42.jsonl |
| E5_sentfin_full_ft_min200_n512_lr0.0003_s43 | 0.0003 | 43 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 76.79 | results/predictions/E5_sentfin_full_ft_min200_n512_lr0.0003_s43.jsonl |
| E5_sentfin_full_ft_min200_n512_lr0.0003_s44 | 0.0003 | 44 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 76.51 | results/predictions/E5_sentfin_full_ft_min200_n512_lr0.0003_s44.jsonl |
| E5_sentfin_lora_min200_n512_lr0.001_s42 | 0.001 | 42 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 69.72 | results/predictions/E5_sentfin_lora_min200_n512_lr0.001_s42.jsonl |
| E5_sentfin_lora_min200_n512_lr0.001_s43 | 0.001 | 43 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 70.02 | results/predictions/E5_sentfin_lora_min200_n512_lr0.001_s43.jsonl |
| E5_sentfin_lora_min200_n512_lr0.001_s44 | 0.001 | 44 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 71.71 | results/predictions/E5_sentfin_lora_min200_n512_lr0.001_s44.jsonl |
| E5_sentfin_prefix_min200_n512_lr0.003_s42 | 0.003 | 42 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 66.40 | results/predictions/E5_sentfin_prefix_min200_n512_lr0.003_s42.jsonl |
| E5_sentfin_prefix_min200_n512_lr0.003_s43 | 0.003 | 43 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 48.72 | results/predictions/E5_sentfin_prefix_min200_n512_lr0.003_s43.jsonl |
| E5_sentfin_prefix_min200_n512_lr0.003_s44 | 0.003 | 44 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 42.26 | results/predictions/E5_sentfin_prefix_min200_n512_lr0.003_s44.jsonl |
| E5_sentfin_prompt_min200_n512_lr0.003_s42 | 0.003 | 42 |  | NVIDIA GeForce RTX 4090 | guard_failed |  | E5_sentfin_prompt_min200_n512_lr0.003_s42.jsonl |
| E5_sentfin_prompt_min200_n512_lr0.003_s43 | 0.003 | 43 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 42.86 | results/predictions/E5_sentfin_prompt_min200_n512_lr0.003_s43.jsonl |
| E5_sentfin_prompt_min200_n512_lr0.003_s44 | 0.003 | 44 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 42.80 | results/predictions/E5_sentfin_prompt_min200_n512_lr0.003_s44.jsonl |
| E5_sentfin_adapter_min200_n512_lr0.0005_s42 | 0.0005 | 42 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 73.07 | results/predictions/E5_sentfin_adapter_min200_n512_lr0.0005_s42.jsonl |
| E5_sentfin_adapter_min200_n512_lr0.0005_s43 | 0.0005 | 43 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 72.86 | results/predictions/E5_sentfin_adapter_min200_n512_lr0.0005_s43.jsonl |
| E5_sentfin_adapter_min200_n512_lr0.0005_s44 | 0.0005 | 44 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 74.29 | results/predictions/E5_sentfin_adapter_min200_n512_lr0.0005_s44.jsonl |
| E5_sentfin_ia3_min200_n512_lr0.01_s42 | 0.01 | 42 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 69.89 | results/predictions/E5_sentfin_ia3_min200_n512_lr0.01_s42.jsonl |
| E5_sentfin_ia3_min200_n512_lr0.01_s43 | 0.01 | 43 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 71.22 | results/predictions/E5_sentfin_ia3_min200_n512_lr0.01_s43.jsonl |
| E5_sentfin_ia3_min200_n512_lr0.01_s44 | 0.01 | 44 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 71.90 | results/predictions/E5_sentfin_ia3_min200_n512_lr0.01_s44.jsonl |
| E5_sentfin_simplexlora_min200_n512_lr0.002_s42 | 0.002 | 42 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 72.87 | results/predictions/E5_sentfin_simplexlora_min200_n512_lr0.002_s42.jsonl |
| E5_sentfin_simplexlora_min200_n512_lr0.002_s43 | 0.002 | 43 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 72.02 | results/predictions/E5_sentfin_simplexlora_min200_n512_lr0.002_s43.jsonl |
| E5_sentfin_simplexlora_min200_n512_lr0.002_s44 | 0.002 | 44 | 224 | NVIDIA GeForce RTX 4090 | ok | macro_f1 73.66 | results/predictions/E5_sentfin_simplexlora_min200_n512_lr0.002_s44.jsonl |

### H9e: Forgetting probes (no training)

| run_id | lr | seed | steps | GPU | status | result | predictions |
|---|---|---|---|---|---|---|---|
| E6_forgetting_all_zero_shot |  | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 88.4, sentfin 40.8, dolly 25.2, dialogsum 18.3, chebi 1.8 | E6_forgetting_all_zero_shot.jsonl |
| E6_forgetting_sentfin_full_ft | 0.0003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 82.3, dolly 11.4, dialogsum 14.9, chebi 1.5 | E6_forgetting_sentfin_full_ft.jsonl |
| E6_forgetting_sentfin_lora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 87.3, dolly 14.9, dialogsum 17.1, chebi 3.6 | E6_forgetting_sentfin_lora.jsonl |
| E6_forgetting_sentfin_dora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 87.4, dolly 13.2, dialogsum 16.5, chebi 7.7 | E6_forgetting_sentfin_dora.jsonl |
| E6_forgetting_sentfin_qlora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 85.9, dolly 13.3, dialogsum 15.7, chebi 5.3 | E6_forgetting_sentfin_qlora.jsonl |
| E6_forgetting_sentfin_prefix | 0.003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 86.5, dolly 0.1, dialogsum 0.1, chebi 0.5 | E6_forgetting_sentfin_prefix.jsonl |
| E6_forgetting_sentfin_prompt | 0.003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 86.8, dolly 0.3, dialogsum 0.1, chebi 0.0 | E6_forgetting_sentfin_prompt.jsonl |
| E6_forgetting_sentfin_adapter | 0.0005 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 81.3, dolly 0.1, dialogsum 0.0, chebi 0.0 | E6_forgetting_sentfin_adapter.jsonl |
| E6_forgetting_sentfin_ia3 | 0.01 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 85.5, dolly 21.5, dialogsum 16.0, chebi 1.5 | E6_forgetting_sentfin_ia3.jsonl |
| E6_forgetting_sentfin_simplexlora | 0.002 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 85.3, dolly 5.0, dialogsum 8.2, chebi 4.4 | E6_forgetting_sentfin_simplexlora.jsonl |
| E6_forgetting_dolly_full_ft | 0.0003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 87.6, sentfin 42.1, dialogsum 23.6, chebi 2.2 | E6_forgetting_dolly_full_ft.jsonl |
| E6_forgetting_dolly_lora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 86.9, sentfin 41.0, dialogsum 22.4, chebi 2.1 | E6_forgetting_dolly_lora.jsonl |
| E6_forgetting_dolly_dora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 86.7, sentfin 39.8, dialogsum 21.6, chebi 1.4 | E6_forgetting_dolly_dora.jsonl |
| E6_forgetting_dolly_qlora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 86.7, sentfin 37.9, dialogsum 21.4, chebi 2.1 | E6_forgetting_dolly_qlora.jsonl |
| E6_forgetting_dolly_prefix | 0.003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 86.8, sentfin 43.2, dialogsum 17.3, chebi 3.2 | E6_forgetting_dolly_prefix.jsonl |
| E6_forgetting_dolly_prompt | 0.003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 86.7, sentfin 31.8, dialogsum 17.7, chebi 1.0 | E6_forgetting_dolly_prompt.jsonl |
| E6_forgetting_dolly_adapter | 0.0005 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 87.3, sentfin 39.9, dialogsum 19.2, chebi 1.2 | E6_forgetting_dolly_adapter.jsonl |
| E6_forgetting_dolly_ia3 | 0.01 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 86.8, sentfin 39.5, dialogsum 22.4, chebi 1.4 | E6_forgetting_dolly_ia3.jsonl |
| E6_forgetting_dolly_simplexlora | 0.002 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 86.8, sentfin 40.0, dialogsum 22.9, chebi 1.6 | E6_forgetting_dolly_simplexlora.jsonl |
| E6_forgetting_dialogsum_full_ft | 0.0003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 86.7, sentfin 37.7, dolly 24.9, chebi 2.3 | E6_forgetting_dialogsum_full_ft.jsonl |
| E6_forgetting_dialogsum_lora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 87.8, sentfin 38.4, dolly 23.3, chebi 1.6 | E6_forgetting_dialogsum_lora.jsonl |
| E6_forgetting_dialogsum_dora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 87.6, sentfin 38.9, dolly 23.5, chebi 1.5 | E6_forgetting_dialogsum_dora.jsonl |
| E6_forgetting_dialogsum_qlora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 87.4, sentfin 39.9, dolly 21.0, chebi 1.5 | E6_forgetting_dialogsum_qlora.jsonl |
| E6_forgetting_dialogsum_prefix | 0.003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 71.2, sentfin 36.9, dolly 13.0, chebi 8.2 | E6_forgetting_dialogsum_prefix.jsonl |
| E6_forgetting_dialogsum_prompt | 0.003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 87.4, sentfin 34.7, dolly 19.1, chebi 1.4 | E6_forgetting_dialogsum_prompt.jsonl |
| E6_forgetting_dialogsum_adapter | 0.0005 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 86.9, sentfin 44.2, dolly 24.3, chebi 2.8 | E6_forgetting_dialogsum_adapter.jsonl |
| E6_forgetting_dialogsum_ia3 | 0.01 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 85.7, sentfin 41.1, dolly 23.5, chebi 1.2 | E6_forgetting_dialogsum_ia3.jsonl |
| E6_forgetting_dialogsum_simplexlora | 0.002 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 87.5, sentfin 40.2, dolly 24.8, chebi 1.4 | E6_forgetting_dialogsum_simplexlora.jsonl |
| E6_forgetting_chebi_full_ft | 0.0003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 87.4, sentfin 41.6, dolly 15.5, dialogsum 14.5 | E6_forgetting_chebi_full_ft.jsonl |
| E6_forgetting_chebi_lora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 85.1, sentfin 11.1, dolly 16.8, dialogsum 19.6 | E6_forgetting_chebi_lora.jsonl |
| E6_forgetting_chebi_dora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 84.5, sentfin 1.1, dolly 17.5, dialogsum 18.7 | E6_forgetting_chebi_dora.jsonl |
| E6_forgetting_chebi_qlora | 0.001 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 86.2, sentfin 27.2, dolly 17.5, dialogsum 19.6 | E6_forgetting_chebi_qlora.jsonl |
| E6_forgetting_chebi_prefix | 0.003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 84.5, sentfin 32.4, dolly 4.4, dialogsum 12.2 | E6_forgetting_chebi_prefix.jsonl |
| E6_forgetting_chebi_prompt | 0.003 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 87.6, sentfin 38.9, dolly 12.3, dialogsum 17.0 | E6_forgetting_chebi_prompt.jsonl |
| E6_forgetting_chebi_adapter | 0.0005 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 0.0, sentfin 0.0, dolly 4.4, dialogsum 8.0 | E6_forgetting_chebi_adapter.jsonl |
| E6_forgetting_chebi_ia3 | 0.01 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 85.0, sentfin 37.0, dolly 16.2, dialogsum 15.9 | E6_forgetting_chebi_ia3.jsonl |
| E6_forgetting_chebi_simplexlora | 0.002 | 42 |  | NVIDIA GeForce RTX 4090 | ok | probes: sst2 75.8, sentfin 0.0, dolly 9.1, dialogsum 14.8 | E6_forgetting_chebi_simplexlora.jsonl |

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
| E1_chebi_lora_adapter_lr0.001_s43 | CH43 | 0.001 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 36.24 | results/predictions/E1_chebi_lora_adapter_lr0.001_s43.jsonl |
| E1_chebi_lora_adapter_lr0.001_s44 | CH44 | 0.001 | 44 | NVIDIA GeForce RTX 4090 | ok | rougeL 35.75 | results/predictions/E1_chebi_lora_adapter_lr0.001_s44.jsonl |
| E1_chebi_lora_ah_lr0.002_s43 | CH43 | 0.002 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 28.92 | results/predictions/E1_chebi_lora_ah_lr0.002_s43.jsonl |
| E1_chebi_lora_ah_lr0.002_s44 | CH44 | 0.002 | 44 | NVIDIA GeForce RTX 4090 | ok | rougeL 30.02 | results/predictions/E1_chebi_lora_ah_lr0.002_s44.jsonl |
| E1_chebi_lora_lr0.001_s43 | V3C1 | 0.001 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 17.85 | [E1_chebi_lora_lr0.001_s43.jsonl](https://drive.google.com/file/d/1oLZTrFEWgDz1E4-uX7ukadw1_DY8grTI/view) |
| E1_chebi_lora_lr0.001_s44 | V3C2 | 0.001 | 44 | NVIDIA GeForce RTX 4090 | ok | rougeL 19.52 | [E1_chebi_lora_lr0.001_s44.jsonl](https://drive.google.com/file/d/1RW4R12AMOyZ63Q-26WrFIeV4SanhPa-d/view) |
| E1_chebi_lora_prefix_lr0.001_s43 | CH43 | 0.001 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 32.09 | results/predictions/E1_chebi_lora_prefix_lr0.001_s43.jsonl |
| E1_chebi_lora_prefix_lr0.001_s44 | CH44 | 0.001 | 44 | NVIDIA GeForce RTX 4090 | ok | rougeL 33.10 | results/predictions/E1_chebi_lora_prefix_lr0.001_s44.jsonl |
| E1_chebi_prefix_ah_lr0.001_s43 | CH43 | 0.001 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 33.15 | results/predictions/E1_chebi_prefix_ah_lr0.001_s43.jsonl |
| E1_chebi_prefix_ah_lr0.001_s44 | CH44 | 0.001 | 44 | NVIDIA GeForce RTX 4090 | ok | rougeL 26.78 | results/predictions/E1_chebi_prefix_ah_lr0.001_s44.jsonl |
| E1_chebi_prefix_lr0.001_s42 | V2P1 | 0.001 | 42 | NVIDIA GeForce RTX 4090 | ok | rougeL 10.90 | [E1_chebi_prefix_lr0.001_s42.jsonl](https://drive.google.com/file/d/1DxV1zkjkv5lWDH8kyCtB7IawNLGeRQfr/view) |
| E1_chebi_prefix_lr0.003_s43 | V3C1 | 0.003 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 13.15 | [E1_chebi_prefix_lr0.003_s43.jsonl](https://drive.google.com/file/d/1aJzQ8jm4jYWz1i9eLmPi_gjYwY10wfFB/view) |
| E1_chebi_prefix_lr0.003_s44 | V3C2 | 0.003 | 44 | NVIDIA GeForce RTX 4090 | ok | rougeL 13.07 | [E1_chebi_prefix_lr0.003_s44.jsonl](https://drive.google.com/file/d/1v5BUhkEebtau-qGicBx7TCTm3XKhC8iv/view) |
| E1_chebi_prefix_lr0.01_s42 | H6 | 0.01 | 42 | Tesla T4 | guard_failed | the loss did not go down (start 3.0719, end 4.0216) | E1_chebi_prefix_lr0.01_s42.jsonl |
| E1_chebi_prompt_lr0.003_s43 | V3C1 | 0.003 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 0.87 | [E1_chebi_prompt_lr0.003_s43.jsonl](https://drive.google.com/file/d/1kfwiTLRLxB4ZfouKlJLsRHKM3c_6cufn/view) |
| E1_chebi_prompt_lr0.003_s44 | V3C2 | 0.003 | 44 | NVIDIA GeForce RTX 4090 | ok | rougeL 0.89 | [E1_chebi_prompt_lr0.003_s44.jsonl](https://drive.google.com/file/d/1OEZmoGM5y-XyAjePY8dboAn-CNbE-LIZ/view) |
| E1_chebi_ptuning_lr0.03_s43 | CH43 | 0.03 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 8.90 | results/predictions/E1_chebi_ptuning_lr0.03_s43.jsonl |
| E1_chebi_ptuning_lr0.03_s44 | CH44 | 0.03 | 44 | NVIDIA GeForce RTX 4090 | ok | rougeL 7.51 | results/predictions/E1_chebi_ptuning_lr0.03_s44.jsonl |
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
| E1_dialogsum_lora_adapter_lr0.001_s43 | DS43 | 0.001 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 40.44 | results/predictions/E1_dialogsum_lora_adapter_lr0.001_s43.jsonl |
| E1_dialogsum_lora_adapter_lr0.001_s44 | DS44 | 0.001 | 44 | NVIDIA GeForce RTX 4090 | ok | rougeL 39.97 | results/predictions/E1_dialogsum_lora_adapter_lr0.001_s44.jsonl |
| E1_dialogsum_lora_ah_lr0.002_s43 | DS43 | 0.002 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 39.82 | results/predictions/E1_dialogsum_lora_ah_lr0.002_s43.jsonl |
| E1_dialogsum_lora_ah_lr0.002_s44 | DS44 | 0.002 | 44 | NVIDIA GeForce RTX 4090 | ok | rougeL 39.48 | results/predictions/E1_dialogsum_lora_ah_lr0.002_s44.jsonl |
| E1_dialogsum_lora_lr0.001_s43 | V2D1 | 0.001 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 38.54 | [E1_dialogsum_lora_lr0.001_s43.jsonl](https://drive.google.com/file/d/1vj67_TLOQquQqtvQpOA74lZ82usD3mFI/view) |
| E1_dialogsum_lora_lr0.001_s44 | V2D2 | 0.001 | 44 | NVIDIA L40S | ok | rougeL 38.78 | [E1_dialogsum_lora_lr0.001_s44.jsonl](https://drive.google.com/file/d/1HGnK4c6nsleYdTR8XyjBbrry4-2DXEwV/view) |
| E1_dialogsum_lora_prefix_lr0.001_s43 | DS43 | 0.001 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 34.22 | results/predictions/E1_dialogsum_lora_prefix_lr0.001_s43.jsonl |
| E1_dialogsum_lora_prefix_lr0.001_s44 | DS44 | 0.001 | 44 | NVIDIA GeForce RTX 4090 | ok | rougeL 34.13 | results/predictions/E1_dialogsum_lora_prefix_lr0.001_s44.jsonl |
| E1_dialogsum_prefix_ah_lr0.001_s43 | DS43 | 0.001 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 33.45 | results/predictions/E1_dialogsum_prefix_ah_lr0.001_s43.jsonl |
| E1_dialogsum_prefix_ah_lr0.001_s44 | DS44 | 0.001 | 44 | NVIDIA GeForce RTX 4090 | ok | rougeL 33.42 | results/predictions/E1_dialogsum_prefix_ah_lr0.001_s44.jsonl |
| E1_dialogsum_prefix_lr0.001_s42 | V2P1 | 0.001 | 42 | NVIDIA GeForce RTX 4090 | ok | rougeL 21.24 | [E1_dialogsum_prefix_lr0.001_s42.jsonl](https://drive.google.com/file/d/11rKRvNhECx8BkPic-hkfTQdpetvc2-aU/view) |
| E1_dialogsum_prefix_lr0.001_s43 | V2P1 | 0.001 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 22.98 | [E1_dialogsum_prefix_lr0.001_s43.jsonl](https://drive.google.com/file/d/1PVjfKZMI0_UP6YiS1230KHqtW9iHzJa7/view) |
| E1_dialogsum_prefix_lr0.001_s44 | V2P1 | 0.001 | 44 | NVIDIA GeForce RTX 4090 | ok | rougeL 23.24 | [E1_dialogsum_prefix_lr0.001_s44.jsonl](https://drive.google.com/file/d/10yeauB9k0Hb_78XoTsen3eVbxUAq12wG/view) |
| E1_dialogsum_prefix_lr0.003_s43 | V2P3 | 0.003 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 20.26 | [E1_dialogsum_prefix_lr0.003_s43.jsonl](https://drive.google.com/file/d/1So2N-7D1CZedJ9tZsaEaAqKItDnUWoKG/view) |
| E1_dialogsum_prefix_lr0.003_s44 | V2P3 | 0.003 | 44 | NVIDIA GeForce RTX 4090 | ok | rougeL 23.34 | [E1_dialogsum_prefix_lr0.003_s44.jsonl](https://drive.google.com/file/d/14Vqz6mK9L4eN9_IZNQfaeM_K0ukrWgb_/view) |
| E1_dialogsum_prefix_lr0.01_s42 | H5 | 0.01 | 42 | Tesla T4 | guard_failed | the loss did not go down (start 1.9841, end 3.0027) | E1_dialogsum_prefix_lr0.01_s42.jsonl |
| E1_dialogsum_prompt_lr0.003_s43 | V2D1 | 0.003 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 14.74 | [E1_dialogsum_prompt_lr0.003_s43.jsonl](https://drive.google.com/file/d/1WmJulqJuotQWChM_djsqy0jjdW6oDfVP/view) |
| E1_dialogsum_prompt_lr0.003_s44 | V2D2 | 0.003 | 44 | NVIDIA L40S | ok | rougeL 15.52 | [E1_dialogsum_prompt_lr0.003_s44.jsonl](https://drive.google.com/file/d/1ZIocbrSwm0a_9jvGwuy4cquMAeDmRmQQ/view) |
| E1_dialogsum_ptuning_lr0.03_s43 | DS43 | 0.03 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 36.96 | results/predictions/E1_dialogsum_ptuning_lr0.03_s43.jsonl |
| E1_dialogsum_ptuning_lr0.03_s44 | DS44 | 0.03 | 44 | NVIDIA GeForce RTX 4090 | ok | rougeL 35.99 | results/predictions/E1_dialogsum_ptuning_lr0.03_s44.jsonl |
| E1_dialogsum_qlora_lr0.001_s43 | V2D1 | 0.001 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 38.99 | [E1_dialogsum_qlora_lr0.001_s43.jsonl](https://drive.google.com/file/d/17diHmh3a0rqVPgLqBDTVAEnl9bM_Tog-/view) |
| E1_dialogsum_qlora_lr0.001_s44 | V2D2 | 0.001 | 44 | NVIDIA L40S | ok | rougeL 38.39 | [E1_dialogsum_qlora_lr0.001_s44.jsonl](https://drive.google.com/file/d/1nhDYIY9Z3gvBYsZtPk1Y7OLn4LMKSYwz/view) |
| E1_dialogsum_simplexlora_lr0.002_s43 | V2D1 | 0.002 | 43 | NVIDIA GeForce RTX 4090 | ok | rougeL 39.38 | [E1_dialogsum_simplexlora_lr0.002_s43.jsonl](https://drive.google.com/file/d/11bflHcYolt3Va9AhnURgBkPvOEJ6lLC7/view) |
| E1_dialogsum_simplexlora_lr0.002_s44 | V2D2 | 0.002 | 44 | NVIDIA L40S | ok | rougeL 38.92 | [E1_dialogsum_simplexlora_lr0.002_s44.jsonl](https://drive.google.com/file/d/16jTD71yjndBrjADWOj6YCWwNqd9OCtGH/view) |
| E1_dolly_prefix_lr0.001_s42 | V2P1 | 0.001 | 42 | NVIDIA GeForce RTX 4090 | ok | token_f1 18.16 | [E1_dolly_prefix_lr0.001_s42.jsonl](https://drive.google.com/file/d/1R9k1PlW6wTE2imd_QZl4U2OFDYmXU7pg/view) |
| E1_dolly_prefix_lr0.001_s43 | V2P1 | 0.001 | 43 | NVIDIA GeForce RTX 4090 | ok | token_f1 19.60 | [E1_dolly_prefix_lr0.001_s43.jsonl](https://drive.google.com/file/d/1OZXn_0RLCnn_LgbMBCh83OqeI15KNtMM/view) |
| E1_dolly_prefix_lr0.001_s44 | V2P1 | 0.001 | 44 | NVIDIA GeForce RTX 4090 | ok | token_f1 18.22 | [E1_dolly_prefix_lr0.001_s44.jsonl](https://drive.google.com/file/d/1K0dow-dXB744TS--pOEKTUr-mjc0_xHE/view) |
| E1_dolly_prefix_lr0.01_s42 | H4 | 0.01 | 42 | NVIDIA GeForce RTX 4090 | guard_failed | the loss did not go down (start 2.2120, end 6.1126) | E1_dolly_prefix_lr0.01_s42.jsonl |
| E1_dolly_prefix_lr0.01_s43 | H4 | 0.01 | 43 | NVIDIA GeForce RTX 4090 | guard_failed | the loss did not go down (start 2.1350, end 2.1919) | E1_dolly_prefix_lr0.01_s43.jsonl |
| E1_dolly_prefix_lr0.01_s44 | H4 | 0.01 | 44 | NVIDIA GeForce RTX 4090 | guard_failed | the loss did not go down (start 1.9172, end 3.8667) | E1_dolly_prefix_lr0.01_s44.jsonl |

### Slot counts (scheduled = executed)

| plan | scheduled | executed | ok | not runnable |
|---|---|---|---|---|
| H1 | 15 | 15 | 15 | 0 |
| H2 | 3 | 3 | 3 | 0 |
| H3 | 28 | 28 | 28 | 0 |
| H4 | 43 | 43 | 43 | 0 |
| H5 | 10 | 10 | 10 | 0 |
| H6 | 10 | 10 | 10 | 0 |
| H7 | 9 | 9 | 9 | 0 |
| H8 | 30 | 30 | 30 | 0 |
| H9a | 10 | 10 | 10 | 0 |
| H9b | 12 | 12 | 12 | 0 |
| H9c | 9 | 9 | 9 | 0 |
| H9d | 63 | 63 | 61 | 0 |
| H9e | 37 | 37 | 37 | 0 |

## 2. Scores recomputed from the saved prediction files

Every ok training run with a test score: **266 runs; MATCH: 266**. Full table: `recompute.csv`.
Classification: Macro-F1 from the answers with the project's label mapping. Extraction: token F1. Summaries and molecules: ROUGE-L (best over references).

| run_id | metric | logged | recomputed | diff |
|---|---|---|---|---|
| SMOKE_dolly_lora_ep4_le16_lt64_lr0.001_s42 | token_f1 | 25.1335 | 25.1335 | 0.0 |
| SMOKE_dialogsum_lora_ep4_le16_lt64_lr0.001_s42 | rougeL | 18.8695 | 18.8695 | 0.0 |
| SMOKE_chebi_lora_ep4_le16_lt64_lr0.001_s42 | rougeL | 4.6713 | 4.6713 | 0.0 |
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
| E1_dolly_dora_lr0.001_s44 | token_f1 | 42.6554 | 42.6554 | 0.0 |
| E1_dolly_dora_lr0.001_s42 | token_f1 | 44.8234 | 44.8234 | 0.0 |
| E1_dolly_qlora_lr0.001_s42 | token_f1 | 41.3724 | 41.3724 | 0.0 |
| E1_dolly_dora_lr0.001_s43 | token_f1 | 42.0164 | 42.0164 | 0.0 |
| E1_dolly_qlora_lr0.001_s44 | token_f1 | 42.2689 | 42.2689 | 0.0 |
| E1_dolly_simplexlora_lr0.002_s44 | token_f1 | 44.7487 | 44.7487 | 0.0 |
| E1_dolly_simplexlora_lr0.002_s42 | token_f1 | 42.5774 | 42.5774 | 0.0 |
| E1_dolly_qlora_lr0.001_s43 | token_f1 | 41.8379 | 41.8379 | 0.0 |
| E1_dolly_prompt_lr0.003_s44 | token_f1 | 21.4331 | 21.4331 | 0.0 |
| E1_dolly_prompt_lr0.003_s42 | token_f1 | 21.0006 | 21.0006 | 0.0 |
| E1_dolly_ptuning_lr0.03_s42 | token_f1 | 36.3747 | 36.3747 | 0.0 |
| E1_dolly_simplexlora_lr0.002_s43 | token_f1 | 46.3581 | 46.3581 | 0.0 |
| E1_dolly_adapter_lr0.0005_s42 | token_f1 | 40.3959 | 40.3959 | 0.0 |
| E1_dolly_ptuning_lr0.03_s44 | token_f1 | 39.4947 | 39.4947 | 0.0 |
| E1_dolly_adapter_lr0.0005_s44 | token_f1 | 44.2396 | 44.2396 | 0.0 |
| E1_dolly_prompt_lr0.003_s43 | token_f1 | 21.4714 | 21.4714 | 0.0 |
| E1_dolly_ptuning_lr0.03_s43 | token_f1 | 38.7837 | 38.7837 | 0.0 |
| E1_dolly_ia3_lr0.01_s42 | token_f1 | 43.2691 | 43.2691 | 0.0 |
| E1_dolly_lora_prefix_lr0.001_s42 | token_f1 | 17.4685 | 17.4685 | 0.0 |
| E1_dolly_ia3_lr0.01_s44 | token_f1 | 42.7211 | 42.7211 | 0.0 |
| E1_dolly_adapter_lr0.0005_s43 | token_f1 | 45.1642 | 45.1642 | 0.0 |
| E1_dolly_ia3_lr0.01_s43 | token_f1 | 41.8787 | 41.8787 | 0.0 |
| E1_dolly_lora_prefix_lr0.001_s44 | token_f1 | 18.1563 | 18.1563 | 0.0 |
| E1_dolly_lora_adapter_lr0.001_s44 | token_f1 | 48.3692 | 48.3692 | 0.0 |
| E1_dolly_lora_ah_lr0.002_s44 | token_f1 | 40.4524 | 40.4524 | 0.0 |
| E1_dolly_lora_adapter_lr0.001_s42 | token_f1 | 46.9137 | 46.9137 | 0.0 |
| E1_dolly_lora_ah_lr0.002_s42 | token_f1 | 42.0213 | 42.0213 | 0.0 |
| E1_dolly_prefix_ah_lr0.001_s42 | token_f1 | 18.3072 | 18.3072 | 0.0 |
| E1_dolly_lora_prefix_lr0.001_s43 | token_f1 | 19.9763 | 19.9763 | 0.0 |
| E1_dolly_lora_adapter_lr0.001_s43 | token_f1 | 44.9880 | 44.9880 | 0.0 |
| E1_dolly_prefix_ah_lr0.001_s44 | token_f1 | 19.7596 | 19.7596 | 0.0 |
| E1_dolly_lora_ah_lr0.002_s43 | token_f1 | 43.4981 | 43.4981 | 0.0 |
| E1_dolly_prefix_ah_lr0.001_s43 | token_f1 | 17.2197 | 17.2197 | 0.0 |
| E1_dialogsum_simplexlora_lr0.002_s42 | rougeL | 38.9888 | 38.9888 | 0.0 |
| E1_dialogsum_ia3_lr0.01_s42 | rougeL | 38.2393 | 38.2393 | 0.0 |
| E1_dialogsum_adapter_lr0.0005_s42 | rougeL | 39.4622 | 39.4622 | 0.0 |
| E1_dolly_prefix_lr0.001_s42 | token_f1 | 18.1628 | 18.1628 | 0.0 |
| E1_dolly_prefix_lr0.003_s42 | token_f1 | 17.2632 | 17.2632 | 0.0 |
| E1_dialogsum_prefix_lr0.001_s42 | rougeL | 21.2404 | 21.2404 | 0.0 |
| E1_dialogsum_full_ft_lr0.0003_s44 | rougeL | 40.4733 | 40.4733 | 0.0 |
| E1_dialogsum_prefix_lr0.003_s42 | rougeL | 21.1677 | 21.1677 | 0.0 |
| E1_chebi_prefix_lr0.003_s42 | rougeL | 16.8878 | 16.8878 | -3.552713 |
| E1_chebi_prefix_lr0.001_s42 | rougeL | 10.9028 | 10.9028 | 0.0 |
| E1_dialogsum_lora_lr0.001_s44 | rougeL | 38.7802 | 38.7802 | 0.0 |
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
| E1_chebi_full_ft_lr0.0003_s44 | rougeL | 39.6402 | 39.6402 | 7.1054273 |
| E1_chebi_lora_lr0.001_s44 | rougeL | 19.5212 | 19.5212 | 3.5527136 |
| E1_chebi_full_ft_lr0.0003_s43 | rougeL | 39.8620 | 39.8620 | 0.0 |
| E1_chebi_dora_lr0.001_s44 | rougeL | 14.8534 | 14.8534 | 1.7763568 |
| E2_chebi_lora_r4_lr0.001_s42 | rougeL | 7.6399 | 7.6399 | -1.776356 |
| E1_chebi_lora_lr0.001_s43 | rougeL | 17.8548 | 17.8548 | -3.552713 |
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
| E1_chebi_ia3_lr0.01_s43 | rougeL | 30.0897 | 30.0897 | 3.5527136 |
| E1_chebi_prompt_lr0.003_s43 | rougeL | 0.8691 | 0.8691 | -2.220446 |
| E1_chebi_prefix_lr0.003_s43 | rougeL | 13.1490 | 13.1490 | 1.7763568 |
| E1_dialogsum_prefix_ah_lr0.001_s42 | rougeL | 33.3435 | 33.3435 | 0.0 |
| E1_dialogsum_lora_ah_lr0.002_s42 | rougeL | 39.5802 | 39.5802 | 0.0 |
| E1_dialogsum_lora_adapter_lr0.001_s42 | rougeL | 40.0326 | 40.0326 | 0.0 |
| E1_dialogsum_lora_prefix_lr0.001_s42 | rougeL | 33.2399 | 33.2399 | 0.0 |
| E1_chebi_ptuning_lr0.03_s42 | rougeL | 9.7206 | 9.7206 | 0.0 |
| E1_chebi_lora_prefix_lr0.001_s42 | rougeL | 35.3159 | 35.3159 | 0.0 |
| E1_chebi_lora_adapter_lr0.001_s42 | rougeL | 36.3922 | 36.3922 | 1.4210854 |
| E1_chebi_lora_ah_lr0.002_s42 | rougeL | 34.7305 | 34.7305 | 0.0 |
| E1_chebi_prefix_ah_lr0.001_s42 | rougeL | 35.0286 | 35.0286 | -7.105427 |
| E5_sentfin_full_ft_min200_n32_lr0.0003_s42 | macro_f1 | 66.6483 | 66.6483 | 0.0 |
| E5_sentfin_full_ft_min200_n32_lr0.0003_s43 | macro_f1 | 71.4766 | 71.4766 | 0.0 |
| E5_sentfin_full_ft_min200_n32_lr0.0003_s44 | macro_f1 | 69.5475 | 69.5475 | 0.0 |
| E5_sentfin_lora_min200_n32_lr0.001_s42 | macro_f1 | 68.6395 | 68.6395 | 0.0 |
| E5_sentfin_lora_min200_n32_lr0.001_s43 | macro_f1 | 70.6549 | 70.6549 | 0.0 |
| E5_sentfin_lora_min200_n32_lr0.001_s44 | macro_f1 | 68.2113 | 68.2113 | 0.0 |
| E5_sentfin_prefix_min200_n32_lr0.003_s42 | macro_f1 | 42.8202 | 42.8202 | 0.0 |
| E5_sentfin_prefix_min200_n32_lr0.003_s43 | macro_f1 | 45.5902 | 45.5902 | 0.0 |
| E5_sentfin_prefix_min200_n32_lr0.003_s44 | macro_f1 | 49.2002 | 49.2002 | 0.0 |
| E5_sentfin_prompt_min200_n32_lr0.003_s42 | macro_f1 | 42.7363 | 42.7363 | 0.0 |
| E5_sentfin_prompt_min200_n32_lr0.003_s43 | macro_f1 | 42.7363 | 42.7363 | 0.0 |
| E5_sentfin_prompt_min200_n32_lr0.003_s44 | macro_f1 | 42.8807 | 42.8807 | 0.0 |
| E5_sentfin_adapter_min200_n32_lr0.0005_s42 | macro_f1 | 65.8060 | 65.8060 | 0.0 |
| E5_sentfin_adapter_min200_n32_lr0.0005_s43 | macro_f1 | 66.5572 | 66.5572 | 0.0 |
| E5_sentfin_adapter_min200_n32_lr0.0005_s44 | macro_f1 | 70.1727 | 70.1727 | 0.0 |
| E5_sentfin_ia3_min200_n32_lr0.01_s42 | macro_f1 | 65.4501 | 65.4501 | 0.0 |
| E5_sentfin_ia3_min200_n32_lr0.01_s43 | macro_f1 | 69.5666 | 69.5666 | 0.0 |
| E5_sentfin_ia3_min200_n32_lr0.01_s44 | macro_f1 | 67.8647 | 67.8647 | 0.0 |
| E5_sentfin_simplexlora_min200_n32_lr0.002_s42 | macro_f1 | 64.5639 | 64.5639 | 0.0 |
| E5_sentfin_simplexlora_min200_n32_lr0.002_s43 | macro_f1 | 70.2416 | 70.2416 | 0.0 |
| E5_sentfin_simplexlora_min200_n32_lr0.002_s44 | macro_f1 | 68.1730 | 68.1730 | 0.0 |
| E5_sentfin_full_ft_min200_n128_lr0.0003_s42 | macro_f1 | 72.1424 | 72.1424 | 0.0 |
| E5_sentfin_full_ft_min200_n128_lr0.0003_s43 | macro_f1 | 71.1463 | 71.1463 | 0.0 |
| E5_sentfin_full_ft_min200_n128_lr0.0003_s44 | macro_f1 | 72.2161 | 72.2161 | 0.0 |
| E5_sentfin_lora_min200_n128_lr0.001_s42 | macro_f1 | 70.4486 | 70.4486 | 0.0 |
| E5_sentfin_lora_min200_n128_lr0.001_s43 | macro_f1 | 71.3423 | 71.3423 | 0.0 |
| E5_sentfin_lora_min200_n128_lr0.001_s44 | macro_f1 | 71.1571 | 71.1571 | 0.0 |
| E5_sentfin_prefix_min200_n128_lr0.003_s42 | macro_f1 | 44.2960 | 44.2960 | 0.0 |
| E5_sentfin_prefix_min200_n128_lr0.003_s43 | macro_f1 | 50.9796 | 50.9796 | 0.0 |
| E5_sentfin_prefix_min200_n128_lr0.003_s44 | macro_f1 | 50.4130 | 50.4130 | 0.0 |
| E5_sentfin_prompt_min200_n128_lr0.003_s42 | macro_f1 | 42.8034 | 42.8034 | 0.0 |
| E5_sentfin_prompt_min200_n128_lr0.003_s44 | macro_f1 | 42.8708 | 42.8708 | 0.0 |
| E5_sentfin_adapter_min200_n128_lr0.0005_s42 | macro_f1 | 67.1325 | 67.1325 | 0.0 |
| E5_sentfin_adapter_min200_n128_lr0.0005_s43 | macro_f1 | 68.1716 | 68.1716 | 0.0 |
| E5_sentfin_adapter_min200_n128_lr0.0005_s44 | macro_f1 | 72.6788 | 72.6788 | 0.0 |
| E5_sentfin_ia3_min200_n128_lr0.01_s42 | macro_f1 | 68.5658 | 68.5658 | 0.0 |
| E5_sentfin_ia3_min200_n128_lr0.01_s43 | macro_f1 | 67.6520 | 67.6520 | 0.0 |
| E5_sentfin_ia3_min200_n128_lr0.01_s44 | macro_f1 | 70.3609 | 70.3609 | 0.0 |
| E5_sentfin_simplexlora_min200_n128_lr0.002_s42 | macro_f1 | 71.4267 | 71.4267 | 0.0 |
| E5_sentfin_simplexlora_min200_n128_lr0.002_s43 | macro_f1 | 70.4748 | 70.4748 | 0.0 |
| E5_sentfin_simplexlora_min200_n128_lr0.002_s44 | macro_f1 | 71.0122 | 71.0122 | 0.0 |
| E5_sentfin_full_ft_min200_n512_lr0.0003_s42 | macro_f1 | 75.1695 | 75.1695 | 0.0 |
| E5_sentfin_full_ft_min200_n512_lr0.0003_s43 | macro_f1 | 76.7930 | 76.7930 | 0.0 |
| E5_sentfin_full_ft_min200_n512_lr0.0003_s44 | macro_f1 | 76.5126 | 76.5126 | 0.0 |
| E5_sentfin_lora_min200_n512_lr0.001_s42 | macro_f1 | 69.7176 | 69.7176 | 0.0 |
| E5_sentfin_lora_min200_n512_lr0.001_s43 | macro_f1 | 70.0224 | 70.0224 | 0.0 |
| E5_sentfin_lora_min200_n512_lr0.001_s44 | macro_f1 | 71.7143 | 71.7143 | 0.0 |
| E5_sentfin_prefix_min200_n512_lr0.003_s42 | macro_f1 | 66.3998 | 66.3998 | 0.0 |
| E5_sentfin_prefix_min200_n512_lr0.003_s43 | macro_f1 | 48.7186 | 48.7186 | 0.0 |
| E5_sentfin_prefix_min200_n512_lr0.003_s44 | macro_f1 | 42.2565 | 42.2565 | 0.0 |
| E5_sentfin_prompt_min200_n512_lr0.003_s43 | macro_f1 | 42.8609 | 42.8609 | 0.0 |
| E5_sentfin_prompt_min200_n512_lr0.003_s44 | macro_f1 | 42.8034 | 42.8034 | 0.0 |
| E5_sentfin_adapter_min200_n512_lr0.0005_s42 | macro_f1 | 73.0699 | 73.0699 | 0.0 |
| E5_sentfin_adapter_min200_n512_lr0.0005_s43 | macro_f1 | 72.8584 | 72.8584 | 0.0 |
| E5_sentfin_adapter_min200_n512_lr0.0005_s44 | macro_f1 | 74.2899 | 74.2899 | 0.0 |
| E5_sentfin_ia3_min200_n512_lr0.01_s42 | macro_f1 | 69.8950 | 69.8950 | 0.0 |
| E5_sentfin_ia3_min200_n512_lr0.01_s43 | macro_f1 | 71.2184 | 71.2184 | 0.0 |
| E5_sentfin_ia3_min200_n512_lr0.01_s44 | macro_f1 | 71.9008 | 71.9008 | 0.0 |
| E5_sentfin_simplexlora_min200_n512_lr0.002_s42 | macro_f1 | 72.8707 | 72.8707 | 0.0 |
| E5_sentfin_simplexlora_min200_n512_lr0.002_s43 | macro_f1 | 72.0232 | 72.0232 | 0.0 |
| E5_sentfin_simplexlora_min200_n512_lr0.002_s44 | macro_f1 | 73.6575 | 73.6575 | 0.0 |
| E1_dialogsum_ptuning_lr0.03_s43 | rougeL | 36.9647 | 36.9647 | 0.0 |
| E1_dialogsum_lora_prefix_lr0.001_s43 | rougeL | 34.2162 | 34.2162 | 0.0 |
| E1_dialogsum_lora_adapter_lr0.001_s43 | rougeL | 40.4406 | 40.4406 | 0.0 |
| E1_dialogsum_lora_ah_lr0.002_s43 | rougeL | 39.8236 | 39.8236 | 0.0 |
| E1_dialogsum_prefix_ah_lr0.001_s43 | rougeL | 33.4530 | 33.4530 | 0.0 |
| E1_chebi_ptuning_lr0.03_s43 | rougeL | 8.8964 | 8.8964 | -1.776356 |
| E1_chebi_lora_prefix_lr0.001_s43 | rougeL | 32.0887 | 32.0887 | 0.0 |
| E1_chebi_lora_adapter_lr0.001_s43 | rougeL | 36.2354 | 36.2354 | -7.105427 |
| E1_chebi_lora_ah_lr0.002_s43 | rougeL | 28.9244 | 28.9244 | 0.0 |
| E1_chebi_prefix_ah_lr0.001_s43 | rougeL | 33.1527 | 33.1527 | -7.105427 |
| E1_dialogsum_ptuning_lr0.03_s44 | rougeL | 35.9908 | 35.9908 | 0.0 |
| E1_dialogsum_lora_prefix_lr0.001_s44 | rougeL | 34.1293 | 34.1293 | 0.0 |
| E1_dialogsum_lora_adapter_lr0.001_s44 | rougeL | 39.9698 | 39.9698 | 0.0 |
| E1_dialogsum_lora_ah_lr0.002_s44 | rougeL | 39.4824 | 39.4824 | 0.0 |
| E1_dialogsum_prefix_ah_lr0.001_s44 | rougeL | 33.4173 | 33.4173 | 0.0 |
| E1_chebi_ptuning_lr0.03_s44 | rougeL | 7.5096 | 7.5096 | 8.8817841 |
| E1_chebi_lora_prefix_lr0.001_s44 | rougeL | 33.0995 | 33.0995 | 0.0 |
| E1_chebi_lora_adapter_lr0.001_s44 | rougeL | 35.7482 | 35.7482 | 0.0 |
| E1_chebi_lora_ah_lr0.002_s44 | rougeL | 30.0207 | 30.0207 | -7.105427 |
| E1_chebi_prefix_ah_lr0.001_s44 | rougeL | 26.7777 | 26.7777 | 7.1054273 |
| E2_sentfin_lora_r1_lr0.001_s42 | macro_f1 | 75.0925 | 75.0925 | 0.0 |
| E2_sentfin_lora_r4_lr0.001_s42 | macro_f1 | 78.5232 | 78.5232 | 0.0 |
| E2_sentfin_lora_r16_lr0.001_s42 | macro_f1 | 83.3518 | 83.3518 | 0.0 |
| E2_sentfin_lora_r64_lr0.001_s42 | macro_f1 | 83.9673 | 83.9673 | 0.0 |
| E3_sentfin_qlora_r4_lr0.001_s42 | macro_f1 | 79.6018 | 79.6018 | 0.0 |
| E3_sentfin_qlora_r16_lr0.001_s42 | macro_f1 | 82.6319 | 82.6319 | 0.0 |
| E4_sentfin_prefix_vt5_lr0.003_s42 | macro_f1 | 65.7216 | 65.7216 | 0.0 |
| E4_sentfin_prefix_vt50_lr0.003_s42 | macro_f1 | 51.8568 | 51.8568 | 0.0 |
| E4_sentfin_prefix_vt100_lr0.003_s42 | macro_f1 | 63.7710 | 63.7710 | 0.0 |
| E4_sentfin_prompt_vt5_lr0.003_s42 | macro_f1 | 42.8535 | 42.8535 | 0.0 |
| E4_sentfin_prompt_vt50_lr0.003_s42 | macro_f1 | 57.4568 | 57.4568 | 0.0 |
| E4_sentfin_prompt_vt100_lr0.003_s42 | macro_f1 | 57.8178 | 57.8178 | 0.0 |
| E4_sentfin_ptuning_vt5_lr0.03_s42 | macro_f1 | 70.4528 | 70.4528 | 0.0 |
| E4_sentfin_ptuning_vt50_lr0.03_s42 | macro_f1 | 70.3002 | 70.3002 | 0.0 |
| E4_sentfin_ptuning_vt100_lr0.03_s42 | macro_f1 | 70.0934 | 70.0934 | 0.0 |
| E1_sentfin_zero_shot_s42 | macro_f1 | 41.7142 | 41.7142 | 0.0 |
| E1_sentfin_full_ft_lr0.0003_s42 | macro_f1 | 85.3327 | 85.3327 | 0.0 |
| E1_sentfin_lora_lr0.001_s42 | macro_f1 | 81.2289 | 81.2289 | 0.0 |
| E1_sentfin_dora_lr0.001_s42 | macro_f1 | 81.6748 | 81.6748 | 0.0 |
| E1_sentfin_qlora_lr0.001_s42 | macro_f1 | 81.1700 | 81.1700 | 0.0 |
| E1_sentfin_simplexlora_lr0.002_s42 | macro_f1 | 82.8586 | 82.8586 | 0.0 |
| E1_sentfin_prefix_lr0.003_s42 | macro_f1 | 57.7673 | 57.7673 | 0.0 |
| E1_sentfin_prompt_lr0.003_s42 | macro_f1 | 47.9345 | 47.9345 | 0.0 |
| E1_sentfin_ptuning_lr0.03_s42 | macro_f1 | 71.6172 | 71.6172 | 0.0 |
| E1_sentfin_adapter_lr0.0005_s42 | macro_f1 | 84.3005 | 84.3005 | 0.0 |
| E1_sentfin_ia3_lr0.01_s42 | macro_f1 | 81.1404 | 81.1404 | 0.0 |
| E1_sentfin_lora_prefix_lr0.001_s42 | macro_f1 | 64.2242 | 64.2242 | 0.0 |
| E1_sentfin_lora_adapter_lr0.001_s42 | macro_f1 | 84.4232 | 84.4232 | 0.0 |
| E1_sentfin_lora_ah_lr0.002_s42 | macro_f1 | 83.6394 | 83.6394 | 0.0 |
| E1_sentfin_prefix_ah_lr0.001_s42 | macro_f1 | 69.4402 | 69.4402 | 0.0 |
| E1_sentfin_full_ft_lr0.0003_s43 | macro_f1 | 85.1923 | 85.1923 | 0.0 |
| E1_sentfin_lora_lr0.001_s43 | macro_f1 | 81.4583 | 81.4583 | 0.0 |
| E1_sentfin_dora_lr0.001_s43 | macro_f1 | 80.9711 | 80.9711 | 0.0 |
| E1_sentfin_qlora_lr0.001_s43 | macro_f1 | 81.5269 | 81.5269 | 0.0 |
| E1_sentfin_simplexlora_lr0.002_s43 | macro_f1 | 82.5290 | 82.5290 | 0.0 |
| E1_sentfin_prefix_lr0.003_s43 | macro_f1 | 62.4390 | 62.4390 | 0.0 |
| E1_sentfin_prompt_lr0.003_s43 | macro_f1 | 48.2292 | 48.2292 | 0.0 |
| E1_sentfin_ptuning_lr0.03_s43 | macro_f1 | 68.5214 | 68.5214 | 0.0 |
| E1_sentfin_adapter_lr0.0005_s43 | macro_f1 | 84.4322 | 84.4322 | 0.0 |
| E1_sentfin_ia3_lr0.01_s43 | macro_f1 | 82.2461 | 82.2461 | 0.0 |
| E1_sentfin_lora_prefix_lr0.001_s43 | macro_f1 | 23.6489 | 23.6489 | 0.0 |
| E1_sentfin_lora_adapter_lr0.001_s43 | macro_f1 | 85.1834 | 85.1834 | 0.0 |
| E1_sentfin_lora_ah_lr0.002_s43 | macro_f1 | 82.5412 | 82.5412 | 0.0 |
| E1_sentfin_prefix_ah_lr0.001_s43 | macro_f1 | 72.7031 | 72.7031 | 0.0 |
| E1_sentfin_full_ft_lr0.0003_s44 | macro_f1 | 86.0002 | 86.0002 | 0.0 |
| E1_sentfin_lora_lr0.001_s44 | macro_f1 | 82.1427 | 82.1427 | 0.0 |
| E1_sentfin_dora_lr0.001_s44 | macro_f1 | 81.8975 | 81.8975 | 0.0 |
| E1_sentfin_qlora_lr0.001_s44 | macro_f1 | 82.7127 | 82.7127 | 0.0 |
| E1_sentfin_simplexlora_lr0.002_s44 | macro_f1 | 82.8181 | 82.8181 | 0.0 |
| E1_sentfin_prefix_lr0.003_s44 | macro_f1 | 62.7788 | 62.7788 | 0.0 |
| E1_sentfin_prompt_lr0.003_s44 | macro_f1 | 48.2292 | 48.2292 | 0.0 |
| E1_sentfin_ptuning_lr0.03_s44 | macro_f1 | 68.2266 | 68.2266 | 0.0 |
| E1_sentfin_adapter_lr0.0005_s44 | macro_f1 | 84.9133 | 84.9133 | 0.0 |
| E1_sentfin_ia3_lr0.01_s44 | macro_f1 | 81.9481 | 81.9481 | 0.0 |
| E1_sentfin_lora_prefix_lr0.001_s44 | macro_f1 | 70.3046 | 70.3046 | 0.0 |
| E1_sentfin_lora_adapter_lr0.001_s44 | macro_f1 | 86.0620 | 86.0620 | 0.0 |
| E1_sentfin_lora_ah_lr0.002_s44 | macro_f1 | 83.4759 | 83.4759 | 0.0 |
| E1_sentfin_prefix_ah_lr0.001_s44 | macro_f1 | 68.4443 | 68.4443 | 0.0 |

## 3. Forced re-training for the forgetting probes

The full fine-tuning models of Dolly, DialogSum and ChEBI-20 (seed 42) were not stored (294 MB each), so pod v4-fg re-trained them with the same code, config and seed before the forgetting probes. Those re-trainings share their run_id with the reported run, so they are not in runs_final_v4.jsonl; the reported scores stay the original ones.

## 4. Excluded or replaced runs, and why

| run_id | what happened | how it is counted |
|---|---|---|
| E1_dolly_prefix_lr0.01_s42 | executed; the loss did not go down (start 2.2120, end 6.1126) | executed and diverged at lr 0.01; the slot is reported with the lr 0.003 run |
| E1_dolly_prefix_lr0.01_s43 | executed; the loss did not go down (start 2.1350, end 2.1919) | executed and diverged at lr 0.01; the slot is reported with the lr 0.003 run |
| E1_dolly_prefix_lr0.01_s44 | executed; the loss did not go down (start 1.9172, end 3.8667) | executed and diverged at lr 0.01; the slot is reported with the lr 0.003 run |
| E1_dialogsum_prefix_lr0.01_s42 | executed; the loss did not go down (start 1.9841, end 3.0027) | executed and diverged at lr 0.01; the slot is reported with the lr 0.003 run |
| E1_chebi_prefix_lr0.01_s42 | executed; the loss did not go down (start 3.0719, end 4.0216) | executed and diverged at lr 0.01; the slot is reported with the lr 0.003 run |
| E5_sentfin_prompt_min200_n128_lr0.003_s43, E5_sentfin_prompt_min200_n512_lr0.003_s42 | executed; training loss did not go down (guard) | reported as guard_failed; the low-data mean for those Prompt-Tuning cells uses the remaining seeds |
| E1_*_prefix_lr0.001_* (9 runs) | executed; the alternative learning rate in the prefix lr 0.001 vs 0.003 comparison | kept in runs.jsonl, not reported (0.003 had the better mean validation score) |
| H8 speed runs whose trained model file was not on the pod | timed with an untrained model of identical architecture | speed does not depend on weight values; labelled STAND-IN in the pod log |

