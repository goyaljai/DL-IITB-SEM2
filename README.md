# Exploring Low-Resource Adaptation of Flan-T5-Small

IITB DL, Sem 2

Compare adaptation methods on a **Flan-T5-small (77M)** backbone:

- **RQ1 (curves):** How do eight method arms trade trainable-parameter count against performance across three skills (classification, extraction, summarization)?
- **RQ2 (quantization):** Does 4-bit NF4 quantization of the frozen backbone (QLoRA) change the answer?
- **RQ3 (breaking point):** On a far-domain task (text→SMILES, ChEBI-20), do parameter-efficient methods fail, with full fine-tuning as the needed alternative (referenced from the MolT5 paper)?

## Repo layout

```
core/                     the engine — all code and run artifacts
  src/
    data/loaders.py         4 datasets -> text-to-text (input_text / target_text)
    methods/peft_factory.py 8 arms: fullft, lora, qlora, prefix, prompt, ptuning,
                            adapter (custom Pfeiffer), simplexlora (port pending)
    train.py                config-driven trainer; appends one row to results/results.csv
    eval.py                 Macro-F1 / EM+token-F1 / ROUGE-L / RDKit validity+exact
    costlog.py              trainable params, peak GPU GB, sec/epoch, latency
  configs/                  yaml per run (smoke + matrix + chebi ladder)
  scripts/                  make_configs.py, run_matrix.sh, make_notebooks.py
  results/                  results.csv — one row per run (fixed schema)
peft_comparison.ipynb     overview notebook (datasets, budgets, matrix, curves)
full_finetuning/fullft.ipynb    per-arm notebooks: configs, runs, results,
lora/lora.ipynb                 and the params-vs-metric curve for that arm
qlora/qlora.ipynb
prefix_tuning/prefix.ipynb
prompt_tuning/prompt.ipynb
p_tuning/ptuning.ipynb
adapter/adapter.ipynb
simplexlora/simplexlora.ipynb
chebi20/chebi20_case_study.ipynb   RQ3: PEFT ladder + RDKit metrics + MolT5 reference
report.md / report.pdf    survey (9 techniques), 3 paper analyses, results, verdicts
TASKS.md                  live task board
```

## Running (on the VM)

```bash
source ~/venvs/peft/bin/activate          # venv lives on the /data disk
cd ~/DL-IITB-SEM2/core
python -m src.train --config configs/smoke_lora_dialogsum.yaml   # smoke (32 ex)
bash scripts/run_matrix.sh                # the full 8-arm matrix (idempotent)
```

Every run logs: trainable params, peak GPU memory, sec/epoch, generation latency, task metric.

## Compute

GCP `aosp-build-vm-a18` (g2-standard-8, 1x NVIDIA L4 23GB, Debian 13), driver 550.163.01,
torch 2.6.0+cu124, 100GB data disk at `/data` (venv + HF caches). **Git pushes happen only from the VM.**

## Hypotheses (from the paper analyses)

- **H1** SimplexLoRA's gain over LoRA is largest at r = 1–2.
- **H2** Prefix-Tuning is most competitive on small Dolly-IE and trails on DialogSum.
- **H3** LoRA is the most stable method across seeds (3 seeds at r in {1,2}).
