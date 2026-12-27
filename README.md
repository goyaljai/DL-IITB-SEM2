# Low-resource fine-tuning of FLAN-T5-small

IIT Bombay · Deep Learning and GenAI · Semester 2

[Test scores](#results) · [Run records](results/runs.jsonl) · [Rebuild the tables](5_results.ipynb) · [Experiment setup](#setup)

We compared 14 fine-tuning configurations on four tasks to see how closely small updates can match full fine-tuning. The backbone is FLAN-T5-small (76,961,152 weights).

**LoRA + Adapter** is the best parameter-efficient technique on all four tasks. It trains 877,056 weights (1.13% of the model) and keeps 94% of full fine-tuning's gain over zero-shot. It is within 1.3 points of full fine-tuning on SEntFiN, Dolly and DialogSum, and trails by 3.7 points on ChEBI-20 (molecular descriptions).

On Dolly-IE, LoRA + Adapter peaks at 7,097 MB of GPU memory against 8,128 MB for full fine-tuning, a 13% saving.

## Results

Test scores, mean ± sample standard deviation over seeds 42, 43 and 44 (higher is better). Metrics: Macro-F1 (SEntFiN), Token-F1 (Dolly-IE), ROUGE-L (DialogSum, best of three references, and ChEBI-20). These values come from `results/runs.jsonl`, which is also what notebook 5 uses. Use the [report script](make_report.py) and [results notebook](5_results.ipynb) to inspect speed, memory and forgetting.

| Method | SEntFiN | Dolly | DialogSum | ChEBI-20 |
|---|---:|---:|---:|---:|
| Zero-shot | 41.7 | 25.2 | 14.8 | 1.5 |
| Full fine-tuning | 86.4 ± 1.0 | 47.7 ± 0.9 | 40.7 ± 0.5 | 39.4 ± 1.1 |
| LoRA | 81.7 ± 0.8 | 43.8 ± 1.3 | 38.4 ± 0.4 | 29.1 ± 4.8 |
| DoRA | 81.7 ± 0.8 | 42.9 ± 0.5 | 38.4 ± 0.3 | 27.7 ± 8.2 |
| QLoRA | 81.7 ± 0.3 | 42.7 ± 0.3 | 38.5 ± 0.3 | 25.2 ± 6.4 |
| SimplexLoRA | 82.8 ± 0.2 | 45.0 ± 0.7 | 39.0 ± 0.5 | 28.1 ± 6.4 |
| Prefix-Tuning | 60.2 ± 2.3 | 17.8 ± 1.4 | 21.2 ± 1.5 | 15.7 ± 4.1 |
| Prompt-Tuning | 47.2 ± 0.4 | 21.0 ± 0.0 | 15.5 ± 0.4 | 0.8 ± 0.0 |
| P-Tuning | 72.2 ± 2.3 | 38.5 ± 1.5 | 36.0 ± 0.3 | 12.6 ± 0.6 |
| Bottleneck adapter | 84.0 ± 0.3 | 43.7 ± 1.2 | 39.2 ± 0.9 | 32.1 ± 0.4 |
| (IA)³ | 81.5 ± 0.2 | 43.7 ± 0.5 | 38.3 ± 0.3 | 30.0 ± 1.8 |
| LoRA + Prefix | 71.9 ± 0.2 | 19.4 ± 0.5 | 33.8 ± 0.3 | 31.6 ± 3.4 |
| LoRA + Adapter | 85.2 ± 0.3 | 46.4 ± 1.1 | 39.6 ± 0.6 | 35.7 ± 1.0 |
| LoRA (AdapterHub control) | 83.2 ± 0.7 | 44.2 ± 1.3 | 39.2 ± 0.7 | 28.8 ± 2.5 |
| Prefix (AdapterHub control) | 64.9 ± 8.5 | 17.9 ± 1.3 | 33.2 ± 0.3 | 31.0 ± 3.1 |

The [results notebook](5_results.ipynb) reconstructs the table from the run records. The reproduction check compares those records with the original authors’ published runs. The reported improvements are specific to this model and evaluation setup.

## Repository layout

- `1_data.ipynb` to `6_try_finetuned_models.ipynb`: the notebooks, run from this folder.
- `download_data.py`: downloads the four task datasets and the two extra evaluation sets into `data/`, and checks them against `data/sha256.json`.
- `project.py`, `train_seed42.py`, `train_full.py`: shared code and the training runs.
- `make_report.py`: builds the results report from `results/runs.jsonl`.
- `results/runs.jsonl`: one record per run (settings, trainable parameters, memory, time, test metrics).
- `published_runs.jsonl`: the original authors' runs, used by the reproduction check.
- `run_*.ps1`, `finalize.ps1` and similar: Windows helper scripts used during the runs.

## Setup

Tested with Python 3.12.10 and the versions in `requirements.txt`. The GPU runs used an NVIDIA GeForce RTX 5080 Laptop GPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download_data.py
jupyter lab
```

## Run order

1. `1_data.ipynb`: data preparation
2. `2_methods.ipynb`: model and fine-tuning methods
3. `3_simplexlora.ipynb`: SimplexLoRA rank search
4. `4_experiments.ipynb`: experiment runs
5. `5_results.ipynb`: tables and charts from `results/runs.jsonl`
6. `6_try_finetuned_models.ipynb`: reload checks and weight-delta checks

Notebook 5 rebuilds every table and chart in the report from `results/runs.jsonl`. The trained checkpoints are not in this repository.

## Licence

See `LICENSE`.
