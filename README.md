# Low-resource fine-tuning of FLAN-T5-small

IIT Bombay · Deep Learning and GenAI · Semester 2

We compared 14 fine-tuning configurations across four tasks to see how closely small updates could match full fine-tuning.

**LoRA + Adapter** gave us the highest average score among the parameter-efficient methods on each task. We updated 877,056 weights (1.13% of the adapted model). LoRA + Adapter came within one point of full fine-tuning on three tasks and trailed by 3.9 points on molecular descriptions.

On Dolly, training 1.13% of the weights saved about 13% of peak GPU memory. LoRA + Adapter used 7,086 MiB compared with 8,127 MiB for full fine-tuning.

## Experimental setup

We used FLAN-T5-small for every experiment. We fixed one learning rate per method across all four tasks and selected the best epoch on validation data.

| Dataset | Task | Training examples | Metric |
|---|---|---:|---|
| SEntFiN 1.0 | Classify sentiment toward a named entity in a financial headline | 4,000 | Macro-F1 |
| Dolly-15K | Extract requested facts from a passage | 950 | Token F1 |
| DialogSum | Summarize a conversation | 12,460 | ROUGE-L |
| ChEBI-20 | Describe a molecule from its SMILES string | 10,000 | ROUGE-L |

We grouped SEntFiN examples by headline before splitting so that entities from the same headline stayed together. We sampled 4,000 of the 11,458 training pairs and kept all 1,424 validation and 1,436 test pairs.

## Test scores

Each trained row shows the mean ± sample standard deviation across seeds 42, 43 and 44. Higher scores are better. For DialogSum, we used the best ROUGE-L match among three reference summaries.

| Method | SEntFiN | Dolly | DialogSum | ChEBI-20 |
|---|---:|---:|---:|---:|
| Zero-shot | 41.7 | 25.2 | 14.8 | 1.5 |
| Full fine-tuning | 85.5 ± 0.4 | 45.8 ± 1.2 | 40.9 ± 0.4 | 40.0 ± 0.4 |
| LoRA | 81.6 ± 0.5 | 43.0 ± 0.2 | 38.7 ± 0.2 | 21.2 ± 4.4 |
| DoRA | 81.5 ± 0.5 | 43.2 ± 1.5 | 38.6 ± 0.3 | 21.9 ± 7.0 |
| QLoRA | 81.8 ± 0.8 | 41.8 ± 0.4 | 38.7 ± 0.3 | 27.8 ± 4.5 |
| SimplexLoRA | 82.7 ± 0.2 | 44.6 ± 1.9 | 39.1 ± 0.2 | 31.3 ± 2.6 |
| Prefix-Tuning | 61.0 ± 2.8 | 17.7 ± 0.4 | 21.6 ± 1.6 | 14.4 ± 2.2 |
| Prompt-Tuning | 48.1 ± 0.2 | 21.3 ± 0.3 | 15.0 ± 0.5 | 0.9 ± 0.0 |
| P-Tuning | 69.5 ± 1.9 | 38.2 ± 1.6 | 36.4 ± 0.5 | 8.7 ± 1.1 |
| Bottleneck adapter | 84.5 ± 0.3 | 43.3 ± 2.5 | 39.6 ± 0.2 | 33.0 ± 3.3 |
| (IA)³ | 81.8 ± 0.6 | 42.6 ± 0.7 | 38.3 ± 0.3 | 30.1 ± 0.2 |
| LoRA + Prefix | 52.7 ± 25.4 | 18.5 ± 1.3 | 33.9 ± 0.5 | 33.5 ± 1.7 |
| LoRA + Adapter | 85.2 ± 0.8 | 46.8 ± 1.7 | 40.1 ± 0.3 | 36.1 ± 0.3 |
| LoRA (AdapterHub control) | 83.2 ± 0.6 | 42.0 ± 1.5 | 39.6 ± 0.2 | 31.2 ± 3.1 |
| Prefix (AdapterHub control) | 70.2 ± 2.2 | 18.4 ± 1.3 | 33.4 ± 0.1 | 31.7 ± 4.3 |

LoRA + Adapter scored 0.96 points above full fine-tuning on Dolly. With only three seeds, we treat that lead as preliminary. We also used different parameter budgets across methods, so the comparison cannot isolate the effect of combining LoRA and adapters.

## Notebooks

[Data](1_data.ipynb) · [Methods](2_methods.ipynb) · [SimplexLoRA](3_simplexlora.ipynb) · [Experiments](4_experiments.ipynb) · [Results with saved outputs](5_results_executed_v4.ipynb)

We saved the tables and charts in the executed results notebook. The analysis uses local runs from `results/runs.jsonl` when present. Otherwise it reads [the original experiment metrics](published_runs.jsonl). The repository does not include trained checkpoints.

## Data

[Dataset sources](data/README.md) and checksums are stored in `data/`. The first notebook downloads missing source files there. We cache processed splits separately in `data_cache/`.
