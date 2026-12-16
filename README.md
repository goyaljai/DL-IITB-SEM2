# Low-resource fine-tuning of FLAN-T5-small

IIT Bombay · Deep Learning and GenAI · Semester 2

We compared 14 fine-tuning configurations across four tasks to see how closely small updates could match full fine-tuning.

**LoRA + Adapter** gave us the highest average score among the parameter-efficient methods on each task. We updated 877,056 weights (1.13% of the adapted model). LoRA + Adapter came within one point of full fine-tuning on three tasks and trailed by 3.9 points on molecular descriptions.

## Selected results

| Method | SEntFiN | Dolly | DialogSum | ChEBI-20 |
|---|---:|---:|---:|---:|
| Zero-shot | 41.7 | 25.2 | 14.8 | 1.5 |
| Full fine-tuning | 85.5 | 45.8 | 40.9 | 40.0 |
| LoRA | 81.6 | 43.0 | 38.7 | 21.2 |
| Prefix-Tuning | 61.0 | 17.7 | 21.6 | 14.4 |
| (IA)³ | 81.8 | 42.6 | 38.3 | 30.1 |
| Bottleneck adapter | 84.5 | 43.3 | 39.6 | 33.0 |
| SimplexLoRA | 82.7 | 44.6 | 39.1 | 31.3 |
| LoRA + Adapter | 85.2 | 46.8 | 40.1 | 36.1 |

We report mean test scores over three seeds for each trained method. We evaluated the frozen model once. SEntFiN uses macro-F1, Dolly uses token F1, and DialogSum and ChEBI-20 use ROUGE-L. Compare scores within each column.

On Dolly, training 1.13% of the weights saved about 13% of peak GPU memory. LoRA + Adapter used 7,086 MiB compared with 8,127 MiB for full fine-tuning.

[All results and experimental setup](sentfin_v4/README.md) · [Executed results notebook](sentfin_v4/5_results_executed_v4.ipynb)
