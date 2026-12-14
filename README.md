# Exploring Low-Resource Adaptation of Flan-T5-Small

**Group Teal** — Aman (x3ams289), Jai (x3jag871), Udit (x3uda497), Mihir (x3mir324)
IITB DL, Sem 2

Compare parameter-efficient adaptation methods on a frozen **Flan-T5-small (77M)** backbone:

- **RQ1 (curves):** How do Prefix-Tuning, LoRA, SimplexLoRA and QLoRA trade trainable-parameter count against performance across three different skills?
- **RQ2 (quantization):** Does 4-bit NF4 quantization of the frozen backbone (QLoRA) preserve the answer?
- **RQ3 (breaking point):** On a far-domain task (text→SMILES, ChEBI-20), do the PEFT methods fail — i.e. is full fine-tuning *needed* (referenced from the MolT5 paper, not run by us)?

## Methods

| Method | What is trained | Knob |
|---|---|---|
| Prefix-Tuning (Li & Liang, 2021) | K/V prefix vectors, every layer | prefix length L (matched budgets ⇒ short L) |
| LoRA (Hu et al., 2021) | low-rank ΔW = BA on q,v | rank r ∈ {1, 2, 4, 8} |
| SimplexLoRA ([arXiv 2510.08177](https://arxiv.org/abs/2510.08177)) | LoRA + learned per-layer rank allocation | start rank r0 (ported from the official DeBERTa/BART code) |
| QLoRA (Dettmers et al., 2023) | LoRA on a 4-bit NF4 frozen backbone | same ranks as LoRA |

**Matched budgets:** LoRA(q,v on all 18 attention stacks) ≈ 36.9K params per unit of rank; prefix L ≈ 12.3K·L params ⇒ matched L ≈ 3–24.

## Datasets

| Dataset | Task | Metric | Source |
|---|---|---|---|
| Financial PhraseBank (50agree, 4,846) | classification | Macro-F1 | `takala/financial_phrasebank` (zip) |
| Dolly-15K, IE subset (~1.5K) | extraction | EM / token-F1 | `databricks/databricks-dolly-15k` |
| DialogSum (12,460/500/500) | summarization | ROUGE-L | `knkarthick/dialogsum` |
| ChEBI-20 (~26.4K) — case study | text→SMILES | validity %, exact match (RDKit) | [blender-nlp/MolT5](https://github.com/blender-nlp/MolT5) |

## Repo layout

```
configs/          one yaml per run (method, dataset, rank/L, lr, seed, gen settings)
src/
  data/loaders.py       all 4 datasets -> text-to-text (input_text / target_text)
  methods/peft_factory.py   LoRA / QLoRA / Prefix / full-FT model builders (SimplexLoRA: port pending)
  train.py              config-driven trainer; appends one row to results/results.csv
  eval.py               Macro-F1 / EM+token-F1 / ROUGE-L / RDKit validity+exact-match
  costlog.py            trainable params, peak GPU GB, sec/epoch, generation latency
results/          results.csv (one row per run)
report.md / report.pdf   skeleton report (branch jai), results slotted in as runs complete
```

## Running

```bash
source ~/venvs/peft/bin/activate          # venv lives on the /data disk
cd ~/DL-IITB-SEM2
python -m src.train --config configs/smoke_lora_dialogsum.yaml   # 32-example smoke test
python -m src.train --config configs/lora_r8_dialogsum.yaml      # a real run
```

Every run logs: trainable params, peak GPU memory, sec/epoch, generation latency, and the task metric.

## Compute

GCP `aosp-build-vm-a18` (g2-standard-8, 1× NVIDIA L4 23GB, Debian 13), driver 550.163.01,
100GB data disk at `/data` (venv + HF caches). **Git pushes happen only from the VM.**

## Hypotheses (from the paper analyses)

- **H1** SimplexLoRA's gain over LoRA is largest at r = 1–2.
- **H2** Prefix-Tuning is most competitive on small Dolly-IE and trails on DialogSum.
- **H3** LoRA is the most stable method across seeds (3 seeds at r ∈ {1,2}).
