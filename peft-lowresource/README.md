# Low-Resource Adaptation of Pretrained LMs: LoRA · SimplexLoRA · QLoRA · Prefix · Prompt · P-Tuning · (IA)³ · Adapters

A controlled comparison of 13 parameter-efficient fine-tuning (PEFT) methods on **Flan-T5-small**. It uses the three tasks from our initial evaluation: **Financial PhraseBank** (sentiment, Macro-F1), **Dolly-15K information extraction** (token F1 / exact match) and **DialogSum** (dialogue summarization, ROUGE-L). AG News was used only for learning-rate selection; earlier AG News / CNN-DailyMail runs are kept in `results_appendix/` but are not part of the report. It also includes a from-scratch implementation of **SimplexLoRA** (Shalygin et al., Findings of EMNLP 2026), studies of quantization (QLoRA), low-data adaptation, catastrophic forgetting and out-of-domain generalization.

* Full report: `report/Project_Report.docx` (PDF: `report/Project_Report.pdf`)
* Auto-generated tables: `report/tables.md`
* Figures: `figures/`
* Raw per-run JSON (config, metrics, loss curve, sample predictions): `results/`

## Key results (Flan-T5-small, test sets)

| | Zero-shot | Full FT (100%) | LoRA (0.45%) | SimplexLoRA (0.42%) | QLoRA-4bit (0.45%) | Prefix (0.16%) | (IA)³ (0.05%) | Best PEFT |
|---|---|---|---|---|---|---|---|---|
| PhraseBank Macro-F1 | 30.2 | 83.2 | 82.1 | 81.5 | 81.9 | 77.1 | 79.8 | LoRA+Adapter 82.8 |
| Dolly-IE token-F1 | 21.7 | 44.3 | 40.1 | 39.8 | 37.8 | 32.5 | 37.0 | LoRA+Adapter 42.1 |
| DialogSum ROUGE-L | 19.0 | 39.4 | 37.3 | 37.9 | 38.0 | 35.5 | 36.9 | Adapter 38.1 |

* PhraseBank and Dolly-IE: mean of 3 seeds. DialogSum: 1 seed.
* 212 runs in total. Full tables are in `report/tables.md` and the discussion is in the report.

**Upload note:** `checkpoints/` (~600 MB) is only needed for the demo. Leave it out if the Drive upload is size-limited; everything else is small.

## 0. Extra data for the LoRA failure case (ChEBI-20)

```bash
mkdir -p data/chebi20 && for s in train validation test; do curl -sSL -o data/chebi20/$s.txt https://raw.githubusercontent.com/blender-nlp/MolT5/main/ChEBI-20_data/$s.txt; done
pip install rdkit
python scripts/run_all.py --group stress,chebi   # knowledge-injection + molecule failure cases
```

## 1. Setup

```bash
python -m venv venv && venv\Scripts\activate          # (Linux/Mac: source venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cu128   # pick your CUDA build
pip install -r requirements.txt
```

Tested with:
* **Local:** Python 3.12, torch 2.11 + CUDA 12.8, transformers 5.27, peft 0.22, bitsandbytes 0.51, RTX 5080 Laptop GPU (16 GB).
* **Kaggle:** see `notebooks/kaggle_runner.ipynb`. A T4 has no bf16, so pass `--extra="--bf16 0"`.

Datasets and models download automatically from the HuggingFace Hub:
* `atrost/financial_phrasebank` (Financial PhraseBank, 4,846 sentences)
* `databricks/databricks-dolly-15k` (we use the `information_extraction` category)
* `knkarthick/dialogsum`
* `zeroshot/twitter-financial-news-sentiment` (out-of-domain test)
* Learning-rate selection: `fancyzhx/ag_news` (extra runs, not in the report: `abisee/cnn_dailymail`, `SetFit/bbc-news`)
* `google/flan-t5-small` and `google/flan-t5-base`

## 2. Reproduce everything

```bash
python scripts/run_all.py --group smoke      # ~5 min: every method x both tasks, 10 steps
python scripts/run_all.py --group lr         # learning-rate selection on held-out validation
python scripts/run_all.py --group all        # every experiment in the report (resumable)
python scripts/benchmark_efficiency.py       # clean ms/step, memory, latency (run alone on the GPU)
python scripts/analyze.py                    # -> results/summary.csv, report/tables.md, figures/*.png
python scripts/analyze.py --appendix         # optional: tables for the extra AG News / CNN-DM runs
python scripts/build_report.py               # -> report/Project_Report.docx
python demo/app.py                           # Gradio demo (needs the saved PhraseBank adapters)
python tests/test_modules.py                 # 8 unit tests: our LoRA == peft LoRA, simplex projection, merging, metrics
```

`run_all.py` skips runs whose result JSON already exists, so you can stop it and restart it at any time. Use `--task agnews` / `--task cnndm` to run two streams in parallel, `--only <substring>` to filter runs, and `--dry` to print the commands without running them.

### A single run

```bash
python -m src.run --name my_run --method simplex --task phrasebank --r 4
python -m src.run --name my_run --method qlora --model google/flan-t5-base --quant nf4 --task dialogsum
python -m src.run --name my_run --method prefix --num_virtual_tokens 50 --task dolly --train_size 500
```

Methods: `zeroshot full lora dora lora_custom simplex qlora prefix prompt ptuning ia3 adapter lora+prefix lora+adapter`. Run `python -m src.run -h` for every flag.

## 3. Code map

| File | What it contains |
|---|---|
| `src/data.py` | PhraseBank / Dolly-IE / DialogSum (+ Twitter OOD, AG News, CNN-DM, BBC) loading, text-to-text prompts, fixed splits, collator |
| `src/custom_modules.py` | **from-scratch** `LoRALinear` (with merge), **`SimplexLoRAController`** (simplex projection, alternating minimisation, rank re-allocation), bottleneck **adapters** (FFN / attention+FFN placement) |
| `src/methods.py` | `build_model(method)`: peft LoRA/DoRA/QLoRA/Prefix/Prompt/P-Tuning/(IA)³ + custom methods + hybrids |
| `src/engine.py` | one shared training loop (AdamW, linear warm-up/decay, bf16, grad-clip, SimplexLoRA phases), generation, Macro-F1 / token-F1 / EM / multi-reference ROUGE, latency |
| `src/run.py` | CLI for one experiment, writes `results/<name>.json`; tuned per-method LRs in `DEFAULT_LR` |
| `scripts/run_all.py` | the full experiment grid, grouped by team member |
| `scripts/benchmark_efficiency.py` | isolated efficiency benchmark |
| `scripts/analyze.py` | tables and figures |
| `scripts/build_report.py` | Markdown → Word report builder |
| `demo/app.py` | Gradio side-by-side demo |

## 4. Team split (experiment groups)

| Member | Group(s) | Focus |
|---|---|---|
| Mihir | `main` (LoRA family), `rank` | LoRA, DoRA, our LoRA, **SimplexLoRA**, rank sweep, target modules, merging |
| Aman | `quant` | QLoRA NF4/FP4/INT8, double quantization, Flan-T5-base, memory |
| Jai | `vtokens` | Prefix / Prompt / P-Tuning, virtual-token length, prefix re-parameterisation, LoRA+Prefix |
| Udit | `lowdata`, `adapters` | low-resource regime, adapters and (IA)³, placement/bottleneck, forgetting and OOD |

## 5. Acknowledgements

* **Libraries:** HuggingFace `transformers`, `peft`, `datasets`, `bitsandbytes` (Dettmers et al.), Google `rouge_score`.
* **SimplexLoRA:** re-implemented from the paper (arXiv 2610.37206). The official code is at https://github.com/brain-lab-research/SimplexLoRA (not used directly).
* **Simplex projection:** Duchi et al., 2008.
