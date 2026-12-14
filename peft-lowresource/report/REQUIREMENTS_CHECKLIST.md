# Requirements checklist

Every requirement from the four source documents, and where it is met.

## A. Project brief ("Exploring Low-Resource Adaptation Techniques")

| # | Requirement | Where it is met | Status |
|---|---|---|---|
| 1 | Explore full fine-tuning, PEFT, LoRA, QLoRA, Prefix, Prompt, P-Tuning, Adapters | Report §3; all 8 implemented (`src/methods.py`, `src/custom_modules.py`) | ✅ |
| 2 | How each works, maths, advantages, limitations, compute | Report §3.1–3.15 + comparison table (§3.14) + efficiency benchmark | ✅ |
| 3 | Each member picks at least one experiment | Report §10: Mihir (LoRA/SimplexLoRA, rank), Aman (QLoRA), Jai (soft prompts), Udit (adapters, low-data, forgetting) | ✅ |
| 4 | Explain how LoRA and Prefix modify behaviour without updating weights | Report §3.5, §3.9 | ✅ |
| 5 | Three research papers: motivation, method, maths, data, results, limitations, what we adopt | Report §4: LoRA, Prefix-Tuning, QLoRA, plus SimplexLoRA | ✅ |
| 6 | Datasets: source, size, task, preprocessing, why appropriate; ≥2 shared by all | Report §5.1: PhraseBank, Dolly-IE, DialogSum (+ Twitter OOD), shared by all | ✅ |
| 7 | Technical understanding (14 listed topics) | Report §3.1–3.15 map 1:1 to the 14 bullets | ✅ |
| 8 | Proposed implementation comparing techniques under consistent conditions | One training loop, same data/steps/eval for all (`src/engine.py`, §5.3) | ✅ |
| 9 | Compare LoRA, Prefix, full FT | Main tables, §7.1 | ✅ |
| 10 | Effect of LoRA rank on performance and memory | Rank sweep r = 1…64, `figures/lora_rank_sweep.png` | ✅ |
| 11 | Extremely limited training data | Low-data sweep, 50–1,000 examples, `figures/low_data_regime.png` | ✅ |
| 12 | Combining PEFT techniques | LoRA+Prefix, LoRA+Adapter | ✅ |
| 13 | Performance vs trainable-parameter trade-off | `figures/param_efficiency_curves.png`, `figures/pareto_params_vs_performance.png` | ✅ |
| 14 | Quantization to reduce memory | QLoRA NF4/FP4/INT8, double quantization, Flan-T5-base, `figures/quantization_qlora.png` | ✅ |
| 15 | Domain generalization and catastrophic forgetting | Twitter-FinNews OOD, cross-task forgetting, `figures/forgetting.png`, `figures/ood_generalization.png` | ✅ |
| 16 | Baselines, experiments, evaluation metrics defined | §5, §3.15 | ✅ |
| 17 | Don't restrict to LoRA/Prefix; broader PEFT landscape | 13 methods incl. DoRA, (IA)³, P-Tuning, SimplexLoRA | ✅ |
| 18 | TA feedback: show a case where LoRA fails | Report §7.7 (failures in the main results) + §7.8 knowledge-injection stress test (full FT 100% vs LoRA 0.7–9.4% recall) + §7.9 ChEBI-20 text-to-molecule (LoRA 59% of full-FT similarity, 16× fewer exact molecules), `figures/stress_knowledge_injection.png` | ✅ |

## B. Project-list row (Flan-T5-small)

| Requirement | Where | Status |
|---|---|---|
| Prefix-Tuning, LoRA, Prompt-Tuning | main tables | ✅ |
| Two tasks: classification and summarization | PhraseBank + DialogSum (Dolly-IE as a third) | ✅ |
| Parameter-efficiency vs performance curves | `figures/param_efficiency_curves.png` | ✅ |
| Model: Flan-T5-small | all main experiments | ✅ |

## C. Final-submission announcement

| Requirement | Where | Status |
|---|---|---|
| Problem statement, motivation, gaps | Report §1 | ✅ |
| Novelty and contributions (what we added beyond existing code) | Report §2 | ✅ |
| Comparison with SOTA / published results, stating better, comparable or worse | Report §8 (FinBERT, DialogSum paper, original PEFT papers) | ✅ |
| Experimental results and analysis, strengths, limitations, future work | Report §7, §7.7 (where LoRA fails), §9 | ✅ |
| Individual contributions, clearly separated for 4 members | Report §10 | ✅ (names filled in) |
| Complete codebase, configs and reproduction instructions | `src/`, `scripts/`, `README.md`, `requirements.txt` | ✅ |
| References: code, papers, datasets | Report §11 | ✅ |
| AI conversation share links | Report §12 | ⚠️ **team must paste links** |
| Feasible on Kaggle | `notebooks/kaggle_runner.ipynb` (`--bf16 0` for T4) | ✅ |
| Demo for the viva | `demo/app.py` | ✅ |

## D. Our own 21 Nov presentation

| Promised | Status |
|---|---|
| Flan-T5-small, frozen backbone | ✅ |
| Financial PhraseBank (Macro-F1), Dolly-15K IE (EM / token F1), DialogSum (ROUGE-L) | ✅ |
| Zero-shot baseline | ✅ |
| LoRA on q/v, r = 4, 8, 16, smallest rank meeting the validation target | ✅ (r = 1…64, selected on validation) |
| QLoRA, 4-bit NF4 backbone, matched rank | ✅ |
| Prefix-Tuning, decoder K/V prefix, length tuned on validation | ✅ |
| SimplexLoRA: learn ranks in warm-up, re-initialise, match LoRA budget, include warm-up in time | ✅ |
| Log trainable params, peak memory, training time | ✅ |
| Select configurations on validation, report held-out test | ✅ (`--also_val`, selection table) |
| Save selected adapters, configs, results | ✅ (`checkpoints/`, `results/*.json` with full config) |

## E. Before submitting

- [ ] Paste AI chat share links into Report §12.
- [ ] Check the individual-contributions split (§10) is correct.
- [ ] The coordinator uploads the `peft-lowresource/` folder and `report/Project_Report.pdf` to the TA's Drive.
- [ ] Each member runs `python scripts/run_all.py --group smoke` once and reads their own code and report section.
- [ ] Go through `report/VIVA_NOTES.md` together before 19 Dec.
