# Task board — Low-Resource Adaptation project

Source of truth: course brief (8 techniques survey + 3 paper analyses + >=1 experiment
per member) + team addition of SimplexLoRA. All work is done from this repo by the
team; no per-person assignments are tracked here.

Layout: `core/` = engine (src/configs/scripts/results); per-arm folders hold each
method's notebook; root holds overview notebook, report, README, this board.

## Phase A — Infrastructure ✅
- [x] VM SSH/IAP, driver 550.163 (dkms fix), 100GB /data disk, venv py3.11
- [x] torch 2.6.0+cu124 (cu13 wheels were driver-incompatible), CUDA verified on L4
- [x] Repo cloned on VM, deploy key (push from VM only), Mac push disabled
- [x] Smoke test green: LoRA r8 DialogSum, 20s/epoch, 1.5GB peak, results.csv row

## Phase B — Scaffold ✅
- [x] Loaders (4 datasets), method factory (8 arms), train/eval/costlog
- [x] Adversarial review folded: chebi20 CID/SMILES+header fix, fixed results schema,
      F1 invalid-sentinel, empty-SMILES validity fix, latency truncation+warmup,
      set_seed, fp16/bf16 conflict, manual test generation, prefix_projection=True
- [x] Notebooks: peft_comparison.ipynb, chebi20_case_study.ipynb
- [x] SimplexLoRA port (rank search: warm-up K×T, simplex projection, resize; then plain LoRA)
      — ported + adversarially reviewed (2 HIGH bugs fixed), Mac dry-run green

## Phase C — Main run matrix: 8 arms x 3 datasets (phrasebank, dolly_ie, dialogsum)
Fixed splits (seed 42); 3 training seeds for LoRA/QLoRa/SimplexLoRA.
RUNNING on Kaggle v3 (3 kernels, single-T4 pinned, torchao purged) since 2026-12-15 03:07 UTC:
- [x] fullft (3/3: dialogsum ROUGE-L 0.3315 [VM], dolly EM 0.0464, phrasebank Macro-F1 0.8212)
- [~] lora r {1,2,4,8} — 1/36 done (rank1 dialogsum ROUGE-L 0.2989); arm unblocked, churning
- [ ] qlora r {1,2,4,8} (0/36) — queued behind lora on kernel A (healthy on v1)
- [ ] simplexlora (0/18) — queued on kernel C after chebi
- [~] prefix L {10,20,100} — first config in eval phase (custom manual impl; DP bug fixed)
- [ ] prompt (0) — queued on kernel B
- [ ] ptuning (0) — queued on kernel B
- [x] adapter m {16,64,256} (9/9, from GCP L4 VM, in git)
~102 runs total; each logs params, peak GPU, sec/epoch, latency to results/results.csv

## Phase D — ChEBI-20 case study (RQ3; PEFT ladder only, FT cited from MolT5 paper)
Pre-registered bar: LoRA r8 validity < 50% of the MolT5 full-FT reference.
- [~] chebi ladder on kernel C: adapter_m64 (validity 0.8164) + lora_r32 (0.8088) done; lora_r8_embed trained, in eval; rest queued
- [ ] 2-3 manually inspected failure examples (RDKit parse fails / wrong molecules)
- [ ] Transcribe MolT5 (Edwards et al. 2022) text2mol FT numbers as the reference ceiling

## Phase D2 — SEntFiN contamination check (added 2026-12-15, user-approved)
PhraseBank confirmed contaminated (NIv2 task843/844, English TRAIN split → inside
Flan-T5's instruction mixture). SEntFiN 1.0 (Sinha et al., arXiv:2010.03077) added
as the clean replication arm, headline-level 3-class, same grid+seeds+metric.
- [x] Loader (unanimous-label rows, 7611/951/952 stratified s42), 40 dataset-first configs
- [x] fill_report + make_plots wiring; report.md §3.1 contamination section
- [x] Runs as dedicated `peft-sentfin` IPYNB on kernel B's account — watcher
      auto-launched 14:49 IST 2026-12-15; session completed 17:01 IST with 40/40
      RESULT rows, MATRIX_DONE, exit 0; harvested to results-peft-sentfin.csv and
      executed as sentfin/sentfin_replication.ipynb
- [ ] Contaminated-vs-clean comparison table in the report

## Phase E — Written deliverables
- [x] Survey report §2.5: 8 techniques (+ SimplexLoRA) — mechanism, math, pros/cons, compute (report.md)
- [x] Paper analyses §2.6: Prefix-Tuning, LoRA, SimplexLoRA (report.md)
- [x] Plots pipeline: core/scripts/make_plots.py (perf-vs-params, sweeps, compute, ChEBI bars)
- [ ] Fill report with final numbers (fill_report.py), regen report.pdf, re-execute 10 notebooks with Kaggle outputs
- [ ] Final push of everything (results merged, figures rendered, PDF regenerated)
