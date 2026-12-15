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

## Phase C — Main run matrix: 8 arms x 3 datasets (phrasebank, dolly_ie, dialogsum) ✅
Fixed splits (seed 42); 3 training seeds for LoRA/QLoRa/SimplexLoRA.
COMPLETE 2026-12-15 ~18:33 IST — 166 runs / 120 configs across kernels A/B/C +
sentfin (Kaggle T4x2-pinned v3 + CPU runners, torchao purged); A and C drained
their queues before the daily cap (SLICE COMPLETE), no B-reuse needed:
- [x] fullft (3/3: dialogsum ROUGE-L 0.3315 [VM], dolly EM 0.0464, phrasebank Macro-F1 0.8212)
- [x] lora r {1,2,4,8} x 3 datasets x 3 seeds (36/36) — best PEFT-family stability (H3)
- [x] qlora r {1,2,4,8} (36/36) — ≈ LoRA quality (−0.002..−0.017) at 0.34GB vs 1.07GB
- [x] simplexlora (18/18) — H1 REJECTED: worst on phrasebank at r1-2 (−0.0756 vs LoRA)
- [x] prefix L {10,20,100} (27/27) — H2 REJECTED as stated: collapses on generation
      (dialogsum 0.057-0.069) but best PEFT on sentfin 0.8127@L10; phrasebank spike L20
- [x] prompt L {1,5,10,20} (12/12) — degenerate: constant Macro-F1 0.2484 at every L
- [x] ptuning MLP {20,50,100} (12/12) — robust mid-pack (best 0.530 mean @L50)
- [x] adapter m {16,64,256} (9/9, from GCP L4 VM, in git) — best PEFT everywhere, monotone in m
Results in core/results/results-peft-matrix-{a,b,c}.csv + results-peft-sentfin.csv

## Phase D — ChEBI-20 case study (RQ3; PEFT ladder only, FT cited from MolT5 paper) ✅
- [x] chebi ladder complete (all PEFT exact_match ≤ 0.0003 → FAIL the 0.0395 bar;
      validity splits: adapter_m64 0.8164 / lora_r32 0.8088 ≥ MolT5-Small 0.721,
      r8 arms ~0.55, prefix 0.1785 — "grammar without chemistry", report §5.8)
- [ ] (skipped) manually inspected failure examples — aggregate validity/EM + the
      §5.8 mechanism story cover the evidence; no per-example transcripts made
- [x] MolT5 (Edwards et al. 2022) text2mol FT numbers transcribed as the reference
      ceiling (chebi20 notebook §6 + report §5.8)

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
- [x] Contaminated-vs-clean comparison table in the report (§5.9: clean beats
      contaminated +0.017..+0.113 for every method; prefix↔p-tuning ranking flips)

## Phase E — Written deliverables
- [x] Survey report §2.5: 8 techniques (+ SimplexLoRA) — mechanism, math, pros/cons, compute (report.md)
- [x] Paper analyses §2.6: Prefix-Tuning, LoRA, SimplexLoRA (report.md)
- [x] Plots pipeline: core/scripts/make_plots.py (perf-vs-params, sweeps, compute, ChEBI bars)
- [x] Report filled with final numbers (fill_report.py over 4 shard CSVs, 166 runs):
      §5.0 master comparison table + §5.1-5.9 analyses + §6 cost + §7 verdicts +
      §8 conclusion + Appendix A run matrix; 5 figures regenerated; report.pdf 11pp
- [~] All 11 notebooks re-executing fresh on Kaggle (11 parallel kernels:
      6 GPU T4 + 5 CPU; harvest + verify pending — monitor cron active)
