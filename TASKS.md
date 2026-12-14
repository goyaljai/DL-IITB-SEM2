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
- [ ] SimplexLoRA port (rank search: warm-up K×T, simplex projection, resize; then plain LoRA)

## Phase C — Main run matrix: 8 arms x 3 datasets (phrasebank, dolly_ie, dialogsum)
Fixed splits (seed 42); 3 training seeds for LoRA/QLoRA/SimplexLoRA at r in {1,2} (H1/H3).
- [ ] fullft (3 runs)
- [ ] lora r {1,2,4,8} (12 + 6 seed-repeats)
- [ ] qlora r {1,2,4,8} (12 + 6 seed-repeats)
- [ ] simplexlora r0 {1,2,4,8} (12 + 6 seed-repeats) — after port
- [ ] prefix L {10,20,50,100} (12)
- [ ] prompt L {10,20,50,100} (12)
- [ ] ptuning L {10,20,50,100} (12)
- [ ] adapter m {16,64,256} (9)
~102 runs total; each logs params, peak GPU, sec/epoch, latency to results/results.csv

## Phase D — ChEBI-20 case study (RQ3; PEFT ladder only, FT cited from MolT5 paper)
Pre-registered bar: LoRA r8 validity < 50% of the MolT5 full-FT reference.
- [ ] lora r8, lora r32, lora r8 + modules_to_save=embeddings, qlora r8, prefix L24, adapter m64
- [ ] 2-3 manually inspected failure examples (RDKit parse fails / wrong molecules)
- [ ] Transcribe MolT5 (Edwards et al. 2022) text2mol FT numbers as the reference ceiling

## Phase E — Written deliverables
- [ ] Survey report §2.5: 8 techniques (+ SimplexLoRA) — mechanism, math, pros/cons, compute
- [ ] Paper analyses §2.6: Prefix-Tuning (Li & Liang 2021), LoRA (Hu et al. 2021), SimplexLoRA (Shalygin et al. 2025)
- [ ] report.pdf regenerated (xelatex), notebooks executed with real outputs, all pushed from VM
- [ ] Plots: params-vs-metric per dataset with seed error bars; H1/H2/H3 verdicts; cost table
