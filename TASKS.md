# Task board — Group Teal PEFT project

Legend: ✅ done · ⏳ in progress · ⬜ todo
Owners: Aman · Jai · Udit · Mihir · (Claude = infra/scaffold support)

## Phase A — Infrastructure (VM: aosp-build-vm-a18, L4 23GB)
- [x] A1 SSH via IAP, git on VM, repo cloned, deploy key (push from VM only) ✅
- [x] A2 NVIDIA driver 550.163 (dkms + cloud-kernel headers) ✅
- [x] A3 100GB disk at /data (venv + caches), boot disk cleaned ✅
- [ ] A4 torch cu124 + ML deps verified (torch.cuda == True) ⏳ Claude
- [ ] A5 Smoke test (32 examples, DialogSum LoRA r8) green ⬜ Claude

## Phase B — Code scaffold
- [x] B1 Dataset loaders (phrasebank zip, dolly-ie, dialogsum, chebi20) ✅
- [x] B2 Method factory (LoRA / QLoRA / Prefix; SimplexLoRA stub) ✅
- [x] B3 train.py + eval.py + costlog.py ✅
- [x] B4 Notebooks: peft_comparison.ipynb + chebi20_case_study.ipynb ✅
- [ ] B5 Adversarial review fixes folded in ⏳ Claude
- [ ] B6 Push scaffold + README + TASKS + notebooks from VM ⬜ Claude (after A5)

## Phase C — Experiments (each member >= 1 experiment; brief §1)
- [ ] C1 LoRA sweep: r {1,2,4,8} x {phrasebank, dolly_ie, dialogsum}; 3 seeds at r {1,2} — **Aman**
- [ ] C2 SimplexLoRA: port to T5 (ref: github.com/wrnnnn/SimplexLoRA), runs at matched budgets (H1) — **Jai**
- [ ] C3 Prefix-Tuning: L {3,6,12,24} matched + L {10,50,100} paper-native (H2) — **Udit**
- [ ] C4 QLoRA: same r grid, 4-bit NF4, same seeds policy (RQ2) — **Mihir**
- [ ] C5 ChEBI-20 case study: LoRA r8/r32, LoRA+embeddings, QLoRA r8, Prefix L24 → validity/exact-match + 2-3 manual failure examples; MolT5 paper = FT reference (RQ3) — **Mihir**
- [ ] C6 Aggregate results/results.csv + cost table (auto-logged per run) — all

## Phase D — Written deliverables (brief §1 survey + §2 papers)
- [ ] D1 Technique survey (report §2.5): 8 techniques, math + pros/cons + compute — split: Aman LoRA+QLoRA, Jai Prefix+Prompt, Udit P-Tuning+Adapters, Mihir full-FT+PEFT overview
- [ ] D2 Paper analyses (report §2.6): port Prefix/LoRA/SimplexLoRA from deck — owners per their deck section
- [ ] D3 report.md -> report.pdf regeneration (xelatex), pushed from VM — Claude
- [ ] D4 Notebooks executed on VM (real outputs), pushed — owners per notebook section

## Phase E — Finalize
- [ ] E1 Plots: params-vs-performance per dataset, seed error bars (H3)
- [ ] E2 Hypothesis verdicts H1/H2/H3 + report §7
- [ ] E3 Final report.pdf + both notebooks pushed from VM
- [ ] E4 Pre-submission: faculty asks re-checked (prompt-tuning swap OK? ChEBI-20 framing OK?)
