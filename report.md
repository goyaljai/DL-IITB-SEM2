# Exploring Low-Resource Adaptation of Flan-T5-Small

**Prefix-Tuning, LoRA, SimplexLoRA and QLoRA: parameter-efficiency vs performance, and where PEFT breaks**

**Group Teal** — Aman (x3ams289), Jai (x3jag871), Udit (x3uda497), Mihir (x3mir324)

*Status: skeleton — results sections are placeholders and will be filled as runs complete.*

---

## 1. Objective

Compare parameter-efficient adaptation methods on a frozen **Flan-T5-small (77M)** backbone:

- **RQ1 (curves):** How do LoRA, SimplexLoRA and Prefix-Tuning trade trainable-parameter count against task performance across three different skills?
- **RQ2 (quantization):** Does 4-bit quantization of the frozen backbone (QLoRA) preserve the answer?
- **RQ3 (breaking point):** On a far-domain task (text→SMILES), does the LoRA family fail, and is full fine-tuning required instead?

## 2. Methods

| Method | What is trained | Knob | Notes |
|---|---|---|---|
| Prefix-Tuning (Li & Liang, 2021) | K/V prefix vectors, every layer | prefix length L | matched budgets imply very short L |
| LoRA (Hu et al., 2021) | low-rank ΔW = BA on q,v | rank r | reference curve |
| SimplexLoRA (Shalygin et al., 2025 — arXiv 2510.08177) | LoRA + per-layer rank allocation | start rank r0, K, T | ported to T5 from official DeBERTa/BART code |
| QLoRA (Dettmers et al., 2023) | LoRA on 4-bit NF4 frozen backbone | rank r | same ranks as LoRA |
| Full fine-tuning | all 77M | — | reference ceiling |

**Matched budgets.** LoRA on q,v of all 18 attention stacks of T5-small costs ~36.9K params per unit of rank (r=1 -> 37K, r=2 -> 74K, r=4 -> 147K, r=8 -> 295K). Prefix length L costs ~12.3K x L params, so matched budgets give L ~ 3-24 — far shorter than the paper's 10-200; treated as part of the analysis.

## 2.5 Survey of adaptation techniques (brief §1)

*For each: how it works, mathematical formulation, advantages, limitations, computational requirements. Emphasis on how LoRA and Prefix-Tuning modify model behaviour without updating all pretrained parameters.*

### 2.5.1 Full fine-tuning
*TBD.*

### 2.5.2 Parameter-efficient fine-tuning (overview)
*TBD.*

### 2.5.3 LoRA
*TBD — h = Wx + (alpha/r)·BAx; A random, B = 0; r << d; merge at deploy.*

### 2.5.4 QLoRA
*TBD — 4-bit NF4 + double quantization frozen base, LoRA on top; paged optimizers.*

### 2.5.5 Prefix-Tuning
*TBD — per-layer K/V prefixes P_k, P_v; MLP reparameterization discarded after training.*

### 2.5.6 Prompt-Tuning
*TBD — soft prompt at input embedding only; survey-only (not run).*

### 2.5.7 P-Tuning
*TBD — learned prompt via small LSTM/MLP encoder; survey-only (not run).*

### 2.5.8 Adapter-based fine-tuning
*TBD — bottleneck feed-forward modules inserted per layer (Houlsby et al.); survey-only (not run).*

## 2.6 Research paper analyses (brief §2)

*Three papers, each: research motivation and problem statement; proposed methodology and architecture; mathematical formulation and technical details. (Ported from the Group Teal deck, deliverables 1-3.)*

### 2.6.1 Prefix-Tuning (Li & Liang, 2021)
*TBD.*

### 2.6.2 LoRA (Hu et al., 2021)
*TBD.*

### 2.6.3 SimplexLoRA (Shalygin et al., 2025 — arXiv 2510.08177)
*TBD.*

## 2.7 Work allocation (brief: >= 1 experiment per member)

| Member | Experiment workstream |
|---|---|
| Aman | LoRA sweep (r in {1,2,4,8} x 3 datasets, 3 seeds at r in {1,2}) |
| Jai | SimplexLoRA port to T5 + runs at matched budgets (H1) |
| Udit | Prefix-Tuning at matched budgets + paper-native L (H2) |
| Mihir | QLoRA phase + ChEBI-20 case study (RQ3) |

## 3. Datasets

| Dataset | Task | Size | Metric | Load |
|---|---|---|---|---|
| Financial PhraseBank (sentences_50agree) | classification | 4,846 | Macro-F1 | `takala/financial_phrasebank` |
| Dolly-15K, information_extraction only | extraction | ~1.5K | EM / token-F1 | `databricks/databricks-dolly-15k` |
| DialogSum | summarization | 12,460/500/500 | ROUGE-L | `knkarthick/dialogsum` |
| ChEBI-20 (case study) | text→SMILES | ~26.4K train | validity %, exact match, MACCS FTS | github.com/blender-nlp/MolT5 |

## 4. Experimental setup

- Compute: GCP g2-standard-8, 1× NVIDIA L4 (24GB).
- Sweep: r in {1, 2, 4, 8} x 3 methods x 3 datasets; 3 seeds for LoRA/SimplexLoRA at r in {1,2} (powers H1/H3).
- QLoRA phase: 4-bit NF4 (double quantization) frozen backbone + LoRA at the same ranks, same datasets.
- Logged every run: trainable params, peak GPU memory, time/epoch, inference latency.
- Hypotheses (from paper analyses):
  - **H1** SimplexLoRA's gain over LoRA is largest at r = 1–2.
  - **H2** Prefix-Tuning is most competitive on small Dolly-IE and trails on DialogSum.
  - **H3** LoRA is the most stable method across seeds.

## 5. Results

### 5.1 Zero-shot / full fine-tuning references
*TBD — table: backbone zero-shot and full-FT scores per dataset.*

### 5.2 LoRA reference curves
*TBD — figure: trainable params (log) vs metric, per dataset.*

### 5.3 SimplexLoRA vs LoRA (H1)
*TBD — table at r in {1,2,4,8}; learned rank allocations per layer.*

### 5.4 Prefix-Tuning at matched budgets (H2)
*TBD — figure incl. paper-native L in {10, 50, 100} if run.*

### 5.5 QLoRA phase (RQ2)
*TBD — table: LoRA vs QLoRA at matched ranks per dataset; does 4-bit shift the curves?*

### 5.6 Stability across seeds (H3)
*TBD — table: mean +/- std over 3 seeds at r in {1,2}.*

### 5.7 ChEBI-20 case study (RQ3)
*Pre-registered failure criterion: TBD before runs.*
*Ladder: full FT / LoRA r=8, r=32 / LoRA + trainable embeddings / QLoRA (same ranks).*
*TBD — table: validity %, exact match, MACCS FTS; captioning direction only if time.*

## 6. Cost analysis

*TBD — table: trainable params, peak GPU mem, time/epoch, inference latency per method per dataset.*

## 7. Hypothesis verdicts

| Hypothesis | Verdict | Evidence |
|---|---|---|
| H1 | *TBD* | §5.3 |
| H2 | *TBD* | §5.4 |
| H3 | *TBD* | §5.6 |

## 8. Conclusion

*TBD.*

## Appendix A. Run matrix

*TBD — full config list (method, dataset, rank/L, seed, LR, epochs) with status per run.*
