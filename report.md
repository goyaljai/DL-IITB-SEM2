# Exploring Low-Resource Adaptation of Flan-T5-Small

**Full fine-tuning, LoRA, QLoRA, Prefix-Tuning, Prompt-Tuning, P-Tuning, Adapter-based fine-tuning and SimplexLoRA: parameter-efficiency vs performance, and where PEFT breaks**

*Results sections are filled as runs complete.*

---

## 1. Objective

Compare adaptation methods on a **Flan-T5-small (77M)** backbone:

- **RQ1 (curves):** How do the eight method arms trade trainable-parameter count against task performance across three different skills (classification, extraction, summarization)?
- **RQ2 (quantization):** Does 4-bit NF4 quantization of the frozen backbone (QLoRA) change the answer?
- **RQ3 (breaking point):** On a far-domain task (text to SMILES, ChEBI-20), do parameter-efficient methods fail, with full fine-tuning the required alternative (referenced from the MolT5 paper)?

## 2. Methods

| Method | What is trained | Knob | Sweep |
|---|---|---|---|
| Full fine-tuning | all 77M params | — | 1 config |
| LoRA (Hu et al., 2021) | low-rank delta-W = B.A on q,v | rank r | {1,2,4,8} |
| QLoRA (Dettmers et al., 2023) | LoRA on 4-bit NF4 frozen backbone | rank r | {1,2,4,8} |
| SimplexLoRA (Shalygin et al., 2025) | LoRA + learned per-layer rank allocation | start rank r0 | {1,2,4,8} |
| Prefix-Tuning (Li & Liang, 2021) | K/V prefix vectors at every layer | virtual tokens L | {10,20,50,100} |
| Prompt-Tuning (Lester et al., 2021) | soft prompt embeddings at input only | virtual tokens L | {10,20,50,100} |
| P-Tuning (Liu et al., 2022) | prompt embeddings from a small encoder | virtual tokens L | {10,20,50,100} |
| Adapter-based (Pfeiffer config) | bottleneck FFN per transformer block | bottleneck m | {16,64,256} |

**Comparison axis.** All arms are plotted on one trainable-parameter axis. On
T5-small: LoRA (q,v on all 18 attention stacks) costs ~43K params per unit of rank;
prefix length L costs ~12.3K x L (K and V, encoder + decoder layers, plus the
reparameterization MLP during training); prompt-/P-tuning cost ~0.5K x L
(input-level only); an adapter of width m costs ~12 blocks x 2 x 512 x m params.
Sweeps are native per arm; the curves make budgets comparable.

## 2.5 Survey of adaptation techniques (brief section 1)

### 2.5.1 Full fine-tuning
**Mechanism.** Every weight is updated by task loss: theta <- theta - lr * grad L(theta).
**Math.** Standard SGD/Adam over the full parameter vector; nothing is frozen.
**Advantages.** Highest capacity ceiling — the reference point every PEFT method is
judged against; no inference-time overhead.
**Limitations.** One full model copy per task (77M each here, 350 GB per task at
GPT-3 scale); optimizer state dwarfs the weights (Adam keeps two moments: ~3x model
size plus gradients, so training memory is several times inference memory);
catastrophic forgetting of pretraining knowledge on small datasets.
**Compute.** Full backprop through all weights; on our 77M backbone this is cheap,
which is exactly why it belongs in the matrix as the ceiling.

### 2.5.2 Parameter-efficient fine-tuning (overview)
**Mechanism.** Freeze the pretrained backbone theta and learn a small task-specific
parameter set phi with |phi| << |theta|. Three families: **additive** (adapters,
prefix/prompt tuning — new parameters, original weights untouched),
**reparameterized** (LoRA family — learn a constrained delta that merges back),
**selective** (train only a subset, e.g. biases as in BitFit).
**Advantages.** One frozen base serves many tasks (each task stores KB–MB, not a
model copy); far less optimizer memory; typically less overfitting on small data.
**Limitations.** Capacity ceiling — when the task requires knowledge far from
pretraining (RQ3), small phi may not suffice; some arms add inference-time compute.
**Compute.** Backprop only through phi (gradients still flow through the frozen
backbone activations, so training is cheaper in memory, not free in FLOPs).

### 2.5.3 LoRA
**Mechanism.** For a frozen weight W (d x k), learn the update as a low-rank product:
h = W x + (alpha / r) * B A x, with B (d x r), A (r x k), r << min(d, k).
**Math.** A is initialized Gaussian, B is zero, so delta-W = BA is exactly zero at
start; the update lives in an r-dimensional subspace (the hypothesis: the change
needed by a task has low *intrinsic rank*). After training, W' = W + BA merges into
the base — zero added latency. Typically applied to attention Wq and Wv.
**Advantages.** Matches full FT at <1% params on many benchmarks; mergeable;
orthogonal tasks can share one base.
**Limitations.** Same rank forced on every layer (addressed by SimplexLoRA);
embeddings stay frozen (matters for far-domain vocabularies); multi-task serving is
awkward once merged.

### 2.5.4 QLoRA
**Mechanism.** Quantize the frozen backbone to 4-bit **NF4** (a data type optimal for
approximately normal weight distributions), with **double quantization** of the
quantization constants and **paged optimizers**; LoRA adapters are trained on top in
bfloat16 compute.
**Math.** Weights are blockwise normalized to [-1, 1] and mapped to the 16 NF4
quantiles (the exact quantiles of N(0,1)); constants themselves are quantized 8-bit.
**Advantages.** Cuts base-model memory ~4x (this is what made 65B tuning fit on one
GPU); at matched rank, reports parity with bf16 LoRA on instruction tasks.
**Limitations.** Quantization noise on the frozen base; kernel complexity; for a 77M
model the memory saving is irrelevant — for us it is a **robustness** question
(RQ2): do the LoRA conclusions survive 4-bit?

### 2.5.5 Prefix-Tuning
**Mechanism.** Prepend learned key/value prefixes P_k, P_v (L x d each) to the keys
and values at **every** transformer layer; attention then runs over L + n positions
with only the prefixes trainable. A learned prompt that steers all layers, not just
the input.
**Math.** Attention(Q, [P_k; K], [P_v; V]) per layer; training uses an MLP
reparameterization (P = MLP(P')) which is discarded afterward — direct optimization
of the prefix is unstable.
**Advantages.** ~0.1% params; strong in low-data regimes (+2.9 BLEU over FT with
50–500 examples on E2E); extrapolates to unseen topics.
**Limitations.** The prefix consumes context length; training stability is its known
weakness; trails FT on hard generation (XSum in the paper).

### 2.5.6 Prompt-Tuning
**Mechanism.** The simplest prompt method: learn soft prompt embeddings
P (L x d) prepended only at the **input embedding** layer; nothing inside the
transformer changes.
**Math.** The frozen model conditions on [P; E(x)]; only P receives gradients.
**Advantages.** Cheapest possible arm (~0.5K params per token of prompt); prompt
ensembles are trivial; at very large scales (10B+) it closes the gap to FT.
**Limitations.** At small scale (our 77M) it is expected to be the weakest arm —
the capacity and the "depth" of influence are both minimal; initialization matters
when data is scarce.

### 2.5.7 P-Tuning
**Mechanism.** Like prompt-tuning, but the prompt embeddings are produced by a small
trainable encoder (an MLP/LSTM over prompt positions), which correlates the prompt
tokens with each other.
**Math.** P = f_encoder(P_0) with f a bidirectional LSTM or MLP; the whole prompt
pipeline is trained end to end.
**Advantages.** Works at much smaller model scale than prompt-tuning (which needs
10B+ to shine); better on NLU-style tasks; still tiny.
**Limitations.** Slightly more machinery and hyperparameters (encoder hidden size);
still input-level — less expressive than per-layer prefixes.

### 2.5.8 Adapter-based fine-tuning
**Mechanism.** Insert a small bottleneck feed-forward module inside each transformer
block (Houlsby: after attention **and** after FFN; Pfeiffer: only after the FFN,
which we use): x <- x + Up(ReLU(Down(x))), with Down (m x d), Up (d x m), m << d.
**Math.** Up is zero-initialized so the adapter begins as the identity and training
starts from the pretrained function. Bottleneck width m sets capacity.
**Advantages.** Very stable optimization; modular (adapters compose, stack, swap);
strong at ~1% params.
**Limitations.** Unlike LoRA there is **no merge trick** — adapters add real
inference-time compute and latency; sequential bottlenecks limit how much they help.

### 2.5.9 SimplexLoRA (team addition)
**Mechanism.** Keeps LoRA's total rank budget but **learns where the rank goes**:
each adapted layer i gets an importance weight w_i (w_i >= 0, sum_i w_i = n, so they
average 1 and the budget is fixed), and per-layer ranks become
r_i = floor(r0 * w_i).
**Math.** A short search alternates T warm-up steps (training A, B and w together)
with a projection of w back onto the n-scaled simplex, repeated K times — then w is
reset to 1, A/B reinitialized at the new ranks, and plain LoRA trains. Objective over
the search: L(w, A, B) + (lambda / 2) ||w - 1||^2.
**Advantages.** Same budget as LoRA with better allocation; gains are largest at the
smallest ranks (r = 1–2), exactly where uniform LoRA wastes the most.
**Limitations.** More hyperparameters (K, T, lambda); gains are task/backbone
dependent (mixed on some models); the search adds a small training overhead (<5%).

## 2.6 Research paper analyses (brief section 2)

### 2.6.1 Prefix-Tuning (Li & Liang, 2021)
**Motivation.** Fine-tuning stores an entire model copy per task; discrete prompting
is brittle. Can a learned continuous "prefix" steer a frozen LM?
**Methodology / architecture.** Trainable per-layer K/V prefixes of length L at every
attention layer; MLP reparameterization for stability (discarded at inference);
evaluated on table-to-text (E2E) and summarization (XSum) with GPT-2 and BART.
**Mathematical details.** Attention over [P_k; K] and [P_v; V]; ~0.1% trainable
params. Findings: matches or beats full FT on E2E with ~10-token prefixes, wins most
in low-data regimes (+2.9 BLEU at 50–500 examples) and on unseen topics, trails
slightly on XSum with best L around 200. Training instability and context budget are
the documented costs.

### 2.6.2 LoRA (Hu et al., 2021)
**Motivation.** GPT-3 175B: a fine-tuned copy is 350 GB, and training one with Adam
needs ~1.2 TB of GPU memory. Deployment needs many task copies of one model.
**Methodology / architecture.** Low-rank update h = Wx + (alpha/r) BAx on frozen
weights; A random, B zero; applied to attention (Wq, Wv the best value); merged at
deploy for zero latency.
**Mathematical details.** Intrinsic-rank hypothesis: the fine-tuning delta is
low-rank, so r in {1..8} often suffices — on WikiSQL, r = 1 nearly matches r = 64
(73.4 vs 73.5). Results: matches full FT on GPT-3 with 4.7M trainable params
(10,000x fewer), 3x less GPU memory, 35 MB checkpoints instead of 350 GB.
Limitations the paper leaves open: uniform rank across layers; merged multi-task
serving.

### 2.6.3 SimplexLoRA (Shalygin et al., 2025 — arXiv 2510.08177)
**Motivation.** LoRA spends its rank budget uniformly, but layers do not need equal
updates — value projections, for instance, dominate in their DeBERTa-V3 analysis.
**Methodology / architecture.** Importance weights on the n-scaled simplex set
per-layer ranks (r_i = floor(r0 w_i)); a short alternating search (K rounds of
T warm-up steps + simplex projection, under 100 steps total, <5% of training) finds
the allocation; final training is ordinary LoRA at the resized ranks.
**Mathematical details.** Search objective L(w, A, B) + (lambda/2)||w - 1||^2 keeps w
near uniform unless the data says otherwise; the simplex constraint (w_i >= 0,
sum w_i = n) fixes the total budget. Results: best average on DeBERTa-V3 out of the
box (0.879 vs 0.870 LoRA and 0.869 full FT); gains largest at the smallest ranks
(e.g. Qwen3-8B task average 0.760 -> 0.774 at r = 1); mixed on some backbones (BART
XSum parity); adds K, T, lambda; validated up to 8B.

## 2.7 Experiment coverage

Every method arm is run from this repository (see TASKS.md).

## 3. Datasets

| Dataset | Task | Size | Metric | Load |
|---|---|---|---|---|
| Financial PhraseBank (sentences_50agree) | classification | 4,846 | Macro-F1 | `takala/financial_phrasebank` (zip) |
| Dolly-15K, information_extraction only | extraction | ~1.5K | EM / token-F1 | `databricks/databricks-dolly-15k` |
| DialogSum | summarization | 12,460/500/500 | ROUGE-L | `knkarthick/dialogsum` |
| ChEBI-20 (case study) | text to SMILES | ~26.4K train | validity %, exact match | github.com/blender-nlp/MolT5 |
| SEntFiN 1.0 (contamination check) | classification | 9,514 used | Macro-F1 | github.com/pyRis/SEntFiN |

Split policy: PhraseBank and Dolly-IE are split stratified/random 80/10/10 with a
**fixed seed 42** — every run is scored on identical test examples; run seeds vary
training randomness only. DialogSum and ChEBI-20 use their official splits. SEntFiN
uses unanimous-label rows (9,514 of 10,753) with the same stratified 80/10/10 seed-42 policy.

## 3.1 Contamination check: PhraseBank is inside Flan-T5's training mixture

Mid-project we verified a contamination concern: **Financial PhraseBank is task843
and task844 of Natural Instructions v2 (NIv2), in the English _training_ split** —
and NIv2 is a core component of the Flan 2022 collection that Flan-T5 was
instruction-tuned on (Chung et al., 2022). The backbone has therefore seen these
exact sentences with sentiment labels before any of our fine-tuning, so PhraseBank
numbers may be inflated by memorization rather than measuring adaptation alone.

Handling (no arm is silently dropped):

- **PhraseBank results are kept and flagged** as contamination-suspect throughout
  the results and plots.
- **SEntFiN 1.0** (Sinha et al., 2021, arXiv:2010.03077 — 10,753 Financial Times
  headlines, entity-aware sentiment; published after the Flan mixture was cut and
  absent from all documented Flan buckets) is run as the **clean replication arm**:
  identical methods, grid, seeds, and metric (Macro-F1), headline-level 3-class.
- The comparison of arms on contaminated (PhraseBank) vs clean (SEntFiN) data —
  in particular whether the full-FT-vs-PEFT gap and the method ranking survive —
  is reported as an explicit analysis question in section 5.

## 4. Experimental setup

- Compute: Kaggle kernels, 1x NVIDIA T4 (15GB) per slice (single GPU pinned —
  CUDA_VISIBLE_DEVICES=0 — after DataParallel on the dual-T4 instance broke the
  hook-based methods; also keeps hardware uniform across all arms). Adapter arm and
  one fullft_dialogsum row were produced earlier on a GCP L4 (23GB); the hardware
  each row ran on is visible in its peak_gpu_gb/sec_per_epoch columns.
- Backbone frozen except in the fullft arm; fp32 training (T4 lacks bf16); fixed data splits.
- Sweeps per arm as in section 2; 3 training seeds for LoRA/QLoRA/SimplexLoRA at
  r in {1,2} (powers H1/H3).
- Decoding is fixed per config (default greedy) and identical across arms —
  generation settings never confound the method comparison.
- Logged every run: trainable params, peak GPU memory, sec/epoch, generation
  latency, task metric; one row per run in results/results.csv (fixed schema).
- Hypotheses (from the paper analyses):
  - **H1** SimplexLoRA's gain over LoRA is largest at r = 1–2.
  - **H2** Prefix-Tuning is most competitive on small Dolly-IE and trails on DialogSum.
  - **H3** LoRA is the most stable method across seeds.

## 5. Results

### 5.1 References: zero-shot and full fine-tuning
*Filled after runs — backbone zero-shot and full-FT score per dataset.*

### 5.2 LoRA family curves (LoRA, SimplexLoRA, QLoRA)
*Filled after runs — trainable params (log) vs metric per dataset.*

### 5.3 SimplexLoRA vs LoRA (H1)
*Filled after runs — scores at r in {1,2,4,8}; learned per-layer rank allocations.*

### 5.4 Prompt family (Prefix / Prompt / P-Tuning) (H2)
*Filled after runs — scores at L in {10,20,50,100} per dataset.*

### 5.5 Adapter results
*Filled after runs — scores at m in {16,64,256} per dataset.*

### 5.6 QLoRA vs LoRA (RQ2)
*Filled after runs — matched-rank comparison per dataset.*

### 5.7 Stability across seeds (H3)
*Filled after runs — mean +/- std over 3 seeds at r in {1,2}.*

### 5.8 ChEBI-20 case study (RQ3)
Pre-registered before any run: **failure** = every PEFT arm's exact match < 50% of
the MolT5-Small full-FT reference (0.079, so the bar is 0.0395); an arm **survives**
only at exact match >= 0.063 (80%). Validity tracked as the secondary metric. Full
FT is not run on this dataset; the MolT5 paper (Table 2: Small Exact 0.079 /
Validity 0.721, Base 0.081 / 0.772, Large 0.311 / 0.905) is the reference ceiling,
with the caveat that MolT5 was additionally pretrained on molecule+text corpora.
Ladder (PEFT only): LoRA r8, LoRA r32, LoRA r8 + trainable embeddings, QLoRA r8,
Prefix L24, Adapter m64.
*Results table and 2–3 manually inspected failure examples filled after runs.*

## 6. Cost analysis

*Filled after runs — trainable params, peak GPU memory, sec/epoch, generation
latency per arm per dataset (from results/results.csv).*

## 7. Hypothesis verdicts

| Hypothesis | Verdict | Evidence |
|---|---|---|
| H1 | *after runs* | section 5.3 |
| H2 | *after runs* | section 5.4 |
| H3 | *after runs* | section 5.7 |

## 8. Conclusion

*Written after runs.*

## Appendix A. Run matrix

*Generated from core/configs/ — full list (arm, dataset, knob, seed, lr, epochs)
with status per run; see TASKS.md for live status.*
