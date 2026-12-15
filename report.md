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
T5-small the measured counts are: LoRA (q,v on all attention projections)
43,008 x r params (344k at r8); prefix length L 8,192 x L (K and V vectors at
every encoder and decoder layer; 164k at L20); prompt-tuning 1,024 x L
(input-level only; 20k at L20); P-tuning 148k + 1,024 x L (the fixed
reparameterization encoder dominates at small L); an adapter of width m about
16.5k x m (270k at m16, 4.2M at m256). Sweeps are native per arm; the curves
make budgets comparable.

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
**Advantages.** Cheapest possible arm (1,024 params per token of prompt — 20k
at L20 measured); prompt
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

- Compute: hosted GPU kernels, 1x NVIDIA T4 (15GB) per slice (single GPU pinned —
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

166 runs over 118 configs — one config = one method × knob × dataset cell; the
48 runs beyond 118 are the 3-seed replications of LoRA-family r $\in$ {1,2}
(dedup by run_name, last wins). Per-dataset
metric: DialogSum ROUGE-L, Dolly-IE token-F1, PhraseBank/SEntFiN Macro-F1,
ChEBI-20 exact match (validity secondary). Every number below is reproducible
from `core/results/results-*.csv` via `core/scripts/fill_report.py` and
`core/scripts/make_plots.py`.

### 5.0 Master comparison — algorithms vs all metrics

One canonical knob per method (best mean over the four supervised datasets;
seeds averaged). **Bold** = best in the column, full-FT included (Peak GPU =
lowest ceiling). ChEBI-20 columns come from the pre-registered ladder
(section 5.8), so they cross methods at their ladder knobs.

| Method (knob) | Params (% bb) | DialogSum ROUGE-L | Dolly-IE token-F1 | PhraseBank Macro-F1 | SEntFiN Macro-F1 (clean) | Mean of 4 | ChEBI-20 EM | ChEBI-20 validity | Peak GPU | Train min |
|---|---|---|---|---|---|---|---|---|---|---|
| full-FT (—) | 77.0M (100%) | **0.3315** | **0.3196** | 0.8212 | **0.8847** | **0.589** | n/a | n/a | 1.5–6.2 GB | 1.4–12.0 |
| adapter (m256) | 4.21M (5.5%) | 0.3289 | 0.3062 | **0.8360** | 0.8684 | 0.585 | 0.0000¹ | **0.8164**¹ | 0.6–4.3 GB | 1.8–8.1 |
| ptuning (L50) | 199k (0.26%) | 0.2946 | 0.2796 | 0.7441 | 0.8012 | 0.530 | — | — | 0.9–6.0 GB | 1.5–22.4 |
| lora (r8) | 344k (0.45%) | 0.3113 | 0.2274 | 0.7613 | 0.7979 | 0.524 | 0.0000¹ | 0.5624¹ | 0.6–6.1 GB | 1.3–21.3 |
| qlora (r8) | 344k (0.45%) | 0.3079 | 0.2268 | 0.7660 | 0.7957 | 0.524 | 0.0000¹ | 0.5424¹ | **0.3–1.3 GB** | 3.0–35.9 |
| simplexlora (r8) | 328k (0.42%) | 0.3090 | 0.2193 | 0.7574 | 0.7924 | 0.520 | — | — | 0.6–6.5 GB | 1.3–21.9 |
| prefix (L20) | 164k (0.21%) | 0.0622 | 0.1053 | 0.7635² | 0.7857 | 0.429 | 0.0000¹ | 0.1785¹ | 0.6–5.6 GB | 1.1–20.8 |
| prompt (L20) | 20k (0.03%) | 0.2672 | 0.2086 | 0.2484² | 0.3617 | 0.271 | — | — | 0.7–5.7 GB | 1.2–20.9 |

Peak GPU / Train min are min–max over the four supervised datasets at the knob
shown: DialogSum (the largest dataset) sets the upper end, the classification
arms sit near the lower end.
¹ from the ChEBI ladder at its own knob (lora r32: EM 0.0003 / validity 0.8088).
² contamination-suspect dataset (section 3.1) — the SEntFiN column is the clean
reference. "Mean of 4" mixes metric scales (ROUGE/F1) and is a summary, not a
ranking oracle. Full per-config sweeps: sections 5.2–5.7; per-length prompt
grid: 5.4.

### 5.1 References: zero-shot and full fine-tuning

Zero-shot was probed during harness bring-up but not kept as matrix rows; the
reference points used throughout are the full-FT rows and, for ChEBI-20, the
MolT5 paper numbers (section 5.8).

| Arm | DialogSum (ROUGE-L) | Dolly-IE (token-F1) | PhraseBank (Macro-F1) | SEntFiN (Macro-F1) |
|---|---|---|---|---|
| full-FT (77.0M trainable) | 0.3315 | 0.3196 | 0.8212 | 0.8847 |

Full FT on ChEBI-20 is intentionally not run (section 5.8); on every supervised
dataset full-FT is the top row, as expected — the interesting question is how
much of it each PEFT method keeps at what parameter budget.

### 5.2 LoRA family curves (LoRA, QLoRA, SimplexLoRA)

![perf_vs_params](report/figures/perf_vs_params.png)

![lora_rank_sweep](report/figures/lora_rank_sweep.png)

Across LoRA/QLoRA/SimplexLoRA, rank barely moves the needle below r=8 on these
small-task budgets: LoRA on PhraseBank goes 0.735 → 0.756 → 0.764 → 0.761
 Macro-F1 for r = 1 → 2 → 4 → 8 (3-seed means where available), DialogSum sits
at ~0.30 ROUGE-L for every rank, Dolly-IE at ~0.21 token-F1 for r $\le$ 4
(0.227 at r8). Two consequences:
(i) at this scale the bottleneck is task knowledge, not adapter capacity, so
*any* low-rank residual is roughly equivalent; (ii) method differences show up
as level shifts, not as rank-curve shape differences.

### 5.3 SimplexLoRA vs LoRA (H1)

H1 predicted SimplexLoRA's learned per-layer simplex allocation helps most at
r $\in$ {1,2}. Mean over seeds at matched rank:

| Dataset | LoRA (r1,2) | SimplexLoRA (r1,2) | Δ |
|---|---|---|---|
| DialogSum (ROUGE-L) | 0.3002 | 0.2984 | −0.0018 |
| Dolly-IE (token-F1) | 0.2119 | 0.2123 | +0.0004 |
| PhraseBank (Macro-F1) | 0.7456 | 0.6700 | −0.0756 |
| SEntFiN (Macro-F1) | 0.7435 | 0.7242 | −0.0193 |

**H1 is rejected.** The allocation freedom buys nothing at r $\in$ {1,2} here: two
statistical ties and two clear losses, the largest on PhraseBank (−7.6 points)
where SimplexLoRA is also the *least* seed-stable method (std 0.0157 vs LoRA's
0.0017, section 5.7). Whatever SimplexLoRA's merits at larger scale, at 77M
backbone + small data the extra freedom reads as variance, not signal.

### 5.4 Prompt family (Prefix / Prompt / P-Tuning) (H2)

![prefix_len_sweep](report/figures/prefix_len_sweep.png)

Per length L $\in$ {10, 20, 50, 100}:

| Method | DialogSum (ROUGE-L) | Dolly-IE (token-F1) | PhraseBank (Macro-F1) | SEntFiN (Macro-F1) |
|---|---|---|---|---|
| prefix L10 | 0.0569 | 0.0905 | 0.3448 | **0.8127** |
| prefix L20 | 0.0622 | 0.1053 | **0.7635** | 0.7857 |
| prefix L50 | 0.0630 | **0.1189** | 0.4052 | 0.7685 |
| prefix L100 | **0.0685** | 0.0563 | 0.2484 | 0.7628 |
| prompt L10 | 0.2662 | 0.1930 | 0.2484 | 0.2258 |
| prompt L20 | 0.2672 | 0.2086 | 0.2484 | 0.3617 |
| prompt L50 | 0.2660 | 0.2058 | 0.2484 | 0.1965 |
| prompt L100 | 0.2649 | 0.2091 | 0.2484 | 0.1799 |
| ptuning L10 | 0.2961 | 0.2533 | 0.7514 | 0.7719 |
| ptuning L20 | 0.2954 | 0.2663 | **0.7847** | 0.7658 |
| ptuning L50 | 0.2946 | **0.2796** | 0.7441 | **0.8012** |
| ptuning L100 | **0.2999** | 0.2572 | 0.7437 | 0.7674 |

**H2 is rejected as stated** — prefix trails on *both* generation datasets, not
just DialogSum (ROUGE-L $\approx$ 0.06 on DialogSum, token-F1 $\approx$ 0.09–0.12 on Dolly-IE:
the injected KV prefixes never learn to steer free-form decoder output). The
reframed finding is sharper:

- **P-Tuning is the robust prompt method**: within −1 to +5 points of LoRA r8
  depending on dataset (behind on DialogSum by 1.1, ahead on Dolly-IE by 5.2,
  PhraseBank 2.3, SEntFiN 0.3), flat in L. Its best row — PhraseBank 0.7847 at
  L20 — is the best *prompt-family* result on that dataset.
- **Prefix-Tuning is classification-only here**: it is the best *prompt-family*
  method on the clean SEntFiN split (0.8127 at L10) yet collapses on generation — and on
  PhraseBank its curve is non-monotonic (0.34 → 0.76 → 0.41 → 0.25), a
  spike-at-one-length signature we treat as contamination-suspect
  (sections 3.1, 5.9).
- **Prompt-tuning degenerates**: Macro-F1 pinned at exactly 0.2484 for every L
  on PhraseBank — a constant-output collapse — and 0.18–0.36 on SEntFiN. With
  10–100k trainable parameters there is too little signal to escape the
  backbone's prior; it never recovers.

### 5.5 Adapter results

| Bottleneck m | DialogSum (ROUGE-L) | Dolly-IE (token-F1) | PhraseBank (Macro-F1) | SEntFiN (Macro-F1) |
|---|---|---|---|---|
| m16 (0.27M) | 0.3075 | 0.2273 | 0.7652 | 0.8130 |
| m64 (1.06M) | 0.3163 | 0.2794 | 0.8034 | 0.8484 |
| m256 (4.21M) | 0.3289 | 0.3062 | 0.8360 | 0.8684 |

The adapter arm is the only method monotonically improved by its knob on *every*
dataset, and at m256 (4.21M trainable = 5.5% of the backbone) it is the best
PEFT method on all four supervised datasets — including Dolly-IE (0.3062 vs
LoRA's 0.2274), where its MLP-level capacity most separates it from the
attention-only rank methods. Adapter rows were produced on the GCP L4
reference rig (see section 4).

### 5.6 QLoRA vs LoRA (RQ2)

At matched rank (mean over seeds, all datasets):

| | LoRA | QLoRA (NF4) | Δ metric | peak GPU | train time |
|---|---|---|---|---|---|
| DialogSum ROUGE-L | 0.3002 | 0.2979 | −0.002 | 6.08 → 1.25 GB | 21.1 → 35.7 min |
| Dolly-IE token-F1 | 0.2119 | 0.1951 | −0.017 | 5.17 → 0.93 GB | 2.3 → 3.9 min |
| PhraseBank Macro-F1 | 0.7456 | 0.7332 | −0.012 | 1.07 → 0.34 GB | 1.3 → 3.0 min |
| SEntFiN Macro-F1 | 0.7435 | 0.7397 | −0.004 | 0.62 → 0.25 GB | 2.3 → 5.9 min |

QLoRA trades ~0.2–1.7 metric points for a 2.5–5.6× cut in peak GPU memory
(0.25–1.25 GB — the 4-bit backbone dominates the footprint), at 1.7–2.6× the
training time (dequantize-on-the-fly overhead). On a 15 GB T4 neither
method is memory-bound for Flan-T5-small, so QLoRA's RQ2 answer at this scale:
**measurable cost, no benefit unless the backbone outgrows the card** — the
 lever it buys is scale headroom, not accuracy.

### 5.7 Stability across seeds (H3)

Per-seed 3-seed means at r $\in$ {1,2} (std of per-seed means):

| Method | DialogSum | Dolly-IE | PhraseBank | SEntFiN (replication) |
|---|---|---|---|---|
| LoRA | 0.3013 / 0.2997 / 0.2995 — **std 0.0010** | 0.2139 / 0.2073 / 0.2146 — std 0.0040 | 0.7436 / 0.7469 / 0.7462 — **std 0.0017** | 0.7421 / 0.7450 / 0.7433 — **std 0.0015** |
| SimplexLoRA | 0.2982 / 0.2990 / 0.2981 — std 0.0005 | 0.2168 / 0.2049 / 0.2152 — std 0.0065 | 0.6603 / 0.6881 / 0.6616 — std 0.0157 | 0.7279 / 0.7283 / 0.7165 — std 0.0067 |
| QLoRA | 0.2969 / 0.2966 / 0.3001 — std 0.0019 | 0.1950 / 0.1947 / 0.1957 — **std 0.0005** | 0.7227 / 0.7393 / 0.7376 — std 0.0092 | 0.7404 / 0.7453 / 0.7335 — std 0.0059 |

(SEntFiN column: per-seed mean over r $\in$ {1,2} from the 3-seed replication.)

**H3 is supported.** LoRA is the only method whose seed-std stays at or under
0.004 on all four datasets (worst 0.0040 on Dolly-IE); QLoRA and SimplexLoRA
each win one dataset but blow past 0.005 elsewhere (SimplexLoRA's PhraseBank
spread is 3 points — the same instability that cost it H1). Practical rule the
data supports: LoRA r$\in${1,2} for a reproducible baseline, budget ~±0.007
seed noise on Dolly-IE regardless of method.

### 5.8 ChEBI-20 case study (RQ3)

Pre-registered bars: any PEFT arm with exact match < 0.0395 (50% of the
MolT5-Small full-FT reference 0.079) **fails**; survival needs $\ge$ 0.063 (80%).
MolT5 reference (Table 2, Edwards et al. 2022): Small exact 0.079 / validity
0.721, Base 0.081 / 0.772, Large 0.311 / 0.905 — with the caveat that MolT5 was
additionally pre-trained on molecule+text corpora.

| Arm | Exact match | Validity |
|---|---|---|
| LoRA r8 | 0.0000 | 0.5624 |
| LoRA r8 + trainable embeddings | 0.0000 | 0.5561 |
| LoRA r32 | 0.0003 | **0.8088** |
| QLoRA r8 | 0.0000 | 0.5424 |
| Prefix L24 | 0.0000 | 0.1785 |
| Adapter m64 | 0.0000 | 0.8164 |

![chebi_ladder](report/figures/chebi.png)

**RQ3 confirmed: every PEFT arm fails the pre-registered bar by two orders of
magnitude** (best exact match 0.0003 vs bar 0.0395 vs MolT5-Small 0.079). The
ladder's interesting split is validity: LoRA r32 and Adapter m64 generate
*syntactically valid SMILES* at 0.81–0.82 — matching MolT5-Small's 0.721
validity — while r8-sized arms sit at ~0.55 and Prefix at 0.18. So low-rank PEFT
learns the surface grammar of the output format but not the caption→molecule
mapping: the knowledge, not the capacity, is the binding constraint, and it
took full fine-tuning plus molecular domain-adaptive pre-training (MolT5) to
clear the bar. (Note: per-sample inspected failure examples were not preserved
in the kernel harvests; the aggregate validity-vs-exact-match divergence above
is the recorded failure evidence.)

### 5.9 Contaminated vs clean: does the ranking survive?

Best-config Macro-F1 per method, contaminated PhraseBank vs clean SEntFiN
replication:

| Method | PhraseBank (contaminated) | SEntFiN (clean) | Δ |
|---|---|---|---|
| full-FT | 0.8212 | 0.8847 | +0.063 |
| adapter | 0.8360 | 0.8684 | +0.032 |
| prefix | 0.7635 | 0.8127 | +0.049 |
| ptuning | 0.7847 | 0.8012 | +0.017 |
| lora | 0.7636 | 0.7979 | +0.034 |
| qlora | 0.7660 | 0.7957 | +0.030 |
| simplexlora | 0.7596 | 0.7924 | +0.033 |
| prompt | 0.2484 | 0.3617 | +0.113 |

Readings that matter:

1. **The headline survives**: adapter is the best PEFT method on both datasets,
   and the LoRA-family cluster (0.79–0.81 clean) stays within noise of its
   contaminated ordering (QLoRA edges LoRA on PhraseBank by 0.002, LoRA edges
   QLoRA clean by 0.002 — both inside seed noise). One comparison does move:
   on contaminated PhraseBank the adapter *leads* full-FT (0.8360 vs 0.8212,
   +1.5 points), while on the clean split the sign reverts (full-FT 0.8847 vs
   0.8684, +1.6 points for full-FT) — another contamination signature, and the
   reason the clean column is the reference.
2. **The prompt-family ranking flips**: P-Tuning > Prefix on contaminated
   PhraseBank, but Prefix > P-Tuning on the clean split — and Prefix's
   PhraseBank curve is the non-monotonic one-length spike (0.34/0.76/0.41/0.25)
   that looks exactly like a memorization artifact at one prompt length. The
   clean SEntFiN numbers are the ones to trust for any method claim.
3. **Clean beats contaminated for every method** (+0.017 to +0.113): SEntFiN
   headline-level 3-class is genuinely easier than PhraseBank sentence-level
   sentiment, so the absolute deltas are not themselves contamination
   evidence — the *shape* shifts (point 2) are.

## 6. Cost analysis

![compute](report/figures/compute.png)

| Method | Trainable params | % of backbone | Peak GPU (typical) | Train min / config | Gen latency (classification) |
|---|---|---|---|---|---|
| prompt (L20) | 20.5k | 0.03% | 1.10 GB | 1.2 | 40 ms |
| lora r1 | 43k | 0.06% | 1.07 GB | 1.3 | 48 ms |
| lora r8 | 344k | 0.45% | 1.08 GB | 1.3 | 48 ms |
| ptuning (L20) | 169k | 0.22% | 1.10 GB | 1.2 | 39 ms |
| simplexlora r2 | 66k | 0.09% | 1.10 GB | 1.3 | 49 ms |
| adapter m256 | 4.21M | 5.5% | 0.97 GB | 4.4 | 50 ms |
| qlora r2 | 86k | 0.11% | **0.34 GB** | 3.0 | 80 ms |
| full-FT | 77.0M | 100% | 1.46–6.24 GB | 1.4–12.0 | 38–1052 ms |

(Generation latency on DialogSum/Dolly-IE is 10–15× the classification tasks —
free-form decoding dominates. Adapter's higher train minutes reflect the GCP
L4 rig's slower per-epoch time, not the method: the adapter row's cost cells
were measured on the L4 reference rig (section 5.5), every other row on the
T4 reference rig. The full-FT ranges include fullft_dialogsum — the matrix's
longest single run at 12.0 train-min / 1052 ms; per-knob min–max ranges for
every method are in section 5.0.) The supervised-task PEFT arms run in
0.03–5.5% of the trainable parameters and stay in 0.25–1.3 GB peak memory at
classification scale (QLoRA lowest at 0.25–0.34 GB; the ChEBI generation arms
are the memory outlier at up to 8.0 GB — section 5.8); only full-FT needs the
T4's full headroom (up to 6.2 GB).

## 7. Hypothesis verdicts

| Hypothesis | Verdict | Evidence |
|---|---|---|
| H1 — SimplexLoRA gains most at r $\in$ {1,2} | **Rejected** | −0.076 (PhraseBank), −0.019 (SEntFiN), ties elsewhere; least seed-stable method (5.3, 5.7) |
| H2 — Prefix most competitive on small Dolly-IE | **Rejected as stated** | Prefix collapses on both generation tasks; reframed: P-Tuning is the robust prompt method, Prefix is classification-only (5.4) |
| H3 — LoRA most stable across seeds | **Supported** | Only method with seed-std $\le$ 0.004 on all four datasets (5.7) |
| RQ2 — QLoRA $\approx$ LoRA at matched rank | Supported with cost | −0.002 to −0.017 metric, 2.5–5.6× less memory, 1.7–2.6× slower (5.6) |
| RQ3 — PEFT fails far-domain, full-FT required | **Confirmed** | All arms $\le$ 0.0003 exact match vs 0.0395 bar; validity split shows grammar-without-chemistry (5.8) |

## 8. Conclusion

Five datasets, 118 configs, 166 runs, three parallel T4 workers and a $5
VPS. What the matrix actually says:

1. **Adapters win this scale.** At 5.5% trainable parameters the bottleneck
   adapter is the best PEFT method on all four supervised datasets — capacity
   inside the MLP beats rank in the attention weights at 77M.
2. **The LoRA family is a flat, stable plateau.** Rank 1–8 differences are
   noise-level; LoRA is the most reproducible method (H3); QLoRA is the memory
   lever, not an accuracy lever (RQ2); SimplexLoRA's learned allocation adds
   variance without signal (H1).
3. **The prompt family splits by task type.** P-Tuning is uniformly decent;
   prompt-tuning degenerates to constant outputs; prefix-tuning — the
   literature's generation darling — is our best prompt-family method on clean
   classification and our worst on generation.
4. **Contamination is a results-shape problem, not just a hygiene label.** The
   PhraseBank spike-at-one-length signature and the prefix/ptuning ranking flip
   against the clean SEntFiN replication are the concrete damage; the
   adapter-wins headline survives both datasets.
5. **Far-domain adaptation has a floor PEFT cannot cross.** On ChEBI-20 every
   PEFT arm learned valid-looking SMILES (up to 0.82 validity) while knowing
   nothing ($\le$ 0.0003 exact match); chemistry needed full fine-tuning plus
   molecular pre-training (MolT5).

The harness lesson is the fifth result: the 12-hour-cap / HAVE-skip / relaunch
pipeline turned 25 logged GPU-hours of training compute (1,500 train-minutes
over the 166 runs) into a completed 118-config matrix without a single lost
result — the infrastructure ran itself while the matrix ran.

## Appendix A. Run matrix

Generated from `core/configs/` + `configs/matrix/` (full YAMLs in-repo), status
per run in `core/results/results-*.csv` (4 session files, 166 deduped rows).
One config = one (method, knob, dataset) cell; runs exceed configs by the 48
3-seed replications of LoRA-family r $\in$ {1,2} on the four supervised
datasets (the SEntFiN replication runs are counted inside their method rows):

| Arm | Configs | Runs | Datasets | Sweep | Seeds |
|---|---|---|---|---|---|
| lora | 19 | 35 | 4 supervised + chebi20 ladder | r $\in$ {1,2,4,8}; chebi: r8, r32, r8+embed | 3 (r1,2) |
| qlora | 17 | 33 | 4 supervised + chebi20 ladder | r $\in$ {1,2,4,8}; chebi: r8 | 3 (r1,2) |
| simplexlora | 16 | 32 | 4 supervised | r $\in$ {1,2,4,8} | 3 (r1,2) |
| adapter | 13 | 13 | 4 supervised + chebi20 ladder | m $\in$ {16,64,256}; chebi: m64 | 1 |
| prefix | 17 | 17 | 4 supervised + chebi20 ladder | L $\in$ {10,20,50,100}; chebi: L24 | 1 |
| prompt | 16 | 16 | 4 supervised | L $\in$ {10,20,50,100} | 1 |
| ptuning | 16 | 16 | 4 supervised | L $\in$ {10,20,50,100} | 1 |
| fullft | 4 | 4 | 4 supervised (no chebi20) | — | 1 |
| **Total** | **118** | **166** | | | |
