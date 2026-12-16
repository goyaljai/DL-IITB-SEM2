# Simple Plan: read this first

This is the short, plain-English version of the project plan. The long version (`PLANNING_TECH_SPEC.md`) keeps all the technical detail; you only need it if you want the exact numbers.

You can ask about any part of this plan at any time. The easiest way is to name the task, for example "explain task D2" or "why is task H2 needed?".

---

## 1. What we are building, in five sentences

1. We take one small pretrained language model, **Flan-T5-small** (77 million weights).
2. We teach it four tasks: financial sentiment, answering questions from a passage, summarising chats, and describing molecules.
3. We teach it in about 12 different ways: retraining everything ("full fine-tuning"), or freezing the model and training only a tiny add-on (LoRA, adapters, learned prompts and so on).
4. For every method we measure how good the answers are, how many weights it trains, how much GPU memory and time it needs, and how fast the finished model answers.
5. We also build one newer method, **SimplexLoRA**, ourselves from scratch, and check whether it beats normal LoRA.

---

## 2. Words you will see

| Word | Meaning |
|------|---------|
| Fine-tuning | Training a pretrained model a bit more on your own task. |
| Full fine-tuning | Every weight in the model is trained. Best quality, most memory. |
| PEFT | "Parameter-efficient fine-tuning": freeze the model and train only a small add-on. |
| LoRA | Adds two small matrices next to some weight matrices and trains only those. |
| Rank (r) | How big LoRA's small matrices are. Bigger rank means more capacity and more weights. |
| QLoRA | LoRA, but the frozen model is stored in 4-bit to save memory. |
| DoRA | A LoRA variant that also learns the "size" of each weight column. |
| Adapter | A tiny extra network inserted inside each layer. |
| (IA)³ | Learns one scaling number per feature. The smallest add-on of all. |
| Prompt-Tuning / Prefix-Tuning / P-Tuning | Learn a few "virtual words" that are added to the input or to the attention layers. |
| SimplexLoRA | LoRA that decides by itself which layers deserve a bigger rank, within the same total budget. |
| Zero-shot | Using the model with no training at all. Our lower reference point. |
| Learning rate (LR) | How big each training step is. Each method gets 3 values tried, and the best is kept. |
| Epoch | One pass over the training data. |
| Validation / test set | Validation picks the best settings. Test is used once at the end for the final score. |
| Seed | A number that fixes the randomness. Different seeds show how much results wobble. |
| Macro-F1, ROUGE-L, token F1 | Quality scores from 0 to 100 (higher is better). Section 4 says which task uses which. |

---

## 3. How the work is organised: small tasks plus a judge

The work is split into **stages** (A to I), and each stage into **small tasks**. Every task has a **judge check**: a pass/fail test written in advance from this plan.

**The rule: we never start the next task until the judge says PASS for the current one.** So a mistake is caught right where it happens, and a wrong implementation can never run all the way through hours of experiments.

The judge works at three levels:

1. **Automatic checks in the notebook.** After each task, a check cell compares what the code produced with what the plan says it must produce, for example "LoRA must train exactly 344,064 weights". If anything is off, the cell stops with a red `JUDGE FAIL` message that says what is wrong. Nothing after it runs.
2. **Run guards during experiments.** An "experiment" here means one of the real training jobs on Colab in Stage H. For example, H1 trains every method with 3 learning rates on PhraseBank: 43 runs and about 2 hours of GPU time. Every run is watched: if the loss becomes NaN (training broke), the loss doesn't go down (nothing is being learned), or most answers are nonsense (for example "the the the" instead of "positive"), that run stops with `GUARD FAIL`. The whole job stops if **its first training run** fails or **three runs in a row** fail, instead of running all 43 with a broken setup. (A single failure later in a job, such as one learning rate that is too high, is recorded as a result and the job continues.)
3. **Independent review after each stage.** When a stage is finished, a separate AI reviewer reads the code and this plan side by side and lists any mismatch. I fix those before the next stage, and you see the review result.

---

## 4. The four datasets

| Dataset | What the model must do | Score used |
|---------|------------------------|------------|
| Financial PhraseBank | Read a finance news sentence and answer positive / neutral / negative | Macro-F1 |
| Dolly-15K (information extraction part) | Read a passage and answer a question about it | Token F1 |
| DialogSum | Summarise a short conversation | ROUGE-L |
| ChEBI-20 (our 4th dataset) | Read a molecule written in chemical notation (SMILES) and describe it in English | ROUGE-L |

**Why ChEBI-20 is the dataset where LoRA should struggle:** the chemical notation is almost absent from what the model learned before. Research shows that LoRA falls furthest behind full fine-tuning on data far from what the model already knows. A quick pilot (task H2) confirms this before we spend hours on it.

Two more sets are used only for testing, never for training:
- **Financial tweets** test whether a PhraseBank-trained model still works on a different writing style.
- **SST-2 movie reviews** test whether the model forgot something it could already do.

---

## 5. Stages and small tasks

Status words: **Done** (judge passed), **Done on Mac** (judge passed on the Mac; still to be confirmed on the Colab T4), **Colab only** (needs an NVIDIA GPU, so it can only be judged on Colab), **Not started**.

### Stage A: Setup

| Task | What it does | Judge passes when | Status |
|------|--------------|-------------------|--------|
| A1 | Install the libraries (same versions on the Mac and on Colab) | All libraries import, and the versions match the pinned list | Done on Mac |
| A2 | Load Flan-T5-small and ask it one question | The model has 76,961,152 weights and answers a sentiment question sensibly | Done |

### Stage B: Data

| Task | What it does | Judge passes when | Status |
|------|--------------|-------------------|--------|
| B1 | Load Financial PhraseBank and split it 80/10/10 | 4,846 sentences; 3,876 / 485 / 485; all 3 labels in every split | Done |
| B2 | Load Dolly information-extraction questions | Only that category is kept; nothing is longer than the limits; the number dropped is reported | Done |
| B3 | Load DialogSum | 12,460 train and 500 validation; test is 500 conversations with 3 reference summaries each | Done |
| B4 | Download ChEBI-20 and take fixed subsets | 10,000 training and 1,000 test pairs; less than 0.5% unknown tokens | Done (0% after fixing the backslash) |
| B5 | Load the tweets and SST-2 test sets | 2,388 tweets and 872 reviews, labels mapped to words | Done |
| B6 | Turn each example into the model's prompt | One printed example per dataset looks right | Done |

### Stage C: Scoring

| Task | What it does | Judge passes when | Status |
|------|--------------|-------------------|--------|
| C1 | Score functions (Macro-F1, token F1, ROUGE, BLEU) | Hand-made examples give the known answers (a perfect answer scores 100, an empty one 0) | Done |

### Stage D: The methods (one task per family)

Each task also runs a tiny "can it learn?" test: 32 training steps on 64 examples, where the loss must go down.

| Task | Methods | Judge passes when | Status |
|------|---------|-------------------|--------|
| D1 | Zero-shot and full fine-tuning | 0 and all 76,961,152 weights trainable; full fine-tuning learns | Done on Mac |
| D2 | LoRA and DoRA | Exactly 344,064 and 362,496 trainable weights; both learn | Done on Mac |
| D3 | QLoRA (needs an NVIDIA GPU) | 344,064 trainable; frozen weights really stored in 4-bit; memory lower than LoRA | Colab only |
| D4 | Prefix-Tuning, Prompt-Tuning, P-Tuning | 3,356,672 / 10,240 / 338,944 trainable weights; all learn; PEFT's prefix leaves the encoder unchanged | Done on Mac |
| D5 | Bottleneck adapter and (IA)³ | 532,992 and 34,816 trainable weights; both learn | Done on Mac |
| D6 | LoRA + Prefix, LoRA + Adapter, plus two AdapterHub reference runs | The LoRA part has the same 344,064 weights as D2; all learn | Done on Mac |

### Stage E: SimplexLoRA from scratch

| Task | What it does | Judge passes when | Status |
|------|--------------|-------------------|--------|
| E1 | Our own LoRA layer, inserted into the model | With identical weights it gives the same outputs as the library's LoRA (difference < 0.00001) | Done |
| E2 | The "simplex projection" that keeps the importance weights valid | Results are never negative, always sum to the number of adapters, and match an independent solver | Done |
| E3 | The rank search (5 rounds of 10 steps) | The total rank never exceeds LoRA's budget (384); importance weights only learn during the search | Done on Mac |
| E4 | Merging the add-on into the model for fast answers | Merged and unmerged models give the same outputs; PEFT LoRA with the learned ranks has the same weight count and, after the same training, a similar validation score (within 15 points) | Done on Mac |

**Our interpretation of one detail:** the paper says the importance weights get "specialized update steps" with learning rate 5. We use a plain gradient step (SGD) for them, because an Adam-style step that large would make every weight jump by ±5 each step.

### Stage F: Training and measuring

| Task | What it does | Judge passes when | Status |
|------|--------------|-------------------|--------|
| F1 | The training function (same for every method), built on the Hugging Face `Trainer` | Every method's loss goes down in the quick test; no NaN loss | Done on Mac |
| F2 | Memory and time measurement | Numbers are recorded; LoRA uses less memory than full fine-tuning | Time done; memory Colab only |
| F3 | Speed test (merged vs unmerged) | Merging doesn't change the outputs (including the LoRA part of LoRA + Prefix and LoRA + Adapter); the speed test produces timings | Done on Mac |
| F4 | Results log (one line per run, saved to Google Drive) | Re-running a cell skips runs that already finished, and retries runs that crashed or ran out of memory (out of memory only counts as a result in the memory study H7) | Done |

### Stage G: The Colab notebooks

The project is delivered as **one notebook per stage**, written in the lecturer's style: a short explanation, then the code, then a parameter count or result, then a judge cell. Training uses the Hugging Face `Trainer`, as in the lecturer's notebook.

| Notebook | Contains | Stages |
|----------|----------|--------|
| `1_data.ipynb` | Setup, the four datasets, prompts, scoring functions | A, B, C |
| `2_methods.ipynb` | Every method, one section each, with a short training demo on PhraseBank; the training and measuring functions | D, F |
| `3_simplexlora.ipynb` | SimplexLoRA built from scratch, with its tests | E |
| `4_experiments.ipynb` | Smoke test, then one cell per experiment (H1 to H9) | G2, H |
| `5_results.ipynb` | Tables, charts and answers to the nine questions | I |

| Task | What it does | Judge passes when | Status |
|------|--------------|-------------------|--------|
| G1 | Move the code into the five notebooks | Each notebook runs top to bottom on a Colab T4 with every judge cell passing | Done on Mac |
| G2 | "Smoke test": every method trains for a few steps, plus one run of each other kind (memory, speed, forgetting) | All 26 smoke runs finish on the T4 (24 on the Mac, without QLoRA); saved models reload with the same score; real minutes per run are printed | Done on Mac |

Notebook 5 was tested on a made-up results log that has the same shape as the real one, so every table and chart is known to work before the real numbers arrive.

### Stage H: Experiments on Colab (most important first)

| Task | Experiment | Time on a T4 (estimate) | Judge passes when |
|------|------------|-------------------------|-------------------|
| H1 | Try 3 learning rates for every method on PhraseBank | ~2 h | Full fine-tuning clearly beats zero-shot (the cell prints CHECK OK); every method has a chosen learning rate (chosen only after all 3 of its runs finish) |
| H2 | ChEBI-20 pilot: is LoRA really weak there? | ~25 min | Prints the verdict; if LoRA is not weak, switch to the backup direction |
| H3 | Two more seeds on PhraseBank | ~1.5 h | Seeds agree within a few points |
| H4 | Every method on Dolly, 3 seeds | ~3 h | Every method has a score |
| H5 | Main methods on DialogSum | ~2.5 h | Every method has a score |
| H6 | Main methods on ChEBI-20 | ~2 h | Every method has a score |
| H7 | Memory vs batch size (full FT, LoRA, QLoRA) | ~20 min | Memory rises with batch size; QLoRA lowest |
| H8 | Speed test of every finished model | ~1.5 h | Every mergeable method has merged and unmerged numbers (notebook 5 checks this) |
| H9 | Extra studies: remaining methods (H9a), rank (H9b), number of virtual tokens (H9c), little data (H9d), forgetting (H9e) | ~6–8 h | Each study's table is complete |

H1 to H8 are the must-haves (about 14 GPU hours). H9 is done if time allows. Running all of it on free Colab is tight, so **Colab Pro (or pay-as-you-go units) is strongly recommended.**

Each experiment is one cell in `4_experiments.ipynb` that just says `run_plan("H1")` and so on. The financial-tweets test (question Q7) happens automatically inside H1 and H3.

### Stage I: Results

| Task | What it does | Judge passes when |
|------|--------------|-------------------|
| I1 | Tables per dataset: score, trainable weights, memory, time, speed | No empty cells for the must-have experiments; trainable-weight counts match Stage D exactly |
| I2 | Charts in the lecturer's style: score per method, trainable weights (log scale), score vs weights | Charts saved and shown in the notebook |
| I3 | Answers to the nine project questions, one short paragraph each | Every question has a number behind its answer (notebook 5 drafts them with the numbers filled in) |

---

## 6. Where we are now (13 Dec, early morning)

- **Planning:** done.
- **Code:** all five notebooks are written and pass every judge check on the Mac, including the smoke test. Only the GPU-only parts (QLoRA and memory measurement) are still unchecked; they run for the first time on Colab.
- **Independent review (judge level 3):** done. No blockers. Its fixes are in: learning rates are chosen only after all 3 have finished; out-of-memory outside the memory study is retried; the two combinations are timed merged; every speed run re-times the base model; cost tables use one GPU type; ChEBI-20 BLEU is computed exactly like MolT5; SimplexLoRA's PEFT cross-check also compares scores.
- **Experiments:** not started. The next step is running notebooks 1 to 4 (up to the smoke test) on a Colab T4.

**Decisions so far:** one notebook per stage; Hugging Face `Trainer` for training; all three judge levels.

## 7. How to run it on Colab

1. Upload the five notebooks (`1_data.ipynb` to `5_results.ipynb`) into a Google Drive folder called **`DLEndSem`** directly inside "My Drive". Uploading the `data_cache` folder too is optional; it saves the downloads.
2. Open `1_data.ipynb` from Drive with Google Colab. Choose `Runtime → Change runtime type → T4 GPU`.
3. `Runtime → Run all`. The first cell asks for permission to use your Drive and installs the pinned library versions. Every check must print `JUDGE PASS`.
4. Do the same with `2_methods.ipynb` (about 10 minutes) and `3_simplexlora.ipynb` (about 3 minutes). On Colab, QLoRA is checked too.
5. Open `4_experiments.ipynb`. Run the cells from the top **down to and including the smoke test** (about 15 minutes). Then run the experiment cells one at a time: H1, H2, and so on.
6. If Colab disconnects: reconnect, run the first code cell again, then re-run the experiment cell. Finished runs are skipped.
7. Open `5_results.ipynb` any time to see the tables and charts so far.

All results go to `DLEndSem/results/` and trained weights to `DLEndSem/artifacts/` on your Drive.

## 8. Suggested days

| Day | Goal |
|-----|------|
| Sun 13 Dec | Upload to Drive; notebooks 1–3 and the smoke test on Colab; start H1 |
| Mon 14 Dec | H1, H2, H3 |
| Tue 15 Dec | H4, H5, H6 |
| Wed 16 Dec | H7, H8, start H9 |
| Thu 17 Dec | Finish H9; stage I (tables, charts, answers) |
| Fri 18 Dec | Submission |

---

## 9. Common questions

**Why Flan-T5-small?** It was chosen in the project slides. It is small enough that even full fine-tuning fits on a free Colab GPU, so every method can be compared on the same hardware.

**Why are there two libraries (PEFT and AdapterHub)?** PEFT has most methods. AdapterHub is the only one that can combine LoRA with a prefix or an adapter. The lecturer's notebook used both.

**What are the two "AdapterHub reference runs"?** LoRA and Prefix built with AdapterHub on their own. Without them we couldn't tell whether a combination is better because combining helps, or just because the library is different.

**Why does each method get its own learning rate?** Methods with very few weights need much bigger steps. Using one learning rate for all would make some methods look bad unfairly.

**What happens if Colab disconnects?** Every finished run is saved to Google Drive. Re-running the same cell skips finished runs and continues where it stopped.
