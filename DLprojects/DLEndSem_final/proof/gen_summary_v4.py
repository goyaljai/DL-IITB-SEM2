
import csv, math, statistics as st
T = '/workspace/nb5run/results_v4/tables/'
BT = chr(96)
def c(x): return BT + x + BT
def rd(f): return list(csv.DictReader(open(T + f, encoding='utf-8-sig')))
DS = ['sentfin', 'dolly', 'dialogsum', 'chebi']
DL = {'sentfin': 'Sentiment (SEntFiN)', 'dolly': 'Extraction (Dolly)', 'dialogsum': 'Summaries (DialogSum)', 'chebi': 'Molecules (ChEBI-20)'}
MET = {'sentfin': 'Macro-F1', 'dolly': 'Token F1', 'dialogsum': 'ROUGE-L', 'chebi': 'ROUGE-L'}
main = {d: {r['key'].strip(): r for r in rd('main_%s.csv' % d)} for d in DS}
ORDER = ['full_ft', 'lora', 'dora', 'qlora', 'simplexlora', 'prefix', 'prompt', 'ptuning', 'adapter', 'ia3', 'lora_prefix', 'lora_adapter', 'lora_ah', 'prefix_ah']
for k in ORDER + ['zero_shot']:
    assert all(k in main[d] for d in DS), k
NAME = {k: main['sentfin'][k]['method'].replace('(IA)3', '(IA)³') for k in ORDER + ['zero_shot']}
def f(x): return float(x) if x not in ('', None, 'nan') else float('nan')
def sc(d, k): return f(main[d][k]['score'])
def sd(d, k): return f(main[d][k]['std'])
def gr(d, k): return f(main[d][k]['gain_recovered'])
PEFT = [k for k in ORDER if k != 'full_ft']
best = {d: max(PEFT, key=lambda k: sc(d, k)) for d in DS}
def cell(d, k):
    if k == 'zero_shot': return '%.1f' % sc(d, k)
    s = '%.1f ± %.1f' % (sc(d, k), sd(d, k))
    assert main[d][k]['seeds'].strip() in ('3', '3.0'), (d, k, main[d][k]['seeds'])
    return '**' + s + '**' if best[d] == k else s
avg = {k: st.mean(gr(d, k) for d in DS) for k in ORDER}
cm = {r['key'].strip(): r for r in rd('common_token_f1.csv')}
cg = {r['key'].strip(): r for r in rd('common_gain_recovered.csv')}
ood = {r['method']: r for r in rd('ood_tweets.csv')}
low = rd('low_data.csv'); fg = rd('forgetting.csv'); lr = rd('lora_rank.csv'); vt = rd('virtual_tokens.csv')
mem = rd('memory_vs_batch.csv'); sp = rd('speed_sentfin.csv'); sx = rd('simplexlora_ranks.csv')
L = []
A = L.append
fs = sc('sentfin', 'full_ft')
A('# Results summary: parameter-efficient fine-tuning of FLAN-T5-small (final results, v4: sentiment = SEntFiN 1.0)')
A('')
A('**Question.** How close can parameter-efficient fine-tuning (PEFT) methods get to full fine-tuning of FLAN-T5-small (about 77M weights), and at what cost in trainable weights, memory, speed and forgetting?')
A('')
A('**Why v4.** FLAN-T5 was instruction-tuned on Financial PhraseBank, so the earlier sentiment numbers were partly measuring memorisation. v4 replaces PhraseBank with **SEntFiN 1.0** (entity-level sentiment in Indian financial news headlines), reruns every sentiment experiment on RunPod with the same per-method learning rates, and fills every DialogSum and ChEBI-20 cell with 3 seeds. Every cell in the tables below is a 3-seed mean ± std; nothing is "not run".')
A('')
A('**Short answer.**')
A('- **Sentiment (SEntFiN):** full fine-tuning scores %.1f; LoRA + Adapter (%.1f) and the bottleneck adapter (%.1f) come within 1 point. Zero-shot is only %.1f, so unlike PhraseBank the task really has to be learned.' % (fs, sc('sentfin','lora_adapter'), sc('sentfin','adapter'), sc('sentfin','zero_shot')))
A('- **Extraction (Dolly):** LoRA + Adapter scores %.1f and beats full fine-tuning (%.1f).' % (sc('dolly','lora_adapter'), sc('dolly','full_ft')))
A('- **Summaries (DialogSum):** LoRA + Adapter scores %.1f against %.1f for full fine-tuning.' % (sc('dialogsum','lora_adapter'), sc('dialogsum','full_ft')))
A('- **Molecules (ChEBI-20):** every cheap method falls short; the best is LoRA + Adapter at %.1f against %.1f. Plain LoRA reaches only %.1f.' % (sc('chebi','lora_adapter'), sc('chebi','full_ft'), sc('chebi','lora')))
A('')
A('**LoRA + Adapter** is the best all-rounder: averaged over the four datasets it recovers %.0f%% of full fine-tuning\'s improvement while training 1.13%% of the weights. The bottleneck adapter (%.0f%%) and SimplexLoRA (%.0f%%) follow. (IA)³ is the cheapest strong option (%.0f%% with 0.05%% of the weights). Prompt and prefix tuning are clearly weaker.' % (avg['lora_adapter'], avg['adapter'], avg['simplexlora'], avg['ia3']))
A('')
A('## Setup in brief')
A('')
A('| Dataset | Task | Main score | Training examples |')
A('|---|---|---|---|')
A('| Sentiment (SEntFiN 1.0) | Sentiment toward a named entity in a financial news headline: positive / neutral / negative | Macro-F1 | 4,000 (headline, entity) pairs (stratified cap of 11,458) |')
A('| Extraction (Dolly) | Pull the facts a question asks for out of a passage | Token F1 | 950 |')
A('| Summaries (DialogSum) | Summarise an everyday two-person conversation | ROUGE-L | 12,460 |')
A('| Molecules (ChEBI-20) | Write an English description of a molecule given as a SMILES string | ROUGE-L | 10,000 (fixed subset) |')
A('')
A('**SEntFiN data.** Source: Hugging Face ' + c('tasksource/sentfin') + ' (revision ' + c('d6294b768091ae7198051294c7fdeee2fbfbd224') + '), the SEntFiN 1.0 CSV from github.com/pyRis/SEntFiN (Sinha et al.). After repairing 13 quoting errors, removing duplicates and dropping contradictory labels: 14,318 (headline, entity) pairs from 10,679 headlines (neutral 5,466, positive 5,054, negative 3,798).')
A('- One example per (headline, entity) pair. Prompt: "Classify the sentiment of this financial news headline toward the named entity as positive, neutral, or negative. Headline: {h} Entity: {e} Sentiment:".')
A('- Split 80/10/10 **by headline** (all pairs of a headline stay in one split), stratified by each headline\'s majority label, seed 42: train 11,458 pairs, validation 1,424, test 1,436. Train is capped to a stratified 4,000 pairs (seed 42; neutral 1,524, positive 1,410, negative 1,066) to keep runs comparable in cost.')
A('- Out-of-domain tweets use the same prompt with entity "overall".')
A('')
A('- Scores are test-set scores on a 0–100 scale; higher is better.')
A('- Each method uses one fixed learning rate, chosen earlier on validation data and reused unchanged on all four datasets and all seeds. The best epoch is picked on validation, so the test set was never used to make a choice.')
A('- Every score is the mean ± standard deviation over 3 seeds (42, 43, 44). Zero-shot (no training) has no spread.')
A('- **Gain recovered** = (method − zero-shot) ÷ (full fine-tuning − zero-shot) × 100. 100% means "as good as full fine-tuning"; below 0% means worse than the untrained model.')
A('')
A('## Master comparison')
A('')
A('| Method | Trainable weights | Share of model | ' + ' | '.join('%s, %s' % (DL[d], MET[d]) for d in DS) + ' |')
A('|---|---|---|---|---|---|---|')
for k in ['zero_shot'] + ORDER:
    m = main['sentfin'][k]
    tw = int(f(m['trainable'])) if k != 'zero_shot' else 0
    A('| %s | %s | %s | %s |' % (NAME[k] if k != 'zero_shot' else 'Zero-shot (no training)', format(tw, ','), ('%.2f%%' % f(m['pct_trainable'])) if k != 'full_ft' else '100%', ' | '.join(cell(d, k) for d in DS)))
A('')
A('- Bold marks the best PEFT method on each dataset.')
A('- Sources: ' + ', '.join(c('results/tables/main_%s.csv' % d) for d in DS) + '. The shareable picture of this table is ' + c('results/share/peft_f1_scores_v4.png') + '.')
A('- For Prefix-Tuning, P-Tuning and the prefix controls, the trainable-weight count includes a small network used only during training.')
A('')
A('### Gain recovered (% of full fine-tuning\'s improvement over zero-shot)')
A('')
A('| Method | ' + ' | '.join(DL[d] for d in DS) + ' | Average |')
A('|---|---|---|---|---|---|')
for k in sorted(PEFT, key=lambda k: -avg[k]):
    A('| %s | %s | %.1f |' % (NAME[k], ' | '.join('%.1f' % gr(d, k) for d in DS), avg[k]))
A('')
A('Source: ' + c('results/tables/gain_recovered.csv') + ' (average computed from it).')
A('')
A('## Same metric on every dataset: Token F1')
A('')
A('The four datasets use different main metrics (Macro-F1, Token F1, ROUGE-L), so their raw numbers cannot be compared with each other. To compare on one scale, Token F1 (the Dolly metric: word overlap between the answer and the reference, SQuAD-style normalisation) was recomputed for every method on all four datasets **from the saved test predictions, without retraining**. On SEntFiN the answer is one word, so Token F1 equals accuracy. DialogSum uses its primary reference summary. The original per-dataset metrics above are unchanged.')
A('')
A('| Method | ' + ' | '.join(DL[d] for d in DS) + ' |')
A('|---|---|---|---|---|')
def cc(r, d):
    m = f(r[d + '_mean']); s = f(r[d + '_std'])
    return '%.2f' % m if math.isnan(s) else '%.2f ± %.2f' % (m, s)
for k in ['zero_shot'] + sorted(PEFT + ['full_ft'], key=lambda k: -f(cg[k]['average'])):
    r = cm[k]
    if k != 'zero_shot': assert all(r[d + '_seeds'].strip() in ('3', '3.0') for d in DS), k
    A('| %s | %s |' % (NAME[k] if k != 'zero_shot' else 'Zero-shot (no training)', ' | '.join(cc(r, d) for d in DS)))
A('')
A('**Gain recovered on the common metric** (% of full fine-tuning\'s Token-F1 improvement over zero-shot):')
A('')
A('| Method | ' + ' | '.join(DL[d] for d in DS) + ' | Average |')
A('|---|---|---|---|---|---|')
for k in sorted(PEFT, key=lambda k: -f(cg[k]['average'])):
    r = cg[k]
    A('| %s | %s | %.1f |' % (NAME[k], ' | '.join('%.1f' % f(r[d]) for d in DS), f(r['average'])))
A('')
top = sorted(PEFT, key=lambda k: -f(cg[k]['average']))
A('- On one common scale the ranking is the same as with the native metrics: **%s** keeps %.0f%% of full fine-tuning\'s gain on average, then %s (%.0f%%) and %s (%.0f%%).' % (NAME[top[0]], f(cg[top[0]]['average']), NAME[top[1]], f(cg[top[1]]['average']), NAME[top[2]], f(cg[top[2]]['average'])))
A('- ChEBI-20 is still the hardest dataset for every cheap method, and Prefix-Tuning and Prompt-Tuning stay at or below zero-shot on average.')
A('- Sources: ' + c('results/tables/common_token_f1.csv') + ', ' + c('results/tables/common_gain_recovered.csv') + ' (made by ' + c('proof/common_metric.py') + '); picture: ' + c('results/share/peft_common_metric_v4.png') + '.')
A('')
A('## Results per dataset, with likely reasons')
A('')
A('The reasons below are interpretations, not separately tested claims. They follow the "Why these results" slide of the final deck.')
A('')
def rank_line(d, ks):
    return ', '.join('%s %.1f' % (NAME[k], sc(d, k)) for k in ks)
for d in DS:
    srt = sorted(PEFT, key=lambda k: -sc(d, k))
    A('### %s, %s' % (DL[d], MET[d]))
    A('- **Best PEFT method: %s, %.1f ± %.1f** (%.1f%% of the gain); full fine-tuning %.1f ± %.1f; zero-shot %.1f.' % (NAME[srt[0]], sc(d, srt[0]), sd(d, srt[0]), gr(d, srt[0]), sc(d,'full_ft'), sd(d,'full_ft'), sc(d,'zero_shot')))
    A('- Next: ' + rank_line(d, srt[1:7]) + '.')
    A('- Weakest: ' + rank_line(d, srt[-4:]) + '.')
    below = [k for k in PEFT if sc(d, k) < sc(d, 'zero_shot')]
    if below: A('- Below zero-shot: ' + ', '.join(NAME[k] for k in below) + '.')
    if d == 'sentfin':
        A('- LoRA + Prefix is unstable here: one seed (43) collapsed to 23.6, an almost one-label answer, while seeds 42 and 44 reached 64.2 and 70.3; that is why its std is 25.4.')
        A('- **Likely reason:** entity-level sentiment is a new answer format (the label depends on which entity is named, and zero-shot gets only %.1f), but the model already understands financial language, so adapters and low-rank methods recover 88–99%% with about 1%% of the weights. Learned prompts cannot express this well.' % sc(d,'zero_shot'))
    elif d == 'dolly':
        A('- **Likely reason:** there are only 950 training examples. Updating all 77M weights can overfit them, while a small add-on acts like a regulariser, which lets LoRA + Adapter edge past full fine-tuning. The gap is within the seed spread, so read it as "matches or beats".')
    elif d == 'dialogsum':
        A('- **Likely reason:** long summaries need more ability to rewrite text than a small add-on gives, but the model already writes English, so the gap stays small.')
    else:
        A('- LoRA and DoRA vary a lot between seeds (std %.1f and %.1f).' % (sd(d,'lora'), sd(d,'dora')))
        A('- **Likely reason:** SMILES strings are a new "language" the model never saw in pretraining (zero-shot %.1f). Learning it needs broad changes across the model. The rank study supports this: giving LoRA more capacity keeps improving the score.' % sc(d,'zero_shot'))
    A('')
A('## Efficiency: trainable weights, memory and speed')
A('')
A('**Quality vs. cost, averaged over the four datasets** (% of full fine-tuning\'s improvement): ' + ', '.join('%s %.0f%% (%.2f%% of weights)' % (NAME[k], avg[k], f(main['sentfin'][k]['pct_trainable'])) for k in sorted(PEFT, key=lambda k: -avg[k])) + '.')
A('- **Best quality per weight:** (IA)³ gets %.0f%% on average while training only 0.05%% of the weights (34,816).' % avg['ia3'])
A('- **More weights do not mean better scores:** Prefix-Tuning trains 4.18%% and LoRA + Prefix 12.12%%, yet they average %.0f%% and %.0f%%.' % (avg['prefix'], avg['lora_prefix']))
sxd = {d: gr(d,'simplexlora') - gr(d,'lora') for d in DS}
A('- **SimplexLoRA vs. LoRA:** SimplexLoRA beats plain LoRA on %d of 4 datasets (difference in gain recovered: %s) with no more weights. Its rank search keeps a total rank of %s–%s out of 384 and mainly moves rank between layers.' % (sum(v > 0 for v in sxd.values()), ', '.join('%s %+.1f' % (DL[d], sxd[d]) for d in DS), min(r['total_rank'] for r in sx), max(r['total_rank'] for r in sx)))
A('- Charts: ' + c('results/figures/trainable_weights.png') + ', ' + c('results/figures/score_vs_weights.png') + '.')
A('')
A('**Training memory** (Summaries (DialogSum), 100 steps, peak MB; ' + c('results/tables/memory_vs_batch.csv') + '):')
A('')
A('| Method | Batch 8 | Batch 16 | Batch 32 |')
A('|---|---|---|---|')
for r in mem:
    A('| %s | %s |' % (r[''], ' | '.join(format(round(f(r[b])), ',') for b in ('batch 8', 'batch 16', 'batch 32'))))
A('')
A('QLoRA saves only 1–3% over LoRA, likely because in a tiny model the activations, not the weights, take most of the memory.')
A('')
A('**Answering speed** (Sentiment (SEntFiN), forward-pass time relative to the plain model, batch 1; 1.00 = same speed; ' + c('results/tables/speed_sentfin.csv') + '):')
spd = {}
for r in sp: spd.setdefault(r['version'], []).append('%s %.2f' % (r['method'].replace('(IA)3', '(IA)³'), f(r['forward_vs_base'])))
VN = {'unmerged': 'Unmerged', 'merged': 'Merged into the base weights', 'merged_fp32_base': 'QLoRA merged into a full-precision base'}
for v in spd: A('- %s: %s.' % (VN.get(v, v), ', '.join(x for x in spd[v] if not x.startswith('Zero-shot'))))
A('')
A('## Out-of-domain test: financial tweets')
A('')
A('Every SEntFiN model was also scored, unchanged, on financial tweets (same three labels, entity "overall", a very different writing style; ' + c('results/tables/ood_tweets.csv') + ', ' + c('results/figures/ood_tweets.png') + ').')
A('')
A('| Method | Sentiment (SEntFiN) | Tweets | Drop |')
A('|---|---|---|---|')
for r in ood.values():
    A('| %s | %.1f | %.1f | %.1f |' % (r['method'].replace('(IA)3', '(IA)³'), f(r['in_domain']), f(r['tweets']), f(r['drop'])))
dr = [f(r['drop']) for r in ood.values()]
bt = max(ood.values(), key=lambda r: f(r['tweets']))
A('')
A('- The average drop over all rows is %.1f points. Best tweet score: %s, %.1f.' % (st.mean(dr), bt['method'], f(bt['tweets'])))
A('- The models that are best in-domain lose the most; zero-shot drops least because it had little to lose.')
A('')
A('## Extra studies')
A('')
A('### LoRA rank (' + c('results/tables/lora_rank.csv') + ', ' + c('qlora_rank.csv') + '; seed 42)')
A('')
A('| Dataset | Target layers | Rank | Score |')
A('|---|---|---|---|')
for r in lr: A('| %s | %s | %s | %.1f |' % (DL[r['dataset']], r['targets'], r['rank'], f(r['score'])))
A('')
A('Sentiment gains a little from more rank; ChEBI-20 keeps improving up to rank 256, consistent with it needing more capacity.')
A('')
A('### Number of virtual tokens (Sentiment (SEntFiN); ' + c('results/tables/virtual_tokens.csv') + '; seed 42)')
A('')
A('| Virtual tokens | Prefix-Tuning | Prompt-Tuning | P-Tuning |')
A('|---|---|---|---|')
for r in vt: A('| %s | %.1f | %.1f | %.1f |' % (r['virtual tokens'], f(r['Prefix-Tuning']), f(r['Prompt-Tuning']), f(r['P-Tuning'])))
A('')
A('### Little training data (Sentiment (SEntFiN); ' + c('results/tables/low_data.csv') + '; 3 seeds per point)')
A('')
ns = sorted({int(f(r['n'])) for r in low})
meths = []
for r in low:
    if r['method'] not in meths: meths.append(r['method'])
A('| Method | ' + ' | '.join('%d pairs' % n for n in ns) + ' |')
A('|---|' + '---|' * len(ns))
for m in meths:
    row = {int(f(r['n'])): r for r in low if r['method'] == m}
    A('| %s | %s |' % (m.replace('(IA)3', '(IA)³'), ' | '.join(('%.1f ± %.1f' % (f(row[n]['mean']), f(row[n]['std'])) + ('' if row[n]['seeds'].strip() in ('3', '3.0') else ' (%s seeds)' % row[n]['seeds'].strip())) if n in row else '–' for n in ns)))
A('')
A('Full fine-tuning is best at every training-set size. Two Prompt-Tuning low-data runs (128 pairs seed 43, 512 pairs seed 42) failed the training-loss guard and are excluded, so those two cells average 2 seeds.')
A('')
A('### Forgetting (all four datasets; ' + c('results/tables/forgetting.csv') + ')')
A('')
A('Each model trained on one dataset is scored on SST-2 (general sentiment) and the other three datasets; drop = zero-shot − new score (positive = forgot).')
A('')
fgm = {}
for r in fg:
    vals = [f(r[x]) for x in ('sst2', 'sentfin', 'dolly', 'dialogsum', 'chebi') if r[x] not in ('', None)]
    fgm.setdefault(r['method'], []).extend(vals)
A('| Method | Average drop (points) |')
A('|---|---|')
for m, v in sorted(fgm.items(), key=lambda kv: st.mean(kv[1])): A('| %s | %.1f |' % (m.replace('(IA)3', '(IA)³'), st.mean(v)))
A('')
A('The full fine-tuning models for Dolly, DialogSum and ChEBI-20 were re-trained with the same code, config and seed for these probes (their weights had not been stored); the reported main scores are the original runs.')
A('')
A('## Which technique when')
A('')
A('- **Best quality at low cost on any task:** LoRA + Adapter (%.0f%% average, 1.13%% of weights).' % avg['lora_adapter'])
A('- **Cheapest strong option:** (IA)³ (%.0f%% average with 0.05%% of the weights), which also forgets least.' % avg['ia3'])
A('- **Need to merge into the base model for full speed:** LoRA, DoRA, SimplexLoRA or (IA)³.')
A('- **Genuinely new domain (ChEBI-20) or very little data:** full fine-tuning.')
A('- **Avoid** Prompt-Tuning and Prefix-Tuning on a model this small, and treat LoRA + Prefix as unstable.')
A('')
A('## What changed from v3 (PhraseBank)')
A('')
A('- Zero-shot sentiment fell from 31.8 (PhraseBank) to %.1f (SEntFiN) macro-F1, but trained scores are similar (full fine-tuning 83.2 → %.1f), so the task is learnable and no longer advantaged by pretraining.' % (sc('sentfin','zero_shot'), fs))
A('- The best all-rounder changed from the bottleneck adapter to **LoRA + Adapter**, now that every method has 3 seeds on all four datasets (in v3, LoRA + Adapter had no ChEBI-20 runs and 1 seed on DialogSum).')
A('- On sentiment, learned prompts fall much further behind (Prompt-Tuning 61.1 → %.1f, Prefix-Tuning 73.4 → %.1f), and LoRA + Prefix became unstable.' % (sc('sentfin','prompt'), sc('sentfin','prefix')))
A('- Little data: on PhraseBank LoRA was narrowly best with 32 examples (72.1 vs 71.2); on SEntFiN full fine-tuning is best at every size (69.2 with 32 pairs).')
A('- The ChEBI-20 conclusion (full fine-tuning keeps a clear lead) and the Dolly result (LoRA + Adapter beats full fine-tuning) are unchanged.')
A('')
A('## Limitations')
A('')
A('- One small model (FLAN-T5-small, 77M); results may differ for larger models.')
A('- The learning rates were chosen once and reused; a per-dataset search might lift some methods, especially the prompt-style ones.')
A('- SEntFiN train is capped at 4,000 of 11,458 pairs; the test set (1,436 pairs) is full.')
A('- The same run on a different GPU type can differ by up to about 3 points; memory and speed numbers depend on the hardware.')
A('- Models larger than 77M weights, other languages and tasks beyond these four datasets were not studied.')
A('')
A('## Proof')
A('')
A('All 266 reported test scores were recomputed from the saved predictions and match exactly (' + c('proof/recompute.csv') + ', ' + c('proof/PROOF.md') + ').')
open('/workspace/peft-results-repo/RESULTS_SUMMARY.md', 'w').write('\n'.join(L) + '\n')
print('lines', len(L))
