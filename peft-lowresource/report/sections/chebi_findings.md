**Findings.**

1. **Zero-shot Flan-T5 cannot write molecules at all:** 0% validity. It answers with chemical *names* ("Glucosamine", "loperamide") instead of SMILES. Every SMILES produced after training was learned from ChEBI-20.
2. **Every method learns the SMILES syntax; only full fine-tuning learns the content.**
   * LoRA r = 8 produces valid molecules as often as full fine-tuning (89.1% vs 89.6%).
   * But its molecules are far less similar to the correct one (Morgan similarity **21.0 vs 35.7**, i.e. 59% of full FT).
   * It gets the exact molecule right **16× less often** (0.1% vs 1.6%).

   LoRA learns *how* to write a molecule, but not the large amount of new chemical knowledge needed to map a description to the *right* structure.
3. **More LoRA capacity in the right place helps, but does not close the gap.** LoRA r = 64 on all linear layers (10.2M parameters, 11.7%) raises similarity to 29.9 and exact match to 0.6%, but stays clearly below full fine-tuning. This is the same pattern as the knowledge-injection test (§7.8): adapting the feed-forward layers matters, yet a low-rank update still learns less.
4. **The smallest PEFT methods fail completely.**
   * (IA)³ reaches only 69% validity and 10.4 similarity.
   * Prefix-Tuning **collapses**: its 99.7% validity is misleading, because it outputs the *same* simple molecule (benzoic acid, `C1=CC(=CC=C1)C(=O)O`) for 15 of 20 sample descriptions, ignoring the input. High validity alone is not evidence of learning, which is why similarity and exact match are needed.
5. **The contrast direction shows the cause is the new output language.**
   * Molecule → English text: LoRA reaches ROUGE-L **37.5 vs 44.7** for full fine-tuning, i.e. **84%** of the full-FT gain over zero-shot (0.8).
   * Text → molecule: LoRA reaches only **59%** (similarity).
   * The input molecules are identical in both directions. LoRA copes much better when the output is a language the model already writes. Captioning still lags full FT, because reading SMILES is also new.

**Conclusion.** ChEBI-20 confirms on real data what the synthetic test showed. LoRA is close to full fine-tuning when the task re-uses what the model already knows (§7.1: 81–98% of the gain; captioning here: 84%). It **fails when the task requires substantial new knowledge or a new output language** (59%, and 16× fewer exact molecules). Larger, all-layer LoRA narrows but does not close the gap, and the smallest methods collapse. For adapting a general language model to a new scientific "language", full fine-tuning (or a domain-pre-trained model such as MolT5) is needed.
