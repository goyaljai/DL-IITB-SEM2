# Draft answers (nb5 v3, runs_final_v3.jsonl, 15 Dec 2026)

**Q1. How close do PEFT methods get?** On PhraseBank (sentiment) the best method is **Bottleneck adapter** (83.1, 100% of full fine-tuning's gain with 0.69% of the weights); LoRA recovers 97%; on Dolly (extraction) the best method is **LoRA + Adapter** (46.8, 105% of full fine-tuning's gain with 1.13% of the weights); LoRA recovers 86%; on DialogSum (summaries) the best method is **LoRA + Adapter** (40.0, 97% of full fine-tuning's gain with 1.13% of the weights); LoRA recovers 92%; on ChEBI-20 (molecules) the best method is **Bottleneck adapter** (33.0, 82% of full fine-tuning's gain with 0.69% of the weights); LoRA recovers 51%.

**Q2. How much rank does LoRA need?** PhraseBank: r=1: 76.8, r=4: 79.6, r=8: 81.7, r=16: 79.8, r=64: 78.2. ChEBI-20: r=4: 7.6, r=8: 26.1, r=16: 30.2, r=64: 36.7, r=256: 38.1.

**Q3. What does 4-bit quantization save?** At batch size 16, QLoRA's peak training memory is 2% lower than LoRA's (6836 vs 6952 MB).

**Q4. How many virtual tokens?** Prefix-Tuning is best with 5 tokens (72.7); Prompt-Tuning is best with 50 tokens (61.9); P-Tuning is best with 5 tokens (75.8).

**Q5. Little data:** with 32 sentences the best method is LoRA (72.1 Macro-F1).

**Q6. Forgetting:** the largest drop is 88.4 points on sst2 for Bottleneck adapter trained on ChEBI-20 (molecules); mean forgetting per method: (IA)3 2.5, Bottleneck adapter 13.5, DoRA 3.6, Full fine-tuning 4.8, LoRA 3.5, Prefix-Tuning 6.4, Prompt-Tuning 5.1, QLoRA 3.4, SimplexLoRA 7.4.

**Q7. Financial tweets:** on average the score drops by 13.5 points; smallest drop: Zero-shot (6.2), largest: LoRA (AdapterHub control) (16.5).

**Q8. Where does LoRA fall short?** LoRA recovers 51% on ChEBI-20 vs 97% on PhraseBank (sentiment), 86% on Dolly (extraction), 92% on DialogSum (summaries).

**Q9. Inference cost:** unmerged, the slowest method is QLoRA (2.11× the base forward time); merged: LoRA 0.98×, DoRA 0.88×, SimplexLoRA 1.03×, (IA)3 1.02×, LoRA + Prefix 1.49×, LoRA + Adapter 1.41×, LoRA (AdapterHub control) 1.27×.
