## 10. Individual contributions

## 11. References

1. E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, W. Chen. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022. arXiv:2106.09685
2. X. L. Li, P. Liang. *Prefix-Tuning: Optimizing Continuous Prompts for Generation.* ACL 2021. arXiv:2101.00190
3. T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer. *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS 2023. arXiv:2305.14314
4. I. Shalygin, G. Davydenko, A. Veprikov, et al. *SimplexLoRA: Dynamic Rank Updating via Alternating Minimization with Simplex Projection.* Findings of EMNLP 2026. arXiv:2610.37206. Code: https://github.com/brain-lab-research/SimplexLoRA
5. B. Lester, R. Al-Rfou, N. Constant. *The Power of Scale for Parameter-Efficient Prompt Tuning.* EMNLP 2021. arXiv:2104.08691
6. X. Liu, Y. Zheng, Z. Du, M. Ding, Y. Qian, Z. Yang, J. Tang. *GPT Understands, Too* (P-Tuning). arXiv:2103.10385
7. H. Liu, D. Tam, M. Muqeeth, J. Mohta, T. Huang, M. Bansal, C. Raffel. *Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning* ((IA)³). NeurIPS 2022. arXiv:2205.05638
8. N. Houlsby, A. Giurgiu, S. Jastrzebski, et al. *Parameter-Efficient Transfer Learning for NLP.* ICML 2019. arXiv:1902.00751
9. J. Pfeiffer, A. Kamath, A. Rücklé, K. Cho, I. Gurevych. *AdapterFusion: Non-Destructive Task Composition for Transfer Learning.* EACL 2021. arXiv:2005.00247
10. S.-Y. Liu, C.-Y. Wang, H. Yin, et al. *DoRA: Weight-Decomposed Low-Rank Adaptation.* ICML 2024. arXiv:2402.09353
11. Q. Zhang, M. Chen, A. Bukharin, et al. *AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning.* ICLR 2023. arXiv:2303.10512
12. A. Aghajanyan, L. Zettlemoyer, S. Gupta. *Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning.* ACL 2021. arXiv:2012.13255
13. C. Raffel, N. Shazeer, A. Roberts, et al. *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (T5). JMLR 2020. arXiv:1910.10683
14. H. W. Chung, L. Hou, S. Longpre, et al. *Scaling Instruction-Finetuned Language Models* (Flan-T5). JMLR 2024. arXiv:2210.11416
15. T. Dettmers, M. Lewis, Y. Belkada, L. Zettlemoyer. *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale.* NeurIPS 2022. arXiv:2208.07339
16. J. Duchi, S. Shalev-Shwartz, Y. Singer, T. Chandra. *Efficient Projections onto the ℓ1-Ball for Learning in High Dimensions.* ICML 2008.
17. X. Zhang, J. Zhao, Y. LeCun. *Character-level Convolutional Networks for Text Classification* (AG News; used only for learning-rate selection). NeurIPS 2015.
18. M. Lewis, Y. Liu, N. Goyal, et al. *BART.* ACL 2020 (BART-large baseline on DialogSum).
19. C.-Y. Lin. *ROUGE: A Package for Automatic Evaluation of Summaries.* 2004.
20. P. Malo, A. Sinha, P. Korhonen, J. Wallenius, P. Takala. *Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts* (Financial PhraseBank). JASIST 2014.
21. M. Conover, M. Hayes, A. Mathur, et al. *Free Dolly: Introducing the World's First Truly Open Instruction-Tuned LLM* (databricks-dolly-15k). Databricks, 2023.
22. Y. Chen, Y. Liu, L. Chen, Y. Zhang. *DialogSum: A Real-Life Scenario Dialogue Summarization Dataset.* Findings of ACL 2021.
23. D. Biderman, J. Portes, J. J. G. Ortiz, et al. *LoRA Learns Less and Forgets Less.* TMLR 2024. arXiv:2405.09673
24. Twitter Financial News Sentiment dataset, HF `zeroshot/twitter-financial-news-sentiment`.
25. D. Araci. *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models.* arXiv:1908.10063, 2019.
26. M. Geva, R. Schuster, J. Berant, O. Levy. *Transformer Feed-Forward Layers Are Key-Value Memories.* EMNLP 2021. arXiv:2012.14913
C. Edwards, T. Lai, K. Ros, G. Honke, K. Cho, H. Ji. *Translation between Molecules and Natural Language* (MolT5, ChEBI-20). EMNLP 2022. arXiv:2204.11817

**Software and resources used:**
* HuggingFace `transformers`, `peft`, `datasets`, `accelerate`
* `bitsandbytes`
* PyTorch
* Google `rouge_score`
* scikit-learn, pandas, matplotlib, Gradio, python-docx

**Data and models:**
* Main datasets from the HuggingFace Hub: `atrost/financial_phrasebank`, `databricks/databricks-dolly-15k`, `knkarthick/dialogsum`, `zeroshot/twitter-financial-news-sentiment`.
* Learning-rate selection only: `fancyzhx/ag_news`.
* LoRA failure case: ChEBI-20 (`github.com/blender-nlp/MolT5`, `ChEBI-20_data/`); chemistry metrics computed with RDKit.
* Models: `google/flan-t5-small` and `google/flan-t5-base`.

**Code reuse.** No external project code was copied. The SimplexLoRA, LoRA, adapter and simplex-projection modules are our own implementations of the published algorithms. `peft` is used as a library for the reference LoRA, DoRA, QLoRA, Prefix, Prompt, P-Tuning and (IA)³ implementations.

## 12. AI conversation links

As required by the AI usage policy, the conversational-AI sessions used during the project are listed below. AI assistance was used for planning the experiment grid, implementation and debugging (for example the T5 prefix-tuning dimension bug and the transformers-5 hub-kernel slowdown), and for drafting report text. All code and results were run, checked and understood by the team.

* Claude (Anthropic), project planning, implementation, experiments and report drafting: *(paste share link)*
* *(add any other ChatGPT / Gemini / Claude links used by team members)*
