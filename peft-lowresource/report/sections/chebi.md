### 7.9 A real-data failure case: molecules (ChEBI-20)

The knowledge-injection test (§7.8) is synthetic. To check that LoRA's weakness also appears on a **real, published benchmark**, we used **ChEBI-20** (Edwards et al., 2022). It pairs about 33k molecules from the ChEBI database with expert-written descriptions and was introduced with MolT5, a T5 model pre-trained on chemistry.

Molecules are written as **SMILES** strings, e.g. aspirin = `CC(=O)Oc1ccccc1C(=O)O`. This is a "language" Flan-T5 never saw in pre-training.

* **Text → molecule (the test):** generate the SMILES from the English description. The model must learn a new output language with strict syntax.
* **Molecule → text (the contrast):** describe a given molecule. The output is ordinary English, which Flan-T5 already writes well.

**Setup.**

* **Data:** 25,674 training pairs (molecules longer than 256 tokens, 3% of the data, are dropped) and the first 1,000 test molecules.
* **Training:** 3 epochs for every method, at its usual learning rate.
* **Metrics for text → molecule** (as in MolT5): exact match after RDKit canonicalisation; validity (the SMILES parses to a real molecule); Morgan-fingerprint Tanimoto similarity to the correct molecule (0 if invalid).
* **Metrics for molecule → text:** token F1 and ROUGE-L.

*Tokenizer issue.* Flan-T5's vocabulary has **no backslash**, the SMILES symbol for bond direction used by 15% of ChEBI-20 molecules. Without a fix, those molecules cannot even be written, so every method would fail on them. We map `\` to the unused character `!` before tokenization and back before scoring, which makes 100% of molecules round-trip exactly.

{{T:ChEBI-20 text-to-molecule}}

{{T:ChEBI-20 molecule-to-text}}

{{SECTION:chebi_findings}}
