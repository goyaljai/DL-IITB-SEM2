# Dataset sources

Run `python3 download_data.py` from the repository root to download missing files and check the SHA-256 manifest. We use the original source files for the four training tasks and only the validation splits for the two evaluation probes. The notebook prepares the project splits and prompts separately in `data_cache/`. It reuses any existing processed cache.

| Directory | Source and attribution | Source terms |
|---|---|---|
| dolly | [Databricks, Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| dialogsum | [Chen et al., DialogSum](https://huggingface.co/datasets/knkarthick/dialogsum) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| chebi | [MolT5 ChEBI-20 splits](https://github.com/blender-nlp/MolT5/tree/main/ChEBI-20_data) from [EMBL-EBI ChEBI](https://www.ebi.ac.uk/chebi/about) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for ChEBI data |
| sentfin | [Sinha et al., SEntFiN 1.0, tasksource revision d6294b76](https://huggingface.co/datasets/tasksource/sentfin) | See dataset card |
| tweets | [Zeroshot, Twitter Financial News Sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) | See dataset card |
| sst2 | [Socher et al., Stanford Sentiment Treebank via GLUE](https://huggingface.co/datasets/nyu-mll/glue/viewer/sst2) | See dataset card |

The upstream dataset terms apply separately from the repository license. Source file contents are unchanged. We shorten some local filenames.
