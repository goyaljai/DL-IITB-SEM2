# Deep Learning End-Semester Project

Final project notebooks comparing parameter-efficient fine-tuning methods for FLAN-T5-small.

The public datasets and `google/flan-t5-small` are downloaded at runtime. Generated v4 results are included under `notebooks/results/` so the final notebook can be inspected without rerunning the experiment suite.

## Notebooks

From the repository root, create the Python 3.10 environment, install dependencies, then start Jupyter inside `notebooks/`:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd notebooks
jupyter lab
```

Run the notebooks in order:

1. `1_data.ipynb` — data preparation
2. `2_methods.ipynb` — model and fine-tuning methods
3. `3_simplexlora.ipynb` — SimplexLoRA
4. `4_experiments.ipynb` — experiments
5. `5_results.ipynb` — results and analysis
