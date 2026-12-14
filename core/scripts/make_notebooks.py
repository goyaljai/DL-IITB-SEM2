"""Generate one notebook per method arm into its folder (idempotent).
Each notebook: mechanism blurb -> its configs -> run cells -> results -> curve.
Run from repo root: python core/scripts/make_notebooks.py
"""
import json, os

ARMS = {
    "full_finetuning": ("Full fine-tuning", "fullft",
        "Every weight updated by task loss — the ceiling every PEFT arm is judged against (report §2.5.1)."),
    "lora": ("LoRA", "lora",
        "Low-rank update h = Wx + (alpha/r)·BAx on frozen q,v; merged at deploy, zero latency (report §2.5.3)."),
    "qlora": ("QLoRA", "qlora",
        "LoRA on a 4-bit NF4 frozen backbone with double quantization (report §2.5.4) — RQ2."),
    "simplexlora": ("SimplexLoRA", "simplexlora",
        "LoRA budget kept, per-layer rank learned on the simplex (report §2.5.9) — H1: gains largest at r=1-2."),
    "prefix_tuning": ("Prefix-Tuning", "prefix",
        "Learned K/V prefixes at every layer; MLP reparameterization during training (report §2.5.5) — H2."),
    "prompt_tuning": ("Prompt-Tuning", "prompt",
        "Soft prompt embeddings at the input only — the cheapest arm (report §2.5.6)."),
    "p_tuning": ("P-Tuning", "ptuning",
        "Prompt embeddings produced by a small trainable encoder (report §2.5.7)."),
    "adapter": ("Adapter-based fine-tuning", "adapter",
        "Pfeiffer bottleneck adapter per transformer block; zero-init up-projection (report §2.5.8)."),
}

METRIC = "{'phrasebank': 'macro_f1', 'dolly_ie': 'token_f1', 'dialogsum': 'rougeL'}"


def nb(title, blurb, method):
    return {"cells": [
        {"cell_type": "markdown", "metadata": {}, "source": [
            f"# {title}\n", "\n", blurb, "\n", "\n",
            "Backbone: Flan-T5-small (77M), frozen. Datasets: Financial PhraseBank "
            "(Macro-F1), Dolly-15K IE (EM/token-F1), DialogSum (ROUGE-L). "
            "Core code lives in `core/`; every run appends one row to "
            "`core/results/results.csv`."]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
         "source": [
            "import sys; sys.path.insert(0, '../core')\n",
            "import glob, os\n",
            f"cfgs = sorted(glob.glob('../core/configs/matrix/{method}_*.yaml'))\n",
            "print(len(cfgs), 'configs for this arm:')\n",
            "[print(' ', os.path.basename(c)) for c in cfgs]"]},
        {"cell_type": "markdown", "metadata": {}, "source": [
            "## Runs\n",
            "\n",
            "Uncomment to run this arm sequentially (idempotent — finished runs are skipped "
            "by the runner; prefer `bash core/scripts/run_matrix.sh` on the VM for the full matrix)."]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
         "source": [
            "# import subprocess\n",
            "# for cfg in cfgs:\n",
            "#     print('RUN', cfg)\n",
            "#     subprocess.run(['python', '-m', 'src.train', '--config', cfg], cwd='../core')"]},
        {"cell_type": "markdown", "metadata": {}, "source": ["## Results"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
         "source": [
            "import pandas as pd\n",
            "res = pd.read_csv('../core/results/results.csv')\n",
            f"sub = res[res.method == '{method}']\n",
            "sub"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
         "source": [
            "import matplotlib.pyplot as plt\n",
            f"METRIC = {METRIC}\n",
            "for ds_name, metric in METRIC.items():\n",
            "    grp = sub[sub.dataset == ds_name].sort_values('trainable_params')\n",
            "    if len(grp) == 0:\n",
            "        continue\n",
            "    fig, ax = plt.subplots(figsize=(5, 3.5))\n",
            "    ax.plot(grp['trainable_params'], grp[metric], 'o-')\n",
            "    ax.set_xscale('log'); ax.set_xlabel('trainable params')\n",
            f"    ax.set_ylabel(metric); ax.set_title(f'{method} — ' + ds_name)\n",
            "    plt.show()"]},
    ], "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4, "nbformat_minor": 5}


def main():
    for folder, (title, method, blurb) in ARMS.items():
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{method}.ipynb")
        with open(path, "w") as f:
            json.dump(nb(title, blurb, method), f, indent=1)
        print("wrote", path)


if __name__ == "__main__":
    main()
