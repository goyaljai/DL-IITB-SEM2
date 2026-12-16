#!/bin/bash
# v4 pipeline: runs_final_v4 -> notebook 5 -> results_v4 (tables, figures, runs) -> deck draft
set -e
cd /workspace/runpod && python3 v4/build_runs_final_v4.py
cd /workspace/nb5run/project_v4 && rm -rf results/tables results/figures
timeout 760 /workspace/kaggle/.venv-sim/bin/python ../exec_nb.py 5_results_local_v4.ipynb 5_results_executed_v4.ipynb 2>&1 | grep -v WARNING | tail -2
R=/workspace/nb5run/results_v4; mkdir -p $R; rm -rf $R/tables $R/figures
cp -r results/tables results/figures $R/; cp /workspace/runpod/v4/runs_final_v4.jsonl $R/
cp 5_results_executed_v4.ipynb /workspace/nb5run/5_results_executed_20261215_v4.ipynb
