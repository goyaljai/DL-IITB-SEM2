#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
test -s results/runs.jsonl || test -s published_runs.jsonl || { echo "Missing results/runs.jsonl" >&2; exit 1; }
tmp=$(mktemp -d .results.XXXXXXXX)
trap 'rm -rf "$tmp"' EXIT
jupyter nbconvert --to notebook --execute 5_results_local_v4.ipynb --output-dir "$tmp" --output results.ipynb --ExecutePreprocessor.timeout=900
mv "$tmp/results.ipynb" 5_results_executed_v4.ipynb
