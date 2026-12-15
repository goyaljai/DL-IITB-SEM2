#!/usr/bin/env bash
# Sequentially run every config in configs/matrix/ that is not already in
# results/results.csv. SKIP_RE (regex) excludes arms, default: simplexlora
# until its port lands. Safe to re-run: finished runs are skipped.
set -u
cd "$(dirname "$0")/.."
mkdir -p runs
PY="${PY:-~/venvs/peft/bin/python}"
SKIP_RE="${SKIP_RE:-simplexlora}"
ONLY_RE="${ONLY_RE:-}"
for cfg in configs/matrix/*.yaml; do
  name=$(basename "$cfg" .yaml)
  if [[ "$name" =~ $SKIP_RE ]]; then echo "SKIP $name"; continue; fi
  if [ -n "$ONLY_RE" ] && [[ ! "$name" =~ $ONLY_RE ]]; then continue; fi
  if grep -q "^$name," results/results.csv 2>/dev/null; then
    echo "HAVE $name"; continue
  fi
  echo "RUN  $name  $(date +%H:%M:%S)"
  $PY -m src.train --config "$cfg" 2>&1 | tee "runs/$name.log" \
    || echo "FAIL $name" >> runs/failed.txt
done
echo MATRIX_DONE
