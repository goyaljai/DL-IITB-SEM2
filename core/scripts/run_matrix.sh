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
# The done marker must be truthful: on v1 the unconditional MATRIX_DONE made
# the babysitter harvest a slice with 36 crashed LoRA arms and EXIT as
# "COMPLETE". Only claim DONE when nothing failed; otherwise say PARTIAL so the
# babysitter relaunches (HAVE-skips above make the relaunch resume cleanly).
if [ -s runs/failed.txt ]; then
  echo "MATRIX_PARTIAL — failures recorded in runs/failed.txt:"
  cat runs/failed.txt
else
  echo MATRIX_DONE
fi
