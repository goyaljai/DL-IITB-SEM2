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
# Graceful time-exit (friend's hint, adopted 2026-12-15): Kaggle hard-kills the
# session at 12h, which used to waste the in-flight config (up to ~16 min for
# the slowest dialogsum arm). Stop LAUNCHING new configs after MAX_SECS so the
# current one finishes and its RESULT row lands before the cap. The babysitter
# sees MATRIX_PARTIAL, harvests, and relaunches — resume is via HAVE-skips.
MAX_SECS="${MAX_SECS:-39600}"  # 11h from runner start (+ ~5 min env setup < 12h cap)
START_EPOCH="$(date +%s)"
STOPPED_EARLY=0
for cfg in configs/matrix/*.yaml; do
  name=$(basename "$cfg" .yaml)
  if [ $(( $(date +%s) - START_EPOCH )) -gt "$MAX_SECS" ]; then
    echo "GRACEFUL_STOP $name — nearing 12h cap; remaining configs resume next session"
    STOPPED_EARLY=1
    break
  fi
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
if [ "$STOPPED_EARLY" = 1 ]; then
  echo "MATRIX_PARTIAL — graceful stop near 12h cap (work remains)"
elif [ -s runs/failed.txt ]; then
  echo "MATRIX_PARTIAL — failures recorded in runs/failed.txt:"
  cat runs/failed.txt
else
  echo MATRIX_DONE
fi
