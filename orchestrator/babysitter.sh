#!/usr/bin/env bash
# Kaggle matrix babysitter (runs ON THE VPS), one process per Kaggle account.
# Usage: KUSER=<user> SLUG=<kernel-slug> ONLY_RE=<regex> STORE=<dataset-slug> \
#        TOKEN_FILE=<path> bash babysitter.sh
set -u
export KAGGLE_API_TOKEN=$(cat "${TOKEN_FILE:-$HOME/.kaggle/access_token}")
: "${KUSER:?}" "${SLUG:?}" "${STORE:?}" "${ONLY_RE:=}"
WORK="$HOME/kaggle-orchestrator/$SLUG"; PKG="$WORK/pkg"; OUT="$WORK/out"
REPO="$HOME/DL-IITB-SEM2"
DATASET="$KUSER/$STORE"; KERNEL="$KUSER/$SLUG"
RESULTS_OUT="core/results/results-$SLUG.csv"
mkdir -p "$PKG" "$OUT"

sed -e "s|{{ONLY_RE}}|$ONLY_RE|g" -e "s|{{STORE}}|$STORE|g" \
    "$HOME/kaggle-orchestrator/script_tpl.py" > "$PKG/script.py"

have_dataset() { kaggle datasets list -m --search "$STORE" 2>/dev/null | grep -q "$STORE"; }

while true; do
  SRC=""
  have_dataset && SRC=", \"dataset_sources\": [\"$DATASET\"]"
  cat > "$PKG/kernel-metadata.json" <<EOF
{"id": "$KERNEL", "title": "$SLUG", "code_file": "script.py",
 "language": "python", "kernel_type": "script", "is_private": true,
 "enable_gpu": true, "enable_internet": true$SRC}
EOF
  echo "$(date +%F\ %T) [$SLUG] pushing kernel (dataset: $(have_dataset && echo yes || echo no))"
  kaggle kernels push -p "$PKG"

  while true; do
    sleep 600
    S=$(kaggle kernels status "$KERNEL" 2>/dev/null | tail -1)
    echo "$(date +%F\ %T) [$SLUG] $S"
    case "$S" in *complete*|*error*|*cancel*) break;; esac
  done

  rm -rf "$OUT"; mkdir -p "$OUT"
  kaggle kernels output "$KERNEL" -p "$OUT" -q 2>/dev/null
  if [ ! -f "$OUT/results.csv" ]; then
    echo "[$SLUG] no results.csv in output; pausing before retry"
    sleep 120; continue
  fi

  [ -d "$REPO" ] || git clone -b jai git@github.com:goyaljai/DL-IITB-SEM2.git "$REPO"
  (cd "$REPO" && git pull -q)
  mkdir -p "$REPO/core/results"
  cp "$OUT/results.csv" "$REPO/$RESULTS_OUT"
  (cd "$REPO" && git add "$RESULTS_OUT" \
    && git commit -q -m "kaggle $SLUG session results $(date -u +%Y%m%dT%H%M)" \
    && git push -q origin jai && echo "[$SLUG] results pushed to git")

  DPKG="$WORK/dataset-pkg"; rm -rf "$DPKG"; mkdir -p "$DPKG"
  cp "$OUT/results.csv" "$DPKG/"
  printf '{"title": "%s", "id": "%s", "licenses": [{"name": "other"}]}' \
    "$STORE" "$DATASET" > "$DPKG/dataset-metadata.json"
  if have_dataset; then
    (cd "$DPKG" && kaggle datasets version -m "session update" -p . -q)
  else
    (cd "$DPKG" && kaggle datasets create -p . -q)
  fi

  if [ -f "$OUT/MATRIX_STATUS" ] && grep -q DONE "$OUT/MATRIX_STATUS"; then
    echo "[$SLUG] SLICE COMPLETE — results in git as $RESULTS_OUT. Exiting."
    break
  fi
  echo "[$SLUG] session ended PARTIAL — relaunching (resume from store)"
done
