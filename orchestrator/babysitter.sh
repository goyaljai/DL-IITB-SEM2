#!/usr/bin/env bash
# Kaggle matrix babysitter (runs ON THE VPS), one process per Kaggle account.
# Ships the repo to Kaggle as repo.tgz inside the per-account dataset (the repo
# is private; kernels must not clone it). Harvests results.csv to git each session.
# Usage: KUSER=<user> SLUG=<kernel-slug> ONLY_RE=<regex> STORE=<dataset-slug> \
#        TOKEN_FILE=<path> bash babysitter.sh
set -u
shopt -s nocasematch  # Kaggle statuses are UPPERCASE; case patterns must match
export KAGGLE_API_TOKEN=$(cat "${TOKEN_FILE:-$HOME/.kaggle/access_token}")
: "${KUSER:?}" "${SLUG:?}" "${STORE:?}" "${ONLY_RE:=}"
WORK="$HOME/kaggle-orchestrator/$SLUG"; PKG="$WORK/pkg"; OUT="$WORK/out"
REPO="$HOME/DL-IITB-SEM2"
DATASET="$KUSER/$STORE"; KERNEL="$KUSER/$SLUG"
RESULTS_OUT="core/results/results-$SLUG.csv"
mkdir -p "$PKG" "$OUT"

SKIP_RE="${SKIP_RE:-simplexlora}"

refresh_repo() {
  [ -d "$REPO" ] || git clone -b jai git@github.com:goyaljai/DL-IITB-SEM2.git "$REPO"
  (cd "$REPO" && git pull -q)
}

# Embed the repo (and any previous results for this slice) directly in the script —
# Kaggle dataset mounts proved unreliable, so nothing is read from /kaggle/input.
refresh_repo
tar czf "$WORK/repo-for-embed.tgz" -C "$HOME" --exclude=.git DL-IITB-SEM2
B64=$(base64 -w0 "$WORK/repo-for-embed.tgz" 2>/dev/null || base64 "$WORK/repo-for-embed.tgz")
RB64=""
[ -f "$REPO/core/results/results-$SLUG.csv" ] && \
  RB64=$(base64 -w0 "$REPO/core/results/results-$SLUG.csv" 2>/dev/null || base64 "$REPO/core/results/results-$SLUG.csv")
sed -e "s%{{ONLY_RE}}%$ONLY_RE%g" -e "s%{{STORE}}%$STORE%g" \
    -e "s%{{SKIP_RE}}%$SKIP_RE%g" -e "s%{{REPO_B64}}%$B64%g" \
    -e "s%{{RESULTS_B64}}%$RB64%g" \
    "$HOME/kaggle-orchestrator/script_tpl.py" > "$PKG/script.py"

have_dataset() { kaggle datasets list -m --search "$STORE" 2>/dev/null | grep -q "$STORE"; }

build_dataset_pkg() {  # $1 = optional results.csv to include
  DPKG="$WORK/dataset-pkg"; rm -rf "$DPKG"; mkdir -p "$DPKG"
  refresh_repo
  tar czf "$DPKG/repo.tgz" -C "$HOME" --exclude=.git DL-IITB-SEM2
  [ -n "${1:-}" ] && cp "$1" "$DPKG/results.csv"
  printf '{"title": "%s", "id": "%s", "licenses": [{"name": "other"}]}' \
    "$STORE" "$DATASET" > "$DPKG/dataset-metadata.json"
}

# Bootstrap: dataset (with repo.tgz) must exist before the first kernel push.
if ! have_dataset; then
  build_dataset_pkg
  (cd "$WORK/dataset-pkg" && kaggle datasets create -p . -q)
  echo "$(date +%F\ %T) [$SLUG] dataset created with repo.tgz"
fi

while true; do
  cat > "$PKG/kernel-metadata.json" <<EOF
{"id": "$KERNEL", "title": "$SLUG", "code_file": "script.py",
 "language": "python", "kernel_type": "script", "is_private": true,
 "enable_gpu": true, "enable_internet": true,
 "dataset_sources": ["$DATASET"]}
EOF
  if [ "${SKIP_PUSH:-0}" = "1" ]; then
    echo "$(date +%F\ %T) [$SLUG] SKIP_PUSH=1 — attaching to running kernel"
  else
    echo "$(date +%F\ %T) [$SLUG] pushing kernel"
    kaggle kernels push -p "$PKG"
  fi

  while true; do
    sleep 600
    S=$(kaggle kernels status "$KERNEL" 2>/dev/null | tail -1)
    echo "$(date +%F\ %T) [$SLUG] $S"
    case "$S" in *complete*|*error*|*cancel*) break;; esac
  done

  SKIP_PUSH=0  # after any terminal state, re-push a fresh kernel next loop

  rm -rf "$OUT"; mkdir -p "$OUT"
  kaggle kernels output "$KERNEL" -p "$OUT" -q 2>/dev/null
  if [ ! -f "$OUT/results.csv" ]; then
    echo "[$SLUG] no results.csv in output (kernel error?) — pausing before retry"
    sleep 300; continue
  fi

  refresh_repo
  mkdir -p "$REPO/core/results"
  cp "$OUT/results.csv" "$REPO/$RESULTS_OUT"
  (cd "$REPO" && git add "$RESULTS_OUT" \
    && git commit -q -m "kaggle $SLUG session results $(date -u +%Y%m%dT%H%M)" \
    && git push -q origin jai && echo "[$SLUG] results pushed to git")

  build_dataset_pkg "$OUT/results.csv"
  (cd "$WORK/dataset-pkg" && kaggle datasets version -m "session update" -p . -q)

  if [ -f "$OUT/MATRIX_STATUS" ] && grep -q DONE "$OUT/MATRIX_STATUS"; then
    echo "[$SLUG] SLICE COMPLETE — results in git as $RESULTS_OUT. Exiting."
    break
  fi
  echo "[$SLUG] session ended PARTIAL — relaunching (resume from store)"
done
