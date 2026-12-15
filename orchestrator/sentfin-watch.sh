#!/usr/bin/env bash
# Watch for kernel B's babysitter to declare SLICE COMPLETE, then launch the
# dedicated SEntFiN IPYNB (peft-sentfin) on B's now-free Kaggle account.
#
# Why a watcher: B finishes hours before A and C (~2:30 PM IST vs ~10:30 PM+).
# The SEntFiN arm (uncontaminated PhraseBank replacement check, added
# 2026-12-15) runs as a separate kernel notebook per the project owner's call —
# its 40 configs are named dataset-first (sentfin_*) so ONLY this launcher's
# ONLY_RE="^sentfin_" matches them; kernels A and C never see them.
set -u
while true; do
  if grep -q "SLICE COMPLETE" "$HOME/babysitter-b.log" 2>/dev/null; then
    echo "$(date -u '+%F %T') peft-matrix-b SLICE COMPLETE — launching peft-sentfin"
    cd "$HOME"
    nohup env KUSER=jaigoyalbaiiiii SLUG=peft-sentfin \
      "ONLY_RE=^sentfin_" SKIP_RE="^$" \
      STORE=peft-store-sentfin TOKEN_FILE=/root/.kaggle/access_token_b \
      bash "$HOME/kaggle-orchestrator/babysitter.sh" \
      > "$HOME/babysitter-sentfin.log" 2>&1 &
    exit 0
  fi
  sleep 300
done
