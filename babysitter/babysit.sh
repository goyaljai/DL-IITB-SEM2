#!/bin/bash
# PocketWall babysitter — one cycle under flock, then git commit+push.
# Everything runs on the VPS; GitHub is the only source of truth.
exec 9>/root/pocketwall/lock
flock -n 9 || exit 0
cd /root/pocketwall/repo || exit 1
GIT_SSH_COMMAND="ssh -i /root/.ssh/id_ed25519_peft -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new"
export GIT_SSH_COMMAND
# rotate the log if it grows past 5MB (keep last ~1MB)
if [ -f .babysit.log ] && [ "$(stat -c%s .babysit.log 2>/dev/null || echo 0)" -gt 5242880 ]; then
  tail -c 1048576 .babysit.log > .babysit.log.new && mv .babysit.log.new .babysit.log
fi
{
  echo "--- babysit $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  # never wedge on a rebase conflict: state of record is origin (polling is idempotent)
  git pull --rebase --autostash origin PocketWall || {
    git rebase --abort 2>/dev/null || true
    git fetch origin PocketWall || true
    git reset --hard origin/PocketWall || true
  }
  /root/pocketwall-venv/bin/python babysitter/pw.py cycle
  RC=$?
  git add -A
  git -c user.name=pocketwall-babysitter -c user.email=babysitter@pocketwall.local \
      commit -m "babysit: cycle $(date -u +%Y-%m-%dT%H:%MZ) auto" || true
  if ! git push origin PocketWall; then
    git pull --rebase --autostash origin PocketWall || {
      git rebase --abort 2>/dev/null || true
      git fetch origin PocketWall || true
      git reset --hard origin/PocketWall
    }
    git add -A
    git -c user.name=pocketwall-babysitter -c user.email=babysitter@pocketwall.local \
        commit -m "babysit: retry $(date -u +%Y-%m-%dT%H:%MZ)" || true
    git push origin PocketWall || echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) push failed" > .pushfail
  fi
  rm -f .pushfail
  echo "--- babysit done rc=$RC"
} >> .babysit.log 2>&1
exit 0
