#!/bin/bash
# PocketWall babysitter — one cycle under flock, then git commit+push.
# Everything runs on the VPS; GitHub is the only source of truth.
exec 9>/root/pocketwall/lock
flock -n 9 || exit 0
cd /root/pocketwall/repo || exit 1
GIT_SSH_COMMAND="ssh -i /root/.ssh/pocketwall_deploy -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new"
export GIT_SSH_COMMAND
{
  echo "--- babysit $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  git pull --rebase origin PocketWall || true
  /root/pocketwall-venv/bin/python babysitter/pw.py cycle
  RC=$?
  git add -A
  git -c user.name=pocketwall-babysitter -c user.email=babysitter@pocketwall.local \
      commit -m "babysit: cycle $(date -u +%Y-%m-%dT%H:%MZ) auto" || true
  git push origin PocketWall || {
    git pull --rebase origin PocketWall || true
    git push origin PocketWall || true
  }
  echo "--- babysit done rc=$RC"
} >> .babysit.log 2>&1
exit 0
