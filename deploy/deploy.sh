#!/bin/bash
# PocketWall deploy — clone, orphan branch PocketWall, install systemd, dry run.
set -e
export GIT_SSH_COMMAND="ssh -i /root/.ssh/pocketwall_deploy -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new"

if [ ! -d /root/pocketwall/repo/.git ]; then
  git clone git@github-pocketwall:goyaljai/DL-IITB-SEM2.git /root/pocketwall/repo
fi
cd /root/pocketwall/repo
git checkout --orphan PocketWall 2>/dev/null || git checkout PocketWall
git rm -rf --cached . >/dev/null 2>&1 || true
find . -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
cp -r /root/pocketwall/build/. /root/pocketwall/repo/

# generate the three dataprep kernel dirs from the template
python3 - <<'PY'
import json, pathlib
tpl = pathlib.Path('kernels/dataprep-template/dataprep.ipynb')
raw = tpl.read_text()
for acc, shard, letter in [("priyankabaiiiii", 1, "a"),
                           ("jaigoyalbaiiiii", 2, "b"),
                           ("kitanshhhh", 3, "c")]:
    d = pathlib.Path(f'kernels/pw-dataprep-{letter}')
    d.mkdir(exist_ok=True)
    s = raw.replace('__SHARD__', str(shard)).replace('__ACCOUNT__', acc)
    json.loads(s)  # validate substituted notebook
    (d / 'dataprep.ipynb').write_text(s)
    print('generated', d)
PY

git config user.name "pocketwall-babysitter"
git config user.email "babysitter@pocketwall.local"
git add -A
git commit -m "PocketWall: initial deploy — babysitter, kernels, state" || true
git push -u origin PocketWall || echo "WARN: initial push failed (check deploy key)"

cp deploy/pocketwall.service deploy/pocketwall.timer /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now pocketwall.timer
echo "=== deploy complete; timer:"
systemctl list-timers pocketwall.timer --no-pager | head -3
