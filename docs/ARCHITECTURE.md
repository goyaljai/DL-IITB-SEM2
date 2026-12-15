# PocketWall — Architecture

**Principle:** the repo is the state machine; the VPS is a disposable worker;
Kaggle is disposable compute; GitHub is the only source of truth.

```
systemd timer (10 min) → babysit.sh (flock)
  ├─ git pull --rebase origin PocketWall
  ├─ pw.py cycle
  │    ├─ per account: kaggle quota → pick job from STATE.json plan
  │    ├─ dispatch: tar repo → store dataset version → kernels push
  │    ├─ poll: kernels status → on COMPLETE: kernels output
  │    ├─ harvest: verify stats/markers → results/ (committed)
  │    │            heavy data → per-account Kaggle dataset
  │    ├─ caps: quota guard, 4 dispatches/day/account, harvest pruning, retries
  │    └─ render README.md from STATE.json
  └─ git commit + push (retry once after rebase)
```

- **STATE.json** — the ledger: plan, per-account jobs, quota, history (200).
- **Store datasets** (`pocketwall-store-{a,b,c}`) — repo.tgz shipped into every
  kernel; kernels extract and read `configs/dispatch/*.json`.
- **Data/checkpoint datasets** (`pocketwall-data-{a,b,c}`, later `-ckpt-*`) —
  kernel outputs too big for git; versioned per owning account.
- **Kernels** — `pw-toy` (loop validation, CPU), `pw-dataprep-{a,b,c}`
  (Unsplash Lite → 512×896 center-crops + BLIP captions, 1×T4 each),
  then LoRA/distill/eval/quantize kernels in later phases.
- **Auth** — deploy key `pocketwall-babysitter` (this repo, revocable);
  per-account Kaggle tokens in `/root/.kaggle/access_token{,_b,_c}`.
