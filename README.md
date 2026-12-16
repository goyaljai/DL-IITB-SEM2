# PocketWall 🖼️ — a wallpaper-generating diffusion model, trained forever on free GPUs

> **This page updates itself.** A babysitter on a $5 VPS drives three free Kaggle GPU
> accounts around the clock: it dispatches training kernels, harvests results, and
> commits the status you are reading — even while everyone is asleep. Last refresh:
> **2026-12-16T00:06:45Z** (cycle 8).

**Goal:** distill SD-Turbo into a phone-sized int4 wallpaper generator — recognizable
scenes at 512×896, themed LoRAs on top — deployed to a mid-range Android via ONNX
Runtime, with every model release gated by an automatic metric evaluation.

## Live status

| Phase | Cycle | Updated (UTC) |
|---|---|---|
| P0_LOOP_VALIDATION | 8 | 2026-12-16T00:06:45Z |

| Account | GPU quota left | Current job | Status |
|---|---|---|---|
| priyankabaiiiii (A) | 17.69 h | pw-dataprep-a (poll) | ok |
| jaigoyalbaiiiii (B) | 19.88 h | pw-dataprep-b (poll) | ok |
| kitanshhhh (C) | 17.98 h | pw-dataprep-c (poll) | ok |

## Pipeline

```mermaid
flowchart LR
  VPS["VPS babysitter\n(flock + systemd timer)"] -->|quota-aware dispatch| K1["Kaggle A\nT4"]
  VPS --> K2[Kaggle B]
  VPS --> K3[Kaggle C]
  K1 --> O1[kernels output]
  K2 --> O2[kernels output]
  K3 --> O3[kernels output]
  O1 & O2 & O3 --> H[harvest: verify markers] --> R["results/ + datasets\n(checkpoints, processed data)"]
  R --> G{auto metric gate} -->|better| REL[GitHub Release: int4 ONNX]
  R --> RD["this README, every cycle"]
```

## Recent cycles

| When (UTC) | Event | Detail |
|---|---|---|
| 2026-12-15T17:56:07Z | dispatch | kitanshhhh/pw-dataprep-c |
| 2026-12-15T17:55:58Z | dispatch | jaigoyalbaiiiii/pw-dataprep-b |
| 2026-12-15T17:55:51Z | dispatch | priyankabaiiiii/pw-dataprep-a |
| 2026-12-15T17:51:43Z | dispatch | kitanshhhh/pw-dataprep-c |
| 2026-12-15T17:51:36Z | dispatch | jaigoyalbaiiiii/pw-dataprep-b |
| 2026-12-15T17:51:26Z | dispatch | priyankabaiiiii/pw-dataprep-a |
| 2026-12-15T17:41:24Z | harvest | toy priyankabaiiiii ok=True |
| 2026-12-15T17:32:06Z | dispatch | kitanshhhh/pw-dataprep-c |
| 2026-12-15T17:31:50Z | dispatch | jaigoyalbaiiiii/pw-dataprep-b |
| 2026-12-15T17:31:34Z | dispatch | priyankabaiiiii/pw-toy |

## Artifacts

- `pw-toy` on priyankabaiiiii: harvested 2026-12-15T17:41:24Z
- `pw-dataprep-b` on jaigoyalbaiiiii: harvested 2026-12-15T20:06:30Z

## Latest samples

![grid-jaigoyalbaiiiii.png](results/samples/grid-jaigoyalbaiiiii.png)

## Roadmap

- [ ] P0 prove the loop
- [ ] P1 data: Unsplash Lite + BLIP captions
- [ ] P2 LoRA r64 scene adaptation (512×896)
- [ ] P3 step-distill + int4 export
- [ ] P4 eval gate + first Release
- [ ] P5 Compose demo app on moto
- [ ] P6 forever-mode: scenes + style-of-the-week LoRAs

## Data & licenses

- Images: [Unsplash Lite](https://github.com/unsplash/datasets) (free license),
  auto-captioned with BLIP. No human faces by policy.
- Base weights: SD-Turbo lineage (CreativeML OpenRAIL-M).
- Code datasets/checkpoints rotate per Kaggle account; see `STATE.json` for pointers.

## Repo map

```text
babysitter/   state machine + systemd units (the only always-on component)
kernels/      Kaggle kernels, one dir per dispatchable job
configs/      dispatch configs injected into kernels via the store dataset
results/      stats, metrics, sample grids (committed every cycle)
app/          Android Compose demo (P5)
```
