# PocketWall 🖼️ — a wallpaper-generating diffusion model, trained forever on free GPUs

> **This page updates itself.** A babysitter on a $5 VPS drives three free Kaggle GPU
> accounts around the clock: it dispatches training kernels, harvests results, and
> commits the status you are reading — even while everyone is asleep. Last refresh:
> **2026-12-15T17:30:07Z** (cycle 1).

**Goal:** distill SD-Turbo into a phone-sized int4 wallpaper generator — recognizable
scenes at 512×896, themed LoRAs on top — deployed to a mid-range Android via ONNX
Runtime, with every model release gated by an automatic metric evaluation.

## Live status

| Phase | Cycle | Updated (UTC) |
|---|---|---|
| P0_LOOP_VALIDATION | 1 | 2026-12-15T17:30:07Z |

| Account | GPU quota left | Current job | Status |
|---|---|---|---|
| priyankabaiiiii (A) | 11.97 h | pw-toy (dispatch) | store-a update failed: Starting upload for file repo.tgz
Upload successful: repo.tgz (12KB)

  0%|          | 0.00/12.5k [00:00<?, ?B/s]
100%|██████████| 12.5k/12.5k [00:00<00:00, 15.2kB/s]
403 Client Error: Forbidden for url: https://api.kaggle.com/v1/datasets.DatasetApiService/CreateDatasetVersion |
| jaigoyalbaiiiii (B) | 9.85 h | pw-dataprep-b (dispatch) | store-b update failed: Starting upload for file repo.tgz
Upload successful: repo.tgz (12KB)

  0%|          | 0.00/12.5k [00:00<?, ?B/s]
100%|██████████| 12.5k/12.5k [00:00<00:00, 15.2kB/s]
403 Client Error: Forbidden for url: https://api.kaggle.com/v1/datasets.DatasetApiService/CreateDatasetVersion |
| kitanshhhh (C) | 11.75 h | pw-dataprep-c (dispatch) | store-c update failed: Starting upload for file repo.tgz
Upload successful: repo.tgz (12KB)

  0%|          | 0.00/12.5k [00:00<?, ?B/s]
100%|██████████| 12.5k/12.5k [00:00<00:00, 15.4kB/s]
403 Client Error: Forbidden for url: https://api.kaggle.com/v1/datasets.DatasetApiService/CreateDatasetVersion |

## Pipeline

```mermaid
flowchart LR
  VPS["VPS babysitter\n(flock + systemd timer)"] -->|quota-aware dispatch| K1["Kaggle A\nT4×?"]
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

## Artifacts

_none yet_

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
