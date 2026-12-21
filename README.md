# PocketWall 🖼️ — a wallpaper-generating diffusion model, trained forever on free GPUs

> **This page updates itself.** A babysitter on a $5 VPS drives three free Kaggle GPU
> accounts around the clock: it dispatches training kernels, harvests results, and
> commits the status you are reading — even while everyone is asleep. Last refresh:
> **2026-12-21T17:00:57Z** (cycle 804).

**Goal:** distill SD-Turbo into a phone-sized int4 wallpaper generator — recognizable
scenes at 512×896, themed LoRAs on top — deployed to a mid-range Android via ONNX
Runtime, with every model release gated by an automatic metric evaluation.

## Live status

| Phase | Cycle | Updated (UTC) |
|---|---|---|
| P3_QUANT_EXPORT | 804 | 2026-12-21T17:00:57Z |

| Account | GPU quota left | Current job | Status |
|---|---|---|---|
| priyankabaiiiii (A) | 25.34 h | - (idle) | ok |
| jaigoyalbaiiiii (B) | 26.02 h | - (idle) | ok |
| kitanshhhh (C) | 25.51 h | - (idle) | ok |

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

## Timeline — learn by reading

_Every event below is auto-logged by the babysitter. Read top-down for the
chronological story of this project: what ran, what broke, what fixed it._

| Date (UTC) | Event | Detail |
|---|---|---|
| 2026-12-19T04:31 | harvest | qlora jaigoyalbaiiiii steps=750 clip=0.3261 |
| 2026-12-19T04:31 | harvest | qlora kitanshhhh steps=750 clip=0.3188 |
| 2026-12-19T04:11 | harvest | qlora priyankabaiiiii steps=750 clip=0.3121 |
| 2026-12-19T03:25 | dispatch | jaigoyalbaiiiii/pw-qlora4-b |
| 2026-12-19T03:25 | dispatch | kitanshhhh/pw-qlora4-c |
| 2026-12-19T03:14 | requeue | kitanshhhh/pw-qlora4-c |
| 2026-12-19T03:14 | fail | kitanshhhh/pw-qlora4-c |
| 2026-12-19T03:14 | requeue | jaigoyalbaiiiii/pw-qlora4-b |
| 2026-12-19T03:14 | fail | jaigoyalbaiiiii/pw-qlora4-b |
| 2026-12-19T03:05 | dispatch | priyankabaiiiii/pw-qlora4-a |
| 2026-12-19T02:54 | requeue | priyankabaiiiii/pw-qlora4-a |
| 2026-12-19T02:54 | fail | priyankabaiiiii/pw-qlora4-a |
| 2026-12-19T02:34 | dispatch | jaigoyalbaiiiii/pw-qlora4-b |
| 2026-12-19T02:34 | dispatch | kitanshhhh/pw-qlora4-c |
| 2026-12-19T02:14 | dispatch | priyankabaiiiii/pw-qlora4-a |
| 2026-12-19T01:34 | dispatch | jaigoyalbaiiiii/pw-qlora4-b |
| 2026-12-19T01:34 | dispatch | kitanshhhh/pw-qlora4-c |
| 2026-12-19T01:24 | dispatch | priyankabaiiiii/pw-qlora4-a |
| 2026-12-19T00:34 | dispatch | priyankabaiiiii/pw-qlora4-a |
| 2026-12-19T00:34 | dispatch | jaigoyalbaiiiii/pw-qlora4-b |
| 2026-12-19T00:34 | dispatch | kitanshhhh/pw-qlora4-c |
| 2026-12-18T04:41 | harvest | qlora kitanshhhh steps=1500 clip=0.316 |
| 2026-12-18T04:39 | harvest | qlora jaigoyalbaiiiii steps=1500 clip=0.3176 |
| 2026-12-18T04:39 | harvest | qlora priyankabaiiiii steps=1500 clip=0.323 |
| 2026-12-18T03:23 | dispatch | jaigoyalbaiiiii/pw-qlora3-b |
| 2026-12-18T03:23 | dispatch | priyankabaiiiii/pw-qlora3-a |
| 2026-12-18T03:23 | dispatch | kitanshhhh/pw-qlora3-c |
| 2026-12-17T21:09 | harvest | qlora jaigoyalbaiiiii steps=5000 clip=0.22 |
| 2026-12-17T21:02 | harvest | qlora kitanshhhh steps=5000 clip=0.2189 |
| 2026-12-17T20:50 | harvest | qlora priyankabaiiiii steps=5000 clip=0.2279 |
| 2026-12-17T18:10 | dispatch | jaigoyalbaiiiii/pw-qlora-b |
| 2026-12-17T18:10 | dispatch | priyankabaiiiii/pw-qlora-a |
| 2026-12-17T18:10 | dispatch | kitanshhhh/pw-qlora-c |
| 2026-12-17T17:23 | dispatch | kitanshhhh/pw-qlora-c |
| 2026-12-17T17:23 | dispatch | jaigoyalbaiiiii/pw-qlora-b |
| 2026-12-17T17:23 | dispatch | priyankabaiiiii/pw-qlora-a |
| 2026-12-17T17:11 | requeue | jaigoyalbaiiiii/pw-qlora-b |
| 2026-12-17T17:11 | fail | jaigoyalbaiiiii/pw-qlora-b |
| 2026-12-17T15:18 | dispatch | kitanshhhh/pw-qlora-c |
| 2026-12-17T15:18 | dispatch | priyankabaiiiii/pw-qlora-a |

## Lessons — the bugs that shaped this system

Each entry below is a real failure this pipeline hit, with the fix that now
lives in the code. Read them as a field guide to autonomous ML on free GPUs.

| Date | Failure | Fix (in the code) |
|---|---|---|
| 2026-12-15 | Kaggle API returns 403 (not 404) when versioning a missing dataset | `store_update` falls back to `datasets create` on 403 |
| 2026-12-15 | Unsplash Lite zip nests everything under a versioned dir | kernels glob `**/photos` recursively instead of hardcoding paths |
| 2026-12-15 | The 'lite' zip is metadata-only — images live on the CDN | threaded CDN download stage with per-image retries |
| 2026-12-15 | API-created datasets are PRIVATE by default | `make_public`: metadata download → `isPrivate:false` → `--update` (probe-verified 200) |
| 2026-12-15 | Crop math inverted → distorted wallpapers, silent data loss on hi-res | cover-scale-then-crop; zero-kept raises loudly |
| 2026-12-15 | peft >=0.16 refuses torchao 0.10 (Kaggle default) | kernels `pip uninstall torchao` before any peft import |
| 2026-12-16 | Quota regex read the *used* column → deadlock after weekly reset | parse the *remaining* column; unknown quota defers |
| 2026-12-16 | One transient API blip re-ran 4h GPU jobs | transport errors → `unknown` (keep polling); only exact status strings act |
| 2026-12-16 | 700MB dataset upload exceeded 2h subprocess timeout | 4h upload timeout + resumable harvests (reuse fully-downloaded dirs) |
| 2026-12-16 | Sequential account processing: one slow upload blocked everything | thread-parallel account threads + per-account state saves |

## What each kernel does (read the .ipynb next to this README)

| Kernel | What it does | Key technique |
|---|---|---|
| `pw-dataprep-*` | 25k Unsplash photos → 512×896 crops + BLIP captions | threaded CDN fetch (12 workers), cover-scale crop, batch-24 fp16 captioning |
| `pw-lora-full-*` | self-prep + LoRA training in ONE 9h session | r64 LoRA on attention (fp32 adapter, fp16 base, autocast), global time budget, seeds 11/22/33 |
| `pw-quant-*` | merge LoRA → ONNX → int4 | peft layer.merge(), torch.onnx.export (opset 14), MatMul4Bits with int8 fallback |
| `pw-tflite-w` | winner → TFLite for Pixel/Mali GPUs | reads quant stats from the store, picks best CLIP, onnx2tf fp16 |
| `pw-qnn-w` | winner → Snapdragon Hexagon NPU binary | Qualcomm AI Hub compile job, `qnn_context_binary`, per-SoC target |

## Recent cycles

| When (UTC) | Event | Detail |
|---|---|---|
| 2026-12-19T04:31:32Z | harvest | qlora jaigoyalbaiiiii steps=750 clip=0.3261 |
| 2026-12-19T04:31:26Z | harvest | qlora kitanshhhh steps=750 clip=0.3188 |
| 2026-12-19T04:11:29Z | harvest | qlora priyankabaiiiii steps=750 clip=0.3121 |
| 2026-12-19T03:25:06Z | dispatch | jaigoyalbaiiiii/pw-qlora4-b |
| 2026-12-19T03:25:04Z | dispatch | kitanshhhh/pw-qlora4-c |
| 2026-12-19T03:14:55Z | requeue | kitanshhhh/pw-qlora4-c |
| 2026-12-19T03:14:55Z | fail | kitanshhhh/pw-qlora4-c |
| 2026-12-19T03:14:54Z | requeue | jaigoyalbaiiiii/pw-qlora4-b |
| 2026-12-19T03:14:54Z | fail | jaigoyalbaiiiii/pw-qlora4-b |
| 2026-12-19T03:05:04Z | dispatch | priyankabaiiiii/pw-qlora4-a |
| 2026-12-19T02:54:53Z | requeue | priyankabaiiiii/pw-qlora4-a |
| 2026-12-19T02:54:53Z | fail | priyankabaiiiii/pw-qlora4-a |

## Artifacts

- `pw-toy` on priyankabaiiiii: harvested 2026-12-15T17:41:24Z
- `pw-dataprep-b` on jaigoyalbaiiiii: harvested 2026-12-15T20:06:30Z → dataset `jaigoyalbaiiiii/pocketwall-data-b`
- `pw-lora-full-b` on jaigoyalbaiiiii: harvested 2026-12-16T07:49:34Z → dataset `jaigoyalbaiiiii/pocketwall-ckpt-b`
- `pw-lora-full-c` on kitanshhhh: harvested 2026-12-16T07:49:36Z → dataset `kitanshhhh/pocketwall-ckpt-c`
- `pw-lora-full-a` on priyankabaiiiii: harvested 2026-12-16T07:59:38Z → dataset `priyankabaiiiii/pocketwall-ckpt-a`
- `pw-quant-a` on priyankabaiiiii: harvested 2026-12-16T09:46:12Z → dataset `priyankabaiiiii/pocketwall-artifact-a`
- `pw-quant-b` on jaigoyalbaiiiii: harvested 2026-12-16T09:59:52Z → dataset `jaigoyalbaiiiii/pocketwall-artifact-b`
- `pw-quant-c` on kitanshhhh: harvested 2026-12-16T10:00:08Z → dataset `kitanshhhh/pocketwall-artifact-c`
- `pw-tflite-w` on jaigoyalbaiiiii: harvested 2026-12-16T15:49:20Z → dataset `pocketwall-artifact-winner-tflite`
- `pw-qlora-a` on priyankabaiiiii: harvested 2026-12-17T20:46:37Z → dataset `priyankabaiiiii/pocketwall-r2-ckpt-a`
- `pw-qlora-c` on kitanshhhh: harvested 2026-12-17T20:56:38Z → dataset `kitanshhhh/pocketwall-r2-ckpt-c`
- `pw-qlora-b` on jaigoyalbaiiiii: harvested 2026-12-17T21:07:00Z → dataset `jaigoyalbaiiiii/pocketwall-r2-ckpt-b`
- `pw-qlora3-a` on priyankabaiiiii: harvested 2026-12-18T04:36:30Z → dataset `priyankabaiiiii/pocketwall-r3-ckpt-a`
- `pw-qlora3-c` on kitanshhhh: harvested 2026-12-18T04:36:30Z → dataset `kitanshhhh/pocketwall-r3-ckpt-c`
- `pw-qlora3-b` on jaigoyalbaiiiii: harvested 2026-12-18T04:36:31Z → dataset `jaigoyalbaiiiii/pocketwall-r3-ckpt-b`
- `pw-qlora4-a` on priyankabaiiiii: harvested 2026-12-19T04:08:38Z → dataset `priyankabaiiiii/pocketwall-r4-ckpt-a`
- `pw-qlora4-c` on kitanshhhh: harvested 2026-12-19T04:28:41Z → dataset `kitanshhhh/pocketwall-r4-ckpt-c`
- `pw-qlora4-b` on jaigoyalbaiiiii: harvested 2026-12-19T04:28:44Z → dataset `jaigoyalbaiiiii/pocketwall-r4-ckpt-b`

## Latest samples

![grid-jaigoyalbaiiiii.png](results/samples/grid-jaigoyalbaiiiii.png)
![grid-kitanshhhh.png](results/samples/grid-kitanshhhh.png)
![grid-priyankabaiiiii.png](results/samples/grid-priyankabaiiiii.png)

## Roadmap

- [x] P0 prove the loop
- [x] P1 data: Unsplash Lite + BLIP captions
- [x] P2 LoRA r64 scene adaptation (512×896)
- [ ] P3 step-distill + int4 export
- [ ] P4 eval gate + first Release
- [ ] P5 Compose demo app on moto
- [ ] P6 forever-mode: scenes + style-of-the-week LoRAs

## Model downloads & winner

| Rank | Account (seed) | CLIP mean | Unet artifact | Size | Download |
|---|---|---|---|---|---|
| 1 | kitanshhhh (seed 33) 🏆 **WINNER** | 0.2057 | `unet.int8.onnx` | ~1157 MB | _quantizing_ |
| 2 | priyankabaiiiii (seed 11) | 0.2051 | `unet.int8.onnx` | ~1157 MB | _quantizing_ |
| 3 | jaigoyalbaiiiii (seed 22) | 0.1929 | `unet.int8.onnx` | ~1157 MB | _quantizing_ |

_R1's 🏆 above won the relative CLIP gate but failed the later visual pass (composition collapse); it stays published for provenance. The effective phone model is the clean base until a round passes both gates._ The tflite-gpu
variant of the same winner builds in P4 and lands as
`pocketwall-artifact-winner-tflite`; the Snapdragon NPU build compiles
via Qualcomm AI Hub and lands as
[`pocketwall-artifact-qnn`](https://www.kaggle.com/datasets/jaigoyalbaiiiii/pocketwall-artifact-qnn)
(precompiled-QNN-ONNX context binary + int8 ONNX source, Hexagon v75-class).

## Quality rounds (post-training)

_Gate: a round must beat the clean base on CLIP (baseline floor) AND pass the composition check (edge-density vs the base grid; smudge collapse fails). All rounds stay published; the pointer only moves on a double pass. From r4 on the floor is the prior champion re-measured in-kernel, and the paired margin must clear 0.005: the same champion scored 0.3107-0.3255 across eval seeds, so a win inside noise does not move the crown._

**Round 2 — QLoRA r128, full-range timesteps (recipe retired):**

| Account (seed) | CLIP mean | vs base | Composition | Artifact |
|---|---|---|---|---|
| jaigoyalbaiiiii (seed 66) | 0.2200 | below base (0.2200 < 0.3146) | 0.09 (smudge) | [pocketwall-r2-artifact-b](https://www.kaggle.com/datasets/jaigoyalbaiiiii/pocketwall-r2-artifact-b/) |
| kitanshhhh (seed 55) | 0.2189 | below base (0.2189 < 0.3205) | 0.12 (smudge) | [pocketwall-r2-artifact-c](https://www.kaggle.com/datasets/kitanshhhh/pocketwall-r2-artifact-c/) |
| priyankabaiiiii (seed 44) | 0.2279 | below base (0.2279 < 0.3086) | 0.13 (smudge) | [pocketwall-r2-artifact-a](https://www.kaggle.com/datasets/priyankabaiiiii/pocketwall-r2-artifact-a/) |

_r2 has not passed the gate (CLIP floor + composition); the clean base remains the phone model._

**Round 3 — distill-aware micro-LoRA (native few-step grid):**

| Account (seed) | CLIP mean | vs base | Composition | Artifact |
|---|---|---|---|---|
| jaigoyalbaiiiii (seed 166) | 0.3176 | beats base (0.3176 > 0.3111) | 0.42 (ok) | [pocketwall-r3-artifact-b](https://www.kaggle.com/datasets/jaigoyalbaiiiii/pocketwall-r3-artifact-b/) |
| kitanshhhh (seed 155) | 0.3160 | beats base (0.3160 > 0.3111) | 0.39 (ok) | [pocketwall-r3-artifact-c](https://www.kaggle.com/datasets/kitanshhhh/pocketwall-r3-artifact-c/) |
| priyankabaiiiii (seed 144) | 0.3230 | beats base (0.3230 > 0.3175) | 0.13 (smudge) | [pocketwall-r3-artifact-a](https://www.kaggle.com/datasets/priyankabaiiiii/pocketwall-r3-artifact-a/) |

🏆 **New phone model: r3** (jaigoyalbaiiiii, CLIP 0.3176 vs base 0.3111, composition ok). All earlier rounds stay published; nothing is ever removed.
 Snapdragon NPU build: [`pocketwall-r3-qnn-b`](https://www.kaggle.com/datasets/jaigoyalbaiiiii/pocketwall-r3-qnn-b) (precompiled QNN context binary + int8 ONNX source, AI Hub S24-family).

**Round 4 — champion-stacked refinement (micro-LoRA on r3 winner):**

| Account (seed) | CLIP mean | vs base | Composition | Artifact |
|---|---|---|---|---|
| jaigoyalbaiiiii (seed 266) | 0.3261 | above champion floor (0.3261 > 0.3255) | 0.89 (ok) | [pocketwall-r4-artifact-b](https://www.kaggle.com/datasets/jaigoyalbaiiiii/pocketwall-r4-artifact-b/) |
| kitanshhhh (seed 255) | 0.3188 | above champion floor (0.3188 > 0.3158) | 0.53 (ok) | [pocketwall-r4-artifact-c](https://www.kaggle.com/datasets/kitanshhhh/pocketwall-r4-artifact-c/) |
| priyankabaiiiii (seed 244) | 0.3121 | above champion floor (0.3121 > 0.3107) | 0.70 (ok) | [pocketwall-r4-artifact-a](https://www.kaggle.com/datasets/priyankabaiiiii/pocketwall-r4-artifact-a/) |

_r4 trained cleanly but its margins sit inside the eval-seed noise floor (the unchanged champion scored 0.3107-0.3255 across the three kernels); the r3 champion retains the crown._

## Variant roadmap

| Variant | Target device | Status |
|---|---|---|
| `cpu-int4` | everything | ✅ this run (universal baseline) |
| `tflite-gpu` | Pixel / Mali GPUs | 🔄 P4 — winner auto-converts |
| `qnn-v75` / `-v79` | Snapdragon Hexagon NPU (1-3s/wallpaper) | ⏳ P6 — needs a free
[Qualcomm AI Hub](https://app.aihub.qualcomm.com) API token (Settings → API Token),
then `pip install qai-hub && qai-hub configure --api_token <TOKEN>` on the VPS; the
compile job targets your moto's exact SoC (`adb shell getprop ro.soc.model`) |

## On-device deployment (Android)

The quantized artifacts are standard ONNX — they run on any modern Android
device via [ONNX Runtime](https://onnxruntime.ai) (`onnxruntime-android` AAR,
CPU execution; int4 block-wise ops supported on ARM64 in ORT ≥ 1.19).

- **Recipe**: 4 steps, guidance scale 0.0 (turbo), 512×896, UniPC/DDIM scheduling
- **Expected speed**: ~10–25 s/wallpaper on flagship (Pixel 9 class),
  ~15–40 s on mid-range — CPU path, no NPU required
- **App assets**: bundle the CLIP BPE tokenizer files (`vocab.json` +
  `merges.txt` from the `stabilityai/sd-turbo` tokenizer) — static across
  all SD-1.x-family models, included in the app, not the artifact
- **Memory**: full int4 pipeline < 1.2 GB of weights; fits 12 GB devices
- **Test device: Moto Edge 60** — MediaTek Dimensity 7300 (`MT6878`), so the
  Snapdragon-only QNN binary does NOT apply to it: the fast path here is
  `tflite-gpu` (Mali-G615 GPU delegate), with `cpu-int4` as fallback. The QNN
  variant remains published for Snapdragon readers. One-line re-target if a
  Snapdragon test device is ever added.

### Chipset coverage — why variants exist

| Chipset | NPU accessible to third parties? | Best variant on that phone |
|---|---|---|
| Snapdragon (moto, Samsung US, OnePlus, Xiaomi) | ✅ Hexagon via Qualcomm QNN | `qnn` (~1-3s/wallpaper) |
| Google Tensor (Pixel) | ❌ TPU is closed; TFLite/AI Edge is the only door | `tflite-gpu` (Mali GPU) |
| Samsung Exynos (intl. flagships) | ❌ ENN is closed | `tflite-gpu` (Xclipse = Mali GPU) |
| MediaTek Dimensity (budget/mid) | ⚠️ APU needs enterprise NeuroPilot | `tflite-gpu` (GPU delegate) |
| Anything else / fallback | — | `cpu-int4` (universal baseline) |

_This fragmentation is an industry openness problem, not a technical one:_
_every vendor's NPU needs its own compiler, SDK and op coverage. The `cpu-int4`
_baseline exists precisely so no device is left behind._

## Use it on Android (integration sketch)

```kotlin
// build.gradle.kts: implementation("com.microsoft.onnxruntime:onnxruntime-android:1.18.0")
val env = OrtEnvironment.getEnvironment()
val session = env.createSession("unet.int8.onnx") // from the winner artifact (1x4x112x64 latent)
val textEmb = clipTextEncoder(tokenize(prompt))    // 1x77x1024 (CLIP int8, bundled)
var latent = randLatent()                          // 1x4x112x64, pure noise
for (t in floatArrayOf(999f, 749f, 499f, 249f)) {  // SD-Turbo: 4 steps, guidance 0
    val noise = session.run(mapOf(
        "sample" to OnnxTensor.createTensor(env, latent),
        "timestep" to OnnxTensor.createTensor(env, floatArrayOf(t)),
        "encoder_hidden_states" to OnnxTensor.createTensor(env, textEmb)))
    latent = schedulerStep(latent, noise)
}
val wallpaper = vaeDecode(latent)                  // 1x3x512x896 -> Bitmap
```

_Sketch, not the shipped app: it shows the whole integration --- pick the
artifact for the chipset (QNN binary on Snapdragon, TFLite/ONNX elsewhere),
run 4 UNet steps + one VAE decode entirely on-device. No server, no prompt
leaves the phone._

## Data & licenses

- Images: [Unsplash Lite](https://github.com/unsplash/datasets) (free license),
  auto-captioned with BLIP. No human faces by policy.
- Base weights: SD-Turbo lineage (CreativeML OpenRAIL-M).
- Code datasets/checkpoints rotate per Kaggle account; see `STATE.json` for pointers.
- Captioned corpus (canonical): [pocketwall-data-a](https://www.kaggle.com/datasets/priyankabaiiiii/pocketwall-data-a) — ~8.3k 512×896 tall crops + BLIP captions, Unsplash-sourced.

## Repo map

```text
babysitter/   state machine + systemd units (the only always-on component)
kernels/      Kaggle kernels, one dir per dispatchable job
configs/      dispatch configs injected into kernels via the store dataset
results/      stats, metrics, sample grids (committed every cycle)
app/          Android Compose demo (P5)
```
