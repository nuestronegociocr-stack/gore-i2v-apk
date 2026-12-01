<div align="center">

# 🎬 Gore I2V

### On-Device **Image-to-Video** for Xiaomi 15T · MediaTek Dimensity 8400-Ultra (MT6899)

**AnimateDiff-Lightning (2-step distilled diffusion) running on the NPU 880 — 100% offline,
no cloud inference, no Termux. Kotlin + C++17 native engine · LiteRT / NNAPI (NeuroPilot 8.2.6) · W8A16 quantization.**

*Generación de video desde imagen, 100% en el dispositivo: sin nube, sin suscripciones, sin internet.*

[![Platform](https://img.shields.io/badge/platform-Android%2015%2B-3DDC84?logo=android&logoColor=white)](https://developer.android.com)
[![SoC](https://img.shields.io/badge/SoC-MediaTek%20MT6899%20·%20Dimensity%208400--Ultra-blue)](https://www.mediatek.com)
[![NPU](https://img.shields.io/badge/NPU-880%20NeuroPilot%208.2.6-orange)](https://developer.mediatek.com)
[![Runtime](https://img.shields.io/badge/runtime-LiteRT%20·%20NNAPI-red)](https://ai.google.dev/edge/litert)
[![Language](https://img.shields.io/badge/Kotlin%202.0-5B8DEF?logo=kotlin&logoColor=white)](https://kotlinlang.org)
[![C++](https://img.shields.io/badge/C%2B%2B17-native-00599C?logo=cplusplus)](https://isocpp.org)
[![Quantization](https://img.shields.io/badge/quantization-W8A16%20·%20INT8%2FINT16-8A2BE2)](#benchmarks)
[![License](https://img.shields.io/badge/code%20license-MIT-green)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

[English](#english) · [Español](#español)

</div>

---

<a name="english"></a>
## 🇬🇧 English

**Gore I2V** turns a single image into a short video clip **entirely on your phone**. The pipeline —
VAE encode → 2-step distilled denoising (AnimateDiff-Lightning) → VAE decode → MediaCodec MP4 —
runs on the MediaTek **NPU 880** through LiteRT/NNAPI with automatic CPU fallback. Everything
(weights included) lives in `filesDir` on-device; the app phones home **only** for optional telemetry.

### Why this repo exists

Mobile diffusion research is scattered across papers, Colab notebooks and half-finished repos.
This is a **complete, measured, reproducible** stack: exact tensor contracts, roofline analysis,
SQNR/KL quantization math, a cloud CI that converts and *verifies* models before publishing them,
and an in-app downloader with SHA-256 verification. If you are researching **on-device video
generation**, **NPU delegation**, **W8A16 quantization** or **mobile diffusion** — this was built for you.

### ✨ Features

| | |
|---|---|
| 📱 **100% on-device** | No cloud inference. Works in airplane mode. |
| ⚡ **2-step distilled diffusion** | AnimateDiff-Lightning (ByteDance) adapted to I2V via VAE latent conditioning |
| 🧠 **NPU-first runtime** | LiteRT + NNAPI → `mtk-neuron_shim` (NeuroPilot 8.2.6), XNNPACK CPU fallback |
| 🎯 **W8A16 quantization** | INT8 per-channel weights + INT16 activations, KL-calibrated clipping |
| 🧮 **Rigorous math** | Tensor contracts, roofline model, SQNR/KL analysis — 16 unit tests in CI |
| 🔁 **Verified CI pipeline** | GitHub Actions converts models, runs LiteRT shape+finite gates, publishes SHA-256 manifests |
| 📦 **In-app model downloader** | Dual-source (GitHub Releases → Google Drive), checksum-verified, resumable |
| 📊 **Live telemetry** | Supabase events + Vercel dashboard (opt-in): dispatch latency, thermal throttling, RSS |
| 🎥 **Streaming encode** | Zero-copy `AHardwareBuffer` pool → MediaCodec H.264 MP4, bounded RSS (≤3.2 GB/stage) |

### 📐 Architecture

```
                    ┌──────────────────────────────────────────────┐
   image (512²) ──▶ │  Kotlin UI  →  Pipeline.kt  →  I2VEngine.kt  │
                    └───────────────┬──────────────────────────────┘
                                    │ JNI (nativeCreate / nativeInvoke)
                    ┌───────────────▼──────────────────────────────┐
                    │  C++17 engine (i2v_engine.cpp)               │
                    │  · TensorPool (AHardwareBuffer, zero-copy)   │
                    │  · thermal guard (sysfs >43 °C pause)        │
                    │  · LiteRT C API + NNAPI delegate             │
                    └───┬──────────────┬──────────────┬────────────┘
                        ▼              ▼              ▼
                 vae_encoder     denoiser_2step    vae_decoder
                 (1,3,512,512)   (1,4,16,64,64)    (1,4,64,64)
                   →(1,4,64,64)   →(1,4,16,64,64)   →(1,3,512,512)
                        │              │              │
                        └──────────────▼──────────────┘
                              MediaCodec H.264 → MP4
```

### 📊 Benchmarks

Measured on a retail **Xiaomi 15T** (MT6899, 12 GB RAM, HyperOS, Android 15):

| Metric | Value | Note |
|---|---|---|
| Pipeline cost | **37.59 GMACs = 75.18 GOPs** | denoiser 31.65 G + VAE 5.94 G, 2 steps |
| NPU peak / sustained | 0.57 / **0.305 TOPS** (INT8) | NeuroPilot delegate |
| DRAM bandwidth | **33.11 GB/s** | roofline B |
| Roofline intensity | I\* = **17.2 ops/byte** | UNet ≈ 28.6 → compute-bound |
| NNAPI dispatch latency | **2.11 ms** median (p90 2.62 ms) | per in/out call |
| Dispatch budget / thermal window | **947 calls / 2 s** | 2-step pipeline fits easily |
| CPU↔NPU bus | **0.59 GB/s** (INT8) | the real transfer bottleneck |
| SQNR (simulated) | INT8 **42.05 dB** · INT16 **90.28 dB** · FP16 73.65 dB | W8A16 chosen |
| KL clip calibration | c\* = **3.213** | 2048-bin KL(P‖Q) |
| UFS 4.1 read | 5 181 MB/s | model mmap source |
| Peak RSS | ~2.25 GB | ≤3.2 GB hard limit per stage |

<details><summary><b>Tensor contract (normative)</b></summary>

| Model | Input | Output | MACs | Graph |
|---|---|---|---|---|
| `vae_encoder.tflite` | f32[1,3,512,512] | f32[1,4,64,64] | 2.97 G | RESHAPE→CONV_2D |
| `denoiser_2step.tflite` | f32[1,4,16,64,64] (+ t[1], ehs[1,77,768]) | f32[1,4,16,64,64] | 31.648 G | RESHAPE→CONV_2D×2 |
| `vae_decoder.tflite` | f32[1,4,64,64] | f32[1,3,512,512] | 2.97 G | RESHAPE→TRANSPOSE_CONV |

Latent video = 4·16·64·64 = **262,144 elements**. Every artifact is verified against this
contract by `tools/verify_and_manifest.py` (LiteRT interpreter, exact shapes, finite outputs).

</details>

### 🚀 Quickstart

**A. 100% cloud (no PC needed)** — push this repo, then run the `convert-models` GitHub Action
(conversion + W8A16 + verification gates → Release `models-latest`) which chains `build-apk`
(signed APKs as artifacts). Full walkthrough: [`docs/BLUEPRINT_REPRODUCIBILIDAD.md`](docs/BLUEPRINT_REPRODUCIBILIDAD.md).

**B. Local** — `bash scripts/download_tflite.sh && gradle :app:assembleDebug`, install the APK,
tap **0 · Download models** (SHA-256 verified), pick an image, **Generate**.

### 🔬 Reproducibility

This project treats engineering as science: [`docs/BLUEPRINT_REPRODUCIBILIDAD.md`](docs/BLUEPRINT_REPRODUCIBILIDAD.md)
defines a canonical procedure (P0–P8) and a verification matrix (V1–V9), including a **byte-exact
determinism proof** of the model build. Rebuild → same SHA-256, or it is not a reproduction.

### 🗂️ Repository structure

```
gore-i2v-apk/
├── app/src/main/java/com/gore/i2v/   # Kotlin: UI, Pipeline, ModelManager (dual-source downloader)
├── app/src/main/cpp/                 # C++17: i2v_engine, tensor_pool, jni_bridge
├── tools/                            # quant_math (SQNR/KL/roofline) + tests + model build + V8 gate
├── tools_convert_to_tflite.py        # checkpoint → TFLite W8A16/W8A8 (KL-calibrated)
├── tools_bench_npu.py                # NPU benchmark → Supabase telemetry payload
├── .github/workflows/                # convert-models.yml (model CI) + build-apk.yml (APK CI)
├── docs/BLUEPRINT_REPRODUCIBILIDAD.md# canonical reproducibility procedure V1–V9
└── models_manifest.json              # living manifest: artifacts + SHA-256 + sources
```

### 📚 Documentation

| Document | Contents |
|---|---|
| [`BLUEPRINT.md`](BLUEPRINT.md) | Full architectural blueprint (4 phases) |
| [`docs/BLUEPRINT_REPRODUCIBILIDAD.md`](docs/BLUEPRINT_REPRODUCIBILIDAD.md) | Reproducibility: contracts, math spec, verification matrix |
| [`tools/quant_math.py`](tools/quant_math.py) | The math core: SQNR, KL calibration, roofline, NV12 parity |

### 🤝 Contributing

Issues and PRs welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md). Hardware validation on other
MT68xx / Dimensity devices is especially valuable.

### 📜 License & attribution

- **Code**: [MIT](LICENSE) © 2026 Andrey Matamoros.
- **Derived models** (converted checkpoints): [CreativeML OpenRAIL-M](https://huggingface.co/spaces/CompVis/stable-diffusion-license),
  derived from [AnimateDiff-Lightning](https://huggingface.co/ByteDance/AnimateDiff-Lightning) (ByteDance)
  and [Stable Diffusion 1.5](https://huggingface.co/runwayml/stable-diffusion-v1-5) (Runway).
  Use restrictions apply — read the license before redistribution.
- Research weights referenced by the tools (MobileI2V artifacts) are **noncommercial** and are
  never redistributed by this repository.

### 🔎 Keywords

`image-to-video` `I2V` `AnimateDiff-Lightning` `AnimateDiff` `mobile diffusion` `on-device AI`
`edge AI` `video generation` `diffusion models` `stable diffusion` `MT6899` `Dimensity 8400-Ultra`
`MediaTek` `NeuroPilot` `NPU 880` `Mali-G720` `Cortex-A725` `LiteRT` `TensorFlow Lite` `NNAPI`
`W8A16` `INT8 quantization` `KL calibration` `SQNR` `roofline` `AHardwareBuffer` `MediaCodec`
`Kotlin` `C++17` `JNI` `Android 15` `Xiaomi 15T` `model compression` `mobile video generation`

---

<a name="español"></a>
## 🇪🇸 Español

**Gore I2V** convierte una imagen en un clip de video **completamente en el teléfono**: sin nube,
sin suscripciones, sin internet. El pipeline — encode VAE → denoising destilado en 2 pasos
(AnimateDiff-Lightning) → decode VAE → MP4 por MediaCodec — corre en la **NPU 880** vía
LiteRT/NNAPI (NeuroPilot 8.2.6) con fallback automático a CPU.

### Para quién es este repositorio

Si investigas **generación de video en el dispositivo**, **delegación a NPU**, **cuantización
W8A16** o **difusión móvil**: aquí hay un stack completo, medido y reproducible — contratos
tensoriales exactos, análisis roofline, matemática de cuantización SQNR/KL, CI en la nube que
convierte y **verifica** los modelos antes de publicarlos (LiteRT + SHA-256), y descargador
dentro de la app con verificación de checksums.

### 📊 Resultados medidos (Xiaomi 15T real)

| Métrica | Valor |
|---|---|
| Carga del pipeline | 37.59 GMACs = 75.18 GOPs (2 pasos) |
| Latencia de dispatch NNAPI | 2.11 ms (p90 2.62 ms) |
| DRAM | 33.11 GB/s · techo roofline I\* = 17.2 ops/byte |
| SQNR | INT8 42.05 dB · INT16 90.28 dB (W8A16 elegido) |
| Ventana térmica | ~2 s a carga NPU · presupuesto 947 dispatches |
| RSS pico | ~2.25 GB (límite duro 3.2 GB/etapa) |

### 🚀 Inicio rápido

1. **En la nube**: sube el repo → Action `convert-models` (conversión + verificación + Release) →
   `build-apk` se encadena solo → descarga los APKs.
2. **En el teléfono**: instala el APK → botón **0 · Descargar modelos** (SHA-256 verificado) →
   elige una imagen → **Generar**.

Guía completa y protocolo de verificación V1–V9:
[`docs/BLUEPRINT_REPRODUCIBILIDAD.md`](docs/BLUEPRINT_REPRODUCIBILIDAD.md).

### 📜 Licencia

Código **MIT** · modelos derivados **CreativeML OpenRAIL-M** (AnimateDiff-Lightning + SD 1.5) ·
pesos de investigación MobileI2V: uso no comercial, nunca redistribuidos aquí.
