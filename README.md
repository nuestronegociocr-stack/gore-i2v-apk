# Gore I2V — APK nativo Android (Xiaomi 15T / MT6899)

**Image-to-Video 100% local** en un APK nativo: AnimateDiff-Lightning (2 pasos)
sobre la NPU 880 vía NNAPI (NeuroPilot 8.2.6), con todas las librerías
empaquetadas en el APK. Sin PC, sin nube, sin Termux en tiempo de ejecución.

## Qué lleva el APK

| Componente | Origen | Empaquetado |
|---|---|---|
| Motor C++17 (NNAPI/TFLite, pool AHardwareBuffer, guarda térmica) | `app/src/main/cpp/` | `libgore_i2v.so` (CMake/NDK) |
| TensorFlow Lite 2.17.0 + delegate NNAPI | AAR oficial Maven Central | `libtensorflowlite_jni.so` en `jniLibs/arm64-v8a` |
| App Kotlin (UI, pipeline streaming, MediaCodec) | `app/src/main/java/` | Clases DEX |
| Modelos INT8 (~1,3 GB) | `tools_convert_to_tflite.py` | `filesDir/models/` (copiados por el usuario) |

## Compilación — dos vías

### A. 100% cloud (recomendada, sin PC)

1. Sube este repo a GitHub (`git push`, ver §Pipeline cloud abajo).
2. Actions → **convert-models** → Run workflow (w8a16, all) → publica los
   modelos verificados en el Release `models-latest` y dispara **build-apk**.
3. Actions → **build-apk** → Artifacts → `gore-i2v-apks` → APKs listos.

### B. Local (Android Studio o CLI)

```bash
# 1. TensorFlow Lite (headers + .so arm64-v8a)
bash scripts/download_tflite.sh

# 2. Modelos: usa el Botón 0 de la app (descarga + SHA-256) o genera:
python3 tools_convert_to_tflite.py --stage all --quant w8a16 --out-dir models/

# 3. Compilar
gradle :app:assembleDebug :app:assembleRelease
#    → app/build/outputs/apk/{debug,release}/
```

> Requisitos locales: Android Studio (Hedgehog+) con NDK 26.3.11579264 + CMake,
> JDK 17, Gradle 8.9. En CI todo eso lo instala `build-apk.yml` solo.

## Instalación en el Xiaomi 15T

```bash
adb install app/build/outputs/apk/debug/app-debug.apk
# o copia el APK al teléfono y ábrelo
```

1. Abre **Gore I2V** → **0 · Descargar modelos y docs** (baja el manifiesto y
   verifica SHA-256 de cada archivo; fuente dual GitHub Releases → Drive).
2. Selecciona una imagen → **Generar video** → reproduce el MP4.
3. La telemetría (Supabase → dashboard Vercel) se registra automáticamente.

## Pipeline 100% cloud (GitHub Actions)

Dos workflows encadenados, sin PC:

| Workflow | Disparador | Qué hace |
|---|---|---|
| `convert-models.yml` | `workflow_dispatch` (o push a tools/) | 16 tests → dry-run → conversión W8A16 (calibración KL) → **gate V8** (LiteRT: formas + salidas finitas) → Release `models-latest` con `models_manifest.json` |
| `build-apk.yml` | push / PR / al terminar convert (`workflow_run`) | tests → keystore estable → `app-debug.apk` + `app-release.apk` → Artifacts |

## Secrets (una sola vez: Settings → Secrets → Actions)

| Secret | Contenido |
|---|---|
| `KEYSTORE_B64` | `base64 -w0 gore-i2v-release.keystore` (genera con `scripts/gen_keystore.sh` y **guárdalo**: regenerarlo rompe las actualizaciones) |
| `KEYSTORE_PASSWORD` · `KEY_ALIAS` · `KEY_PASSWORD` | credenciales del keystore |

Sin estos secrets el release compila sin firmar (solo pruebas).

## Arquitectura (resumen)

- **Modelo:** AnimateDiff-Lightning 2 pasos (SD 1.5 UNet + módulo temporal),
  condicionado por la imagen (latente VAE como primer frame).
- **Runtime:** TFLite C API + delegate NNAPI → `mtk-neuron_shim` (NPU 880);
  fallback automático a XNNPACK CPU.
- **Cuantización:** INT8/W8A16 (52,5 % más rápido que FP16 en este silicio).
- **Memoria:** streaming mmap desde UFS 4.1, un subgrafo residente a la vez,
  pool `AHardwareBuffer` cero-copia. Pico RSS ~2,25 GB.
- **Térmica:** guarda por sysfs (pausa >43 °C); 2 pasos ≈ 1,2–1,6 s, dentro de
  la ventana de ~2 s sin throttling.

Ver `BLUEPRINT.md` para el análisis completo en 4 fases.

## Estructura

```
gore-i2v-apk/
├── README.md                  ← este archivo
├── BLUEPRINT.md               ← análisis arquitectónico completo
├── docs/BLUEPRINT_REPRODUCIBILIDAD.md ← procedimiento canónico V1–V9
├── models/                    ← 3 .tflite de validación (contrato exacto)
├── models_manifest.json       ← manifiesto vivo (archivos + SHA-256)
├── settings.gradle.kts / build.gradle.kts / gradle.properties
├── .github/workflows/         ← convert-models.yml + build-apk.yml
├── scripts/download_tflite.sh ← descarga TFLite (headers + .so)
├── scripts/gen_keystore.sh    ← keystore de firma (generar UNA vez)
├── tools/                     ← quant_math + tests + build_smoke + verify_and_manifest
├── tools_convert_to_tflite.py ← checkpoint → TFLite W8A16/W8A8
├── tools_bench_npu.py         ← benchmark NPU (TOPS, térmica, Supabase)
└── app/
    ├── build.gradle.kts       ← dependencias (AndroidX, coroutines; TFLite vía jniLibs)
    └── src/main/
        ├── AndroidManifest.xml
        ├── java/com/gore/i2v/
        │   ├── MainActivity.kt    ← UI completa
        │   ├── ModelManager.kt    ← verificación de modelos/almacenamiento
        │   ├── I2VEngine.kt       ← wrapper JNI
        │   └── Pipeline.kt        ← orquestación streaming + MediaCodec
        ├── cpp/                   ← motor nativo C++17
        │   ├── CMakeLists.txt
        │   ├── include/ (i2v_engine.h, tensor_pool.h)
        │   └── src/ (i2v_engine.cpp, tensor_pool.cpp, jni_bridge.cpp)
        └── jniLibs/arm64-v8a/     ← libtensorflowlite_jni.so (script de descarga)
```

## Respaldo y continuidad

- Drive: `Gore AI Studio — Pendiente de terminar — 2026-11-30/10_GoreI2V_APK_Android`
- Notion: página del blueprint · Linear: proyecto Gore I2V (NUE-8/9/10)
- Supabase: tabla `telemetry` · Vercel: dashboard `gore-i2v-telemetry`
