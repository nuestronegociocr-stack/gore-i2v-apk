#!/usr/bin/env bash
# download_tflite.sh — Descarga el AAR oficial de TensorFlow Lite 2.16.1 y
# extrae lo necesario para compilar el motor nativo:
#   - headers C API (+ nnapi_delegate_c_api.h) → app/src/main/cpp/third_party/tflite/headers
#   - libtensorflowlite_jni.so (arm64-v8a) → app/src/main/jniLibs/arm64-v8a
#     (Gradle lo empaqueta automáticamente en el APK)
#
# Verificado en sandbox (2026-12-01):
#   · 2.17.0 ya no publica .aar (solo .jar/.pom → 404).
#   · LiteRT ≥ 2.0 renombra el .so a libLiteRt.so y NO exporta
#     TfLiteNnapiDelegateCreate (sin delegate NNAPI para el motor).
#   · 2.16.1 SÍ trae headers/ dentro del AAR + libtensorflowlite_jni.so con
#     TfLiteNnapiDelegateCreate/Delete exportados (ABI C estable).
#
# El .so incluye el runtime completo + el delegate NNAPI, que en el MT6899
# resuelve a mtk-neuron_shim (NeuroPilot 8.2.6).
set -euo pipefail

TFLITE_VERSION="2.16.1"
AAR_URL="https://repo1.maven.org/maven2/org/tensorflow/tensorflow-lite/${TFLITE_VERSION}/tensorflow-lite-${TFLITE_VERSION}.aar"
AAR_URL_FALLBACK="https://dl.google.com/dl/android/maven2/org/tensorflow/tensorflow-lite/${TFLITE_VERSION}/tensorflow-lite-${TFLITE_VERSION}.aar"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

HDR="$ROOT/app/src/main/cpp/third_party/tflite/headers/tensorflow/lite/c/c_api.h"
SO="$ROOT/app/src/main/jniLibs/arm64-v8a/libtensorflowlite_jni.so"

# Offline-first: los binarios verificados ya viven en el repo (3.3 MB .so +
# headers). Solo se descarga si faltan (rate-limit 429 de Maven en runners).
if [ -f "$HDR" ] && [ -f "$SO" ]; then
  echo "[tflite] ya presente en el repo (offline) — nada que descargar."
  echo "[tflite] OK."
  exit 0
fi

echo "[tflite] Descargando AAR ${TFLITE_VERSION} ..."
if ! curl -fL --retry 5 --retry-delay 10 --retry-all-errors "$AAR_URL" -o "$TMP/tflite.aar"; then
  echo "[tflite] fuente principal caída — probando Google Maven ..."
  curl -fL --retry 5 --retry-delay 10 --retry-all-errors "$AAR_URL_FALLBACK" -o "$TMP/tflite.aar"
fi

echo "[tflite] Extrayendo headers C API (incluidos en el AAR) ..."
mkdir -p "$ROOT/app/src/main/cpp/third_party/tflite"
unzip -q -o "$TMP/tflite.aar" "headers/*" -d "$TMP/aar"
rm -rf "$ROOT/app/src/main/cpp/third_party/tflite/headers"
cp -r "$TMP/aar/headers" "$ROOT/app/src/main/cpp/third_party/tflite/headers"

echo "[tflite] Extrayendo libtensorflowlite_jni.so (arm64-v8a) ..."
mkdir -p "$ROOT/app/src/main/jniLibs/arm64-v8a"
unzip -q -o "$TMP/tflite.aar" "jni/arm64-v8a/libtensorflowlite_jni.so" -d "$TMP/aar"
cp "$TMP/aar/jni/arm64-v8a/libtensorflowlite_jni.so" "$ROOT/app/src/main/jniLibs/arm64-v8a/"

# Headers async/registration no incluidos en el AAR (requeridos por core/c/c_api.h).
for h in "core/async/c/types.h" "core/c/registration_external.h"; do
  DST="$ROOT/app/src/main/cpp/third_party/tflite/headers/tensorflow/lite/$h"
  if [ ! -f "$DST" ]; then
    echo "[tflite] Descargando $h (TF v2.16.1) ..."
    mkdir -p "$(dirname "$DST")"
    curl -fL --retry 3 --retry-all-errors \
      "https://raw.githubusercontent.com/tensorflow/tensorflow/v2.16.1/tensorflow/lite/$h" \
      -o "$DST"
  fi
done

echo "[tflite] OK. Headers y .so listos. Compila con:"
echo "  gradle :app:assembleDebug"
