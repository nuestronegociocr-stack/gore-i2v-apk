#!/usr/bin/env bash
# download_tflite.sh — Prepara el runtime TFLite/LiteRT del motor nativo:
#   - libLiteRt.so (arm64-v8a)  ← AAR oficial LiteRT 2.4.1 (Google Maven)
#   - headers C API             ← AAR TFLite 2.16.1 (la ABI C es idéntica)
#
# ¿Por qué LiteRT 2.4.1 y no TFLite 2.16.1?
#   · denoiser_2step.tflite es un BigFlatbuffer de 2.298.378.528 B (>2 GB):
#     el runtime 2.16 NO puede leerlo; LiteRT ≥ 2.17 sí (verificado con
#     ai-edge-litert 2.4.1: parsea y hace AllocateTensors en CPU puro).
#   · Ops del denoiser: FULLY_CONNECTED v5, TRANSPOSE v4, RESIZE_NN v3,
#     BROADCAST_TO v2 → requieren kernels ≥ 2.17.
#   · vae_encoder/vae_decoder verificados con inferencia real sobre 2.4.1.
#
# Notas verificadas (2026-12-01):
#   · TFLite 2.17.0 ya no publica .aar (solo .jar/.pom → 404).
#   · LiteRT ≥ 2.0 exporta la API C clásica (TfLiteModelCreateFromFile, …)
#     en libLiteRt.so, PERO sin TfLiteNnapiDelegateCreate → el motor lo
#     resuelve con dlsym (i2v_engine.cpp) y degrada a CPU si no existe.
#   · Los headers del AAR 2.16.1 siguen siendo válidos (estructuras opacas).
set -euo pipefail

TFLITE_HEADERS_VERSION="2.16.1"
LITERT_VERSION="2.4.1"
TFLITE_AAR_URL="https://repo1.maven.org/maven2/org/tensorflow/tensorflow-lite/${TFLITE_HEADERS_VERSION}/tensorflow-lite-${TFLITE_HEADERS_VERSION}.aar"
TFLITE_AAR_URL_FALLBACK="https://dl.google.com/dl/android/maven2/org/tensorflow/tensorflow-lite/${TFLITE_HEADERS_VERSION}/tensorflow-lite-${TFLITE_HEADERS_VERSION}.aar"
LITERT_AAR_URL="https://dl.google.com/dl/android/maven2/com/google/ai/edge/litert/litert/${LITERT_VERSION}/litert-${LITERT_VERSION}.aar"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

HDR="$ROOT/app/src/main/cpp/third_party/tflite/headers/tensorflow/lite/c/c_api.h"
SO="$ROOT/app/src/main/jniLibs/arm64-v8a/libLiteRt.so"

# Offline-first: los binarios verificados ya viven en el repo. Solo se
# descarga si faltan (rate-limit 429 de Maven en runners).
if [ -f "$HDR" ] && [ -f "$SO" ]; then
  echo "[litert] ya presente en el repo (offline) — nada que descargar."
  echo "[litert] OK."
  exit 0
fi

echo "[litert] Descargando AAR LiteRT ${LITERT_VERSION} ..."
curl -fL --retry 5 --retry-delay 10 --retry-all-errors "$LITERT_AAR_URL" -o "$TMP/litert.aar"

echo "[litert] Extrayendo libLiteRt.so (arm64-v8a) ..."
mkdir -p "$ROOT/app/src/main/jniLibs/arm64-v8a"
unzip -q -o "$TMP/litert.aar" "jni/arm64-v8a/libLiteRt.so" -d "$TMP/litert"
cp "$TMP/litert/jni/arm64-v8a/libLiteRt.so" "$ROOT/app/src/main/jniLibs/arm64-v8a/"

if [ ! -f "$HDR" ]; then
  echo "[tflite] Descargando AAR TFLite ${TFLITE_HEADERS_VERSION} (solo headers) ..."
  if ! curl -fL --retry 5 --retry-delay 10 --retry-all-errors "$TFLITE_AAR_URL" -o "$TMP/tflite.aar"; then
    echo "[tflite] fuente principal caída — probando Google Maven ..."
    curl -fL --retry 5 --retry-delay 10 --retry-all-errors "$TFLITE_AAR_URL_FALLBACK" -o "$TMP/tflite.aar"
  fi
  mkdir -p "$ROOT/app/src/main/cpp/third_party/tflite"
  unzip -q -o "$TMP/tflite.aar" "headers/*" -d "$TMP/tfl"
  rm -rf "$ROOT/app/src/main/cpp/third_party/tflite/headers"
  cp -r "$TMP/tfl/headers" "$ROOT/app/src/main/cpp/third_party/tflite/headers"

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
fi

echo "[litert] OK. libLiteRt.so ${LITERT_VERSION} + headers listos. Compila con:"
echo "  gradle :app:assembleDebug"
