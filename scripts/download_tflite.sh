#!/usr/bin/env bash
# download_tflite.sh — Descarga el AAR oficial de TensorFlow Lite 2.17.0 de
# Maven Central y extrae lo necesario para compilar el motor nativo:
#   - headers C API        → app/src/main/cpp/third_party/tflite/headers
#   - libtensorflowlite_jni.so (arm64-v8a) → app/src/main/jniLibs/arm64-v8a
#     (Gradle lo empaqueta automáticamente en el APK)
#
# El .so incluye el runtime completo + el delegate NNAPI
# (TfLiteNnapiDelegateCreate), que en el MT6899 resuelve a
# mtk-neuron_shim (NeuroPilot 8.2.6). No se necesita la API Java de TFLite:
# el motor usa solo el C API vía JNI.
set -euo pipefail

TFLITE_VERSION="2.17.0"
AAR_URL="https://repo1.maven.org/maven2/org/tensorflow/tensorflow-lite/${TFLITE_VERSION}/tensorflow-lite-${TFLITE_VERSION}.aar"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "[tflite] Descargando AAR ${TFLITE_VERSION} ..."
curl -fL "$AAR_URL" -o "$TMP/tflite.aar"

echo "[tflite] Extrayendo headers C API ..."
mkdir -p "$ROOT/app/src/main/cpp/third_party/tflite"
unzip -q -o "$TMP/tflite.aar" "headers/*" -d "$TMP/aar"
cp -r "$TMP/aar/headers" "$ROOT/app/src/main/cpp/third_party/tflite/headers"

echo "[tflite] Extrayendo libtensorflowlite_jni.so (arm64-v8a) ..."
mkdir -p "$ROOT/app/src/main/jniLibs/arm64-v8a"
unzip -q -o "$TMP/tflite.aar" "jni/arm64-v8a/libtensorflowlite_jni.so" -d "$TMP/aar"
cp "$TMP/aar/jni/arm64-v8a/libtensorflowlite_jni.so" "$ROOT/app/src/main/jniLibs/arm64-v8a/"

echo "[tflite] OK. Headers y .so listos. Compila con:"
echo "  ./gradlew :app:assembleDebug"
