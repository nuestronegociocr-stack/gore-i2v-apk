# CMakeLists.txt — Motor nativo Gore I2V (Xiaomi 15T / MT6899, arm64-v8a)
#
# Compilación: Android Studio (NDK r26+) o Gradle CLI:
#   ./gradlew :app:assembleDebug
#
# TensorFlow Lite llega vía scripts/download_tflite.sh (AAR oficial 2.17.0):
#   - headers C API  → third_party/tflite/headers
#   - libtensorflowlite_jni.so → ../../jniLibs/arm64-v8a (Gradle lo empaqueta en el APK)
# El motor usa solo el C API vía JNI (sin la API Java de TFLite).
cmake_minimum_required(VERSION 3.22.1)
project(gore_i2v_native CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Flags para Cortex-A725 (ARMv9.2-A): FP16 + ASIMDDP (INT8 dot product)
add_compile_options(
    -O3
    -march=armv8.2-a+fp16+dotprod
    -fno-exceptions
    -fno-rtti
    -Wall
    -Wextra
)

find_library(log-lib log)
find_library(android-lib android)

# --- TensorFlow Lite (AAR oficial, descargado por el script) ---
set(TFLITE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/tflite)
# Runtime: LiteRT 2.4.1 (libLiteRt.so). La ABI C clásica es la misma que
# TFLite 2.16; el .so resuelve los modelos BigFlatbuffer >2 GB que el
# runtime 2.16 no puede leer.
set(TFLITE_JNI_LIB ${CMAKE_CURRENT_SOURCE_DIR}/../jniLibs/${ANDROID_ABI}/libLiteRt.so)
get_filename_component(TFLITE_JNI_LIB "${TFLITE_JNI_LIB}" ABSOLUTE)

# Auto-recuperación: si faltan headers o el .so, ejecuta el script de descarga.
if(NOT EXISTS "${TFLITE_DIR}/headers/tensorflow/lite/c/c_api.h"
   OR NOT EXISTS "${TFLITE_JNI_LIB}")
    message(STATUS "TFLite ausente — ejecutando scripts/download_tflite.sh ...")
    execute_process(
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/../../../../scripts/download_tflite.sh"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../../../.."
        RESULT_VARIABLE _tflite_dl_res)
    if(NOT _tflite_dl_res EQUAL 0)
        message(FATAL_ERROR "download_tflite.sh falló (código ${_tflite_dl_res}).")
    endif()
endif()

if(NOT EXISTS "${TFLITE_DIR}/headers/tensorflow/lite/c/c_api.h")
    message(FATAL_ERROR
        "No se encontraron los headers de TFLite en ${TFLITE_DIR}/headers. "
        "Ejecuta scripts/download_tflite.sh")
endif()
if(NOT EXISTS "${TFLITE_JNI_LIB}")
    message(FATAL_ERROR "No se encontró ${TFLITE_JNI_LIB}. Ejecuta scripts/download_tflite.sh")
endif()

add_library(tensorflowlite_jni SHARED IMPORTED)
set_target_properties(tensorflowlite_jni PROPERTIES
    IMPORTED_LOCATION ${TFLITE_JNI_LIB}
)

add_library(gore_i2v SHARED
    src/i2v_engine.cpp
    src/tensor_pool.cpp
    src/jni_bridge.cpp
)

target_include_directories(gore_i2v PRIVATE
    include
    ${TFLITE_DIR}/headers
)

target_link_libraries(gore_i2v
    ${log-lib}
    ${android-lib}          # AHardwareBuffer
    tensorflowlite_jni      # TFLite C API + delegate NNAPI (incluido en el .so)
)

set_target_properties(gore_i2v PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)
