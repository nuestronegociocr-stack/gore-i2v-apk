// i2v_engine.h — Motor de inferencia Image-to-Video para Xiaomi 15T (MT6899).
//
// Backend principal: TFLite C API + delegate NNAPI. En el Dimensity 8400-Ultra
// el HAL de NNAPI resuelve a mtk-neuron_shim (NeuroPilot 8.2.6), que orquesta
// los arreglos sistólicos de mtk-mdla_shim (CONV_2D/GEMM INT8) y el MVPU de
// mtk-dsp_shim (normalizaciones/vectoriales).
//
// Fallback automático: XNNPACK CPU (Cortex-A725, ASIMDDP/I8MM/SVE2).
//
// Disciplina de memoria: un único subgrafo residente a la vez; el modelo se
// mapea con mmap() (paginación bajo demanda desde UFS 4.1 a 5,18 GB/s) y los
// tensores de E/S viven en el TensorPool (AHardwareBuffer, cero-copia).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <tensorflow/lite/c/c_api.h>
#include <tensorflow/lite/c/c_api_types.h>
#include <tensorflow/lite/c/common.h>

namespace gore::i2v {

// Backend de cómputo efectivo tras la resolución del delegate.
enum class Backend : uint8_t {
  kNeuronNnapi = 0,  // NPU 880 vía NNAPI (mtk-neuron_shim)
  kCpuXnnpack = 1,   // CPU Cortex-A725 vía XNNPACK
};

// Configuración del motor. Los valores por defecto están calibrados para el
// MT6899 con la telemetría medida (ver docs/BLUEPRINT.md).
struct EngineConfig {
  std::string model_path;                 // Ruta al .tflite (se mapea con mmap)
  Backend backend = Backend::kNeuronNnapi;
  int32_t num_threads = 4;                // 4 de los 8 Cortex-A725 (dejar margen al SO)
  bool allow_fp16 = false;                // INT8 es 52,5 % más rápido en este silicio
  int32_t thermal_pause_c = 43;           // Pausa de enfriamiento por encima de esta temp
  int32_t thermal_abort_c = 48;           // Aborto duro por encima de esta temp
  // XNNPack solo es seguro con tensores ≤4D (el denoiser tiene 5D y su
  // reshape revienta). Se adjunta solo si se pide explícitamente.
  bool allow_xnnpack = false;
};

// Estadísticas de una invocación, para telemetría (Supabase).
struct InferenceStats {
  int64_t invoke_us = 0;        // Tiempo total de TfLiteInterpreterInvoke
  int64_t dispatch_us = 0;      // Latencia de despacho NNAPI (~2,11 ms en MT6899)
  int32_t peak_temp_c = 0;      // Temperatura máxima observada durante el paso
  bool throttled = false;       // true si la guarda térmica insertó una pausa
  bool used_fallback = false;   // true si se ejecutó en CPU tras fallar la NPU
};

// Códigos de error tipados (nunca excepciones a través de JNI).
enum class EngineError : int32_t {
  kOk = 0,
  kModelIoError = 1,        // mmap/read del .tflite falló
  kDelegateError = 2,       // delegate NNAPI rechazado (se degrada a CPU)
  kAllocationError = 3,     // TfLiteInterpreterAllocateTensors falló
  kInvokeError = 4,         // TfLiteInterpreterInvoke falló
  kNumericalError = 5,      // NaN/Inf en la salida
  kThermalAbort = 6,        // Temperatura crítica
  kNotLoaded = 7,           // Invoke sobre un motor descargado
};

class I2VEngine {
 public:
  explicit I2VEngine(const EngineConfig& cfg);
  ~I2VEngine();

  I2VEngine(const I2VEngine&) = delete;
  I2VEngine& operator=(const I2VEngine&) = delete;

  // Carga el modelo (mmap + creación del intérprete + resolución del delegate).
  // Si el delegate NNAPI es rechazado, degrada silenciosamente a XNNPACK CPU y
  // devuelve kOk con ActiveBackend() == kCpuXnnpack.
  EngineError Load();

  // Libera intérprete, delegate y el mapeo del modelo. Idempotente.
  void Unload();

  bool IsLoaded() const { return interpreter_ != nullptr; }

  // Ejecuta el grafo una vez. `input`/`output` son buffers del TensorPool
  // (tamaño = InputBytes()/OutputBytes()). Incluye guarda térmica y
  // verificación numérica de la salida.
  EngineError Invoke(const float* input, float* output,
                     InferenceStats* stats);

  Backend ActiveBackend() const { return active_backend_; }
  size_t InputBytes() const { return input_bytes_; }
  size_t OutputBytes() const { return output_bytes_; }
  // Multi-entrada: el buffer de entrada plana de Kotlin es la concatenación
  // de TODOS los tensores de entrada en orden (el denoiser tiene 3).
  const std::vector<size_t>& InputTensorBytes() const { return in_bytes_; }
  const std::vector<int>& InputTensorTypes() const { return in_types_; }
  // Acceso al intérprete (para consultar dims desde el puente JNI).
  TfLiteInterpreter* interpreter() const { return interpreter_; }
  EngineError LastError() const { return last_error_; }
  // Detalle legible del último fallo (para toast/telemetría vía JNI).
  const std::string& LastDetail() const { return last_detail_; }

 private:
  // Lee la temperatura del SoC desde sysfs (0 si no está disponible).
  int32_t ReadThermalC() const;

  // Pausa de enfriamiento si la temperatura supera el umbral. Devuelve false
  // si se debe abortar (temperatura crítica).
  bool ThermalGuard(InferenceStats* stats) const;

  // Escanea el buffer de salida buscando NaN/Inf (verificación numérica).
  static bool HasNonFinite(const float* data, size_t count);

  EngineConfig cfg_;
  TfLiteModel* model_ = nullptr;
  TfLiteInterpreter* interpreter_ = nullptr;
  TfLiteDelegate* delegate_ = nullptr;  // owned by interpreter after Create
  Backend active_backend_ = Backend::kCpuXnnpack;
  EngineError last_error_ = EngineError::kOk;
  std::string last_detail_;
  std::vector<size_t> in_bytes_;   // bytes por tensor de entrada (en orden)
  std::vector<int> in_types_;      // TfLiteType por tensor de entrada
  // XNNPack (opcional): se adjunta solo si cfg.allow_xnnpack (modelos 4D).
  // void* para no depender del header del delegate en este archivo.
  void* xnnpack_delegate_ = nullptr;
  void (*xnnpack_delete_)(void*) = nullptr;
  size_t input_bytes_ = 0;
  size_t output_bytes_ = 0;
};

}  // namespace gore::i2v
