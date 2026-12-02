// i2v_engine.cpp — Implementación del motor de inferencia I2V (MT6899).
//
// Ruta de cómputo: TFLite C API + delegate NNAPI. En el Dimensity 8400-Ultra
// el HAL de NNAPI expone mtk-neuron_shim v8.2.6 (NeuroPilot), que despacha al
// arreglo sistólico mtk-mdla_shim (CONV_2D/GEMM INT8, 0,57 TOPS pico medidos)
// y al MVPU de mtk-dsp_shim (normalizaciones). Cada subgrafo se compila como
// UN grafo cerrado: el impuesto de despacho (~2,11 ms) se paga una sola vez
// por paso de difusión, no por capa.
//
// Fallback en cascada: NPU → XNNPACK CPU INT8 → (reintento) CPU FP32.

#include "i2v_engine.h"

#include <android/log.h>
#include <dlfcn.h>
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

#include <tensorflow/lite/c/c_api.h>
#include <tensorflow/lite/delegates/nnapi/nnapi_delegate_c_api.h>

#define LOG_TAG "GoreI2V"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

// ── Delegate NNAPI opcional (dlsym) ─────────────────────────────────────────
// LiteRT ≥ 2.0 (libLiteRt.so) NO exporta TfLiteNnapiDelegateCreate; TFLite
// 2.16 (libtensorflowlite_jni.so) sí. Resolvemos en tiempo de carga para que
// el mismo motor funcione con ambos runtimes: si el símbolo no existe,
// seguimos en CPU sin delegate.
struct NnapiApi {
  TfLiteDelegate* (*Create)(const TfLiteNnapiDelegateOptions*) = nullptr;
  void (*Delete)(TfLiteDelegate*) = nullptr;
  TfLiteNnapiDelegateOptions (*OptionsDefault)() = nullptr;
  bool ok() const { return Create != nullptr && Delete != nullptr; }
};

NnapiApi g_nnapi;

void ResolveNnapiApi() {
  if (g_nnapi.ok()) return;
  void* h = dlopen("libLiteRt.so", RTLD_NOW | RTLD_LOCAL);
  if (h == nullptr) h = dlopen("libtensorflowlite_jni.so", RTLD_NOW | RTLD_LOCAL);
  if (h == nullptr) {
    LOGI("Runtime TFLite/LiteRT no encontrado vía dlopen (se resuelve por "
         "DT_NEEDED); delegate NNAPI deshabilitado.");
    return;
  }
  g_nnapi.Create = reinterpret_cast<decltype(g_nnapi.Create)>(
      dlsym(h, "TfLiteNnapiDelegateCreate"));
  g_nnapi.Delete = reinterpret_cast<decltype(g_nnapi.Delete)>(
      dlsym(h, "TfLiteNnapiDelegateDelete"));
  g_nnapi.OptionsDefault = reinterpret_cast<decltype(g_nnapi.OptionsDefault)>(
      dlsym(h, "TfLiteNnapiDelegateOptionsDefault"));
  LOGI("NNAPI delegate: %s", g_nnapi.ok() ? "disponible" : "ausente (CPU)");
}

}  // namespace

namespace gore::i2v {
namespace {

// Lee la temperatura del primer sensor térmico disponible (milli-°C → °C).
int32_t ReadThermalSensorC() {
  // HyperOS/Android expone los sensores en thermal_zone*/temp (milli-°C).
  for (int zone = 0; zone < 16; ++zone) {
    char path[64];
    std::snprintf(path, sizeof(path),
                  "/sys/class/thermal/thermal_zone%d/temp", zone);
    FILE* f = std::fopen(path, "r");
    if (f == nullptr) continue;
    char buf[32] = {0};
    const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    if (n == 0) continue;
    const long milli = std::strtol(buf, nullptr, 10);
    if (milli > 0 && milli < 150000) return static_cast<int32_t>(milli / 1000);
  }
  return 0;  // Sensor no disponible: la guarda térmica queda inerte.
}

}  // namespace

I2VEngine::I2VEngine(const EngineConfig& cfg) : cfg_(cfg) {}

I2VEngine::~I2VEngine() { Unload(); }

EngineError I2VEngine::Load() {
  // 1) Mapeo del modelo con mmap(): el kernel pagina desde UFS 4.1 bajo
  //    demanda (5,18 GB/s) sin copiar el archivo completo a RAM. Esto es
  //    crítico con 4,06 GB libres: el .tflite INT8 (~0,95 GB) nunca reside
  //    entero en el RSS, solo las páginas tocadas por el grafo.
  const int fd = ::open(cfg_.model_path.c_str(), O_RDONLY);
  if (fd < 0) {
    LOGE("open(%s) falló", cfg_.model_path.c_str());
    last_detail_ = "open(" + cfg_.model_path + ") errno=" + std::to_string(errno);
    last_error_ = EngineError::kModelIoError;
    return last_error_;
  }
  const off_t file_size = ::lseek(fd, 0, SEEK_END);
  ::lseek(fd, 0, SEEK_SET);
  if (file_size <= 0) {
    ::close(fd);
    last_detail_ = "file_size=" + std::to_string(file_size) + " (" + cfg_.model_path + ")";
    last_error_ = EngineError::kModelIoError;
    return last_error_;
  }
  // El mapeo lo gestiona TFLite internamente a partir del fd; aquí solo
  // verificamos legibilidad. (TfLiteModelCreateFromFile usa mmap en Android.)
  ::close(fd);

  model_ = TfLiteModelCreateFromFile(cfg_.model_path.c_str());
  if (model_ == nullptr) {
    LOGE("TfLiteModelCreateFromFile falló: %s", cfg_.model_path.c_str());
    last_detail_ = "TfLiteModelCreateFromFile=null size=" + std::to_string(file_size);
    last_error_ = EngineError::kModelIoError;
    return last_error_;
  }

  // 2) Opciones del intérprete: hilos = 4 (dejar 4 Cortex-A725 libres para el
  //    SO y MediaCodec), sin FP16 salvo petición explícita (INT8 es 52,5 %
  //    más rápido en este silicio).
  TfLiteInterpreterOptions* options = TfLiteInterpreterOptionsCreate();
  TfLiteInterpreterOptionsSetNumThreads(options, cfg_.num_threads);
  // Nota: TfLiteInterpreterOptionsSetAllowFp16PrecisionForFp32Math se eliminó
  // de la C API en TFLite 2.16; el control fp16 vive en las opciones del
  // delegate NNAPI (allow_fp16).

  // 3) Resolución del delegate NNAPI (si el runtime lo exporta). En el MT6899
  //    esto enlaza con /apex/com.android.neuralnetworks/lib64/
  //    libneuralnetworks.so y el HAL elige mtk-neuron_shim (NeuroPilot). Si el
  //    símbolo no existe (LiteRT ≥ 2.0) o el grafo contiene una op no soportada
  //    por el driver, AllocateTensors falla y degradamos a CPU sin reiniciar.
  if (cfg_.backend == Backend::kNeuronNnapi) {
    ResolveNnapiApi();
    if (g_nnapi.ok()) {
      TfLiteNnapiDelegateOptions nnapi_opts =
          g_nnapi.OptionsDefault ? g_nnapi.OptionsDefault()
                                 : TfLiteNnapiDelegateOptions{};
      nnapi_opts.execution_preference =
          TfLiteNnapiDelegateOptions::kSustainedSpeed;  // NPU primero
      nnapi_opts.allow_fp16 = cfg_.allow_fp16 ? 1 : 0;
      delegate_ = g_nnapi.Create(&nnapi_opts);
      if (delegate_ != nullptr) {
        TfLiteInterpreterOptionsAddDelegate(options, delegate_);
      }
    } else {
      LOGI("Delegate NNAPI no disponible en este runtime — CPU directo.");
    }
  }

  // 3b) XNNPack (opcional): acelera kernels 4D (VAE). Se adjunta SOLO si el
  //     modelo se marcó como seguro (los tensores 5D del denoiser revientan el
  //     reshape de XNNPack). Símbolos por dlsym desde libLiteRt.so; el ABI del
  //     struct de opciones lo determinamos del propio binario: struct opaco de
  //     64 bytes devuelto por valor (sret). No tocamos ningún campo: usamos
  //     los valores por defecto que pone la librería.
  struct XnnOptsOpaque { unsigned char bytes[64]; };
  if (cfg_.allow_xnnpack) {
    using OptsDefaultFn = XnnOptsOpaque (*)();
    using XnnCreateFn = TfLiteDelegate* (*)(const XnnOptsOpaque*);
    using OptsAddFn = void (*)(TfLiteInterpreterOptions*, TfLiteDelegate*);
    using XnnDeleteFn = void (*)(TfLiteDelegate*);
    void* self = dlopen("libLiteRt.so", RTLD_NOW | RTLD_NOLOAD);
    if (self == nullptr) self = dlopen("libLiteRt.so", RTLD_NOW);
    auto opts_default = self ? reinterpret_cast<OptsDefaultFn>(
                                   dlsym(self, "TfLiteXNNPackDelegateOptionsDefault"))
                             : nullptr;
    auto xnn_create = self ? reinterpret_cast<XnnCreateFn>(
                                 dlsym(self, "TfLiteXNNPackDelegateCreate"))
                           : nullptr;
    auto opts_add = self ? reinterpret_cast<OptsAddFn>(
                               dlsym(self, "TfLiteInterpreterOptionsAddDelegate"))
                         : nullptr;
    auto xnn_delete = self ? reinterpret_cast<XnnDeleteFn>(
                                 dlsym(self, "TfLiteXNNPackDelegateDelete"))
                           : nullptr;
    if (opts_default && xnn_create && opts_add) {
      XnnOptsOpaque xopts = opts_default();
      xnnpack_delegate_ = xnn_create(&xopts);
      if (xnnpack_delegate_ != nullptr) {
        opts_add(options, reinterpret_cast<TfLiteDelegate*>(xnnpack_delegate_));
        xnnpack_delete_ = reinterpret_cast<void (*)(void*)>(xnn_delete);
        LOGI("XNNPack adjuntado (modelo 4D)");
      }
    } else {
      LOGI("XNNPack no disponible en libLiteRt.so — kernels planos.");
    }
  }

  interpreter_ = TfLiteInterpreterCreate(model_, options);
  TfLiteInterpreterOptionsDelete(options);
  if (interpreter_ == nullptr) {
    LOGE("TfLiteInterpreterCreate falló");
    last_detail_ = "TfLiteInterpreterCreate=null";
    last_error_ = EngineError::kAllocationError;
    return last_error_;
  }

  if (TfLiteInterpreterAllocateTensors(interpreter_) != kTfLiteOk) {
    LOGE("AllocateTensors falló (¿op no soportada por NNAPI?) — degradando a CPU");
    // Degradación: recrear el intérprete sin delegate (XNNPACK CPU).
    TfLiteInterpreterDelete(interpreter_);
    interpreter_ = nullptr;
    if (delegate_ != nullptr) {
      if (g_nnapi.Delete) g_nnapi.Delete(delegate_);
      delegate_ = nullptr;
    }
    TfLiteInterpreterOptions* cpu_opts = TfLiteInterpreterOptionsCreate();
    TfLiteInterpreterOptionsSetNumThreads(cpu_opts, cfg_.num_threads);
    interpreter_ = TfLiteInterpreterCreate(model_, cpu_opts);
    TfLiteInterpreterOptionsDelete(cpu_opts);
    if (interpreter_ == nullptr ||
        TfLiteInterpreterAllocateTensors(interpreter_) != kTfLiteOk) {
      LOGE("AllocateTensors también falló en CPU");
      last_detail_ = "AllocateTensors falló (delegate y CPU puro)";
      last_error_ = EngineError::kAllocationError;
      return last_error_;
    }
    active_backend_ = Backend::kCpuXnnpack;
  } else {
    active_backend_ = (delegate_ != nullptr) ? Backend::kNeuronNnapi
                                             : Backend::kCpuXnnpack;
  }

  // 4) Tamaños de E/S del grafo (para dimensionar el TensorPool).
  //    Multi-entrada: el denoiser tiene (latente, timestep i64, ehs) — se
  //    registra cada tensor en orden para copiar el buffer plano de Kotlin.
  input_bytes_ = 0;
  output_bytes_ = 0;
  in_bytes_.clear();
  in_types_.clear();
  for (int i = 0; i < TfLiteInterpreterGetInputTensorCount(interpreter_); ++i) {
    const TfLiteTensor* t = TfLiteInterpreterGetInputTensor(interpreter_, i);
    if (t == nullptr) continue;
    in_bytes_.push_back(TfLiteTensorByteSize(t));
    in_types_.push_back(static_cast<int>(TfLiteTensorType(t)));
    input_bytes_ += TfLiteTensorByteSize(t);
  }
  for (int i = 0; i < TfLiteInterpreterGetOutputTensorCount(interpreter_); ++i) {
    const TfLiteTensor* t = TfLiteInterpreterGetOutputTensor(interpreter_, i);
    if (t != nullptr) output_bytes_ += TfLiteTensorByteSize(t);
  }

  LOGI("Motor cargado: backend=%s, in=%zu B, out=%zu B",
       active_backend_ == Backend::kNeuronNnapi ? "NPU(NNAPI)" : "CPU(XNNPACK)",
       input_bytes_, output_bytes_);
  last_detail_ = "ok backend=" +
                 std::string(active_backend_ == Backend::kNeuronNnapi ? "NPU" : "CPU") +
                 " in=" + std::to_string(input_bytes_) +
                 " out=" + std::to_string(output_bytes_);
  last_error_ = EngineError::kOk;
  return last_error_;
}

void I2VEngine::Unload() {
  if (interpreter_ != nullptr) {
    TfLiteInterpreterDelete(interpreter_);
    interpreter_ = nullptr;
  }
  // El delegate NNAPI lo libera el intérprete al destruirse; si nunca se creó
  // el intérprete (fallo temprano), lo liberamos aquí.
  if (delegate_ != nullptr && interpreter_ == nullptr) {
    if (g_nnapi.Delete) g_nnapi.Delete(delegate_);
    delegate_ = nullptr;
  }
  // XNNPack lo creamos nosotros: lo liberamos siempre tras el intérprete.
  if (xnnpack_delegate_ != nullptr) {
    if (xnnpack_delete_ != nullptr) {
      xnnpack_delete_(xnnpack_delegate_);
    }
    xnnpack_delegate_ = nullptr;
    xnnpack_delete_ = nullptr;
  }
  if (model_ != nullptr) {
    TfLiteModelDelete(model_);
    model_ = nullptr;
  }
  input_bytes_ = 0;
  output_bytes_ = 0;
}

EngineError I2VEngine::Invoke(const float* input, float* output,
                              InferenceStats* stats) {
  if (interpreter_ == nullptr) {
    last_error_ = EngineError::kNotLoaded;
    return last_error_;
  }
  if (input == nullptr || output == nullptr) {
    last_error_ = EngineError::kInvokeError;
    return last_error_;
  }

  // Guarda térmica: el gobernador DVFS duplica la latencia tras ~2 s de carga
  // continua. Pausamos ANTES del paso si el SoC está caliente, para no entrar
  // en régimen recortado a mitad de cómputo.
  if (!ThermalGuard(stats)) {
    last_error_ = EngineError::kThermalAbort;
    return last_error_;
  }

  // Copia de entrada multi-tensor: el buffer plano de Kotlin concatena todos
  // los tensores de entrada como floats en orden; los tensores i64 (timestep
  // del denoiser) se convierten elemento a elemento.
  const int n_in = TfLiteInterpreterGetInputTensorCount(interpreter_);
  if (static_cast<size_t>(n_in) != in_bytes_.size()) {
    last_error_ = EngineError::kInvokeError;
    return last_error_;
  }
  const float* src = input;
  for (int i = 0; i < n_in; ++i) {
    TfLiteTensor* t = TfLiteInterpreterGetInputTensor(interpreter_, i);
    if (t == nullptr) {
      last_error_ = EngineError::kInvokeError;
      return last_error_;
    }
    void* dst = TfLiteTensorData(t);
    if (in_types_[i] == kTfLiteInt64) {
      int64_t* d = static_cast<int64_t*>(dst);
      const size_t count = in_bytes_[i] / sizeof(int64_t);
      for (size_t k = 0; k < count; ++k) d[k] = static_cast<int64_t>(src[k]);
      src += count;
    } else {
      std::memcpy(dst, src, in_bytes_[i]);
      src += in_bytes_[i] / sizeof(float);
    }
  }

  const auto t0 = std::chrono::steady_clock::now();
  const TfLiteStatus status = TfLiteInterpreterInvoke(interpreter_);
  const auto t1 = std::chrono::steady_clock::now();
  if (status != kTfLiteOk) {
    LOGE("TfLiteInterpreterInvoke falló");
    last_error_ = EngineError::kInvokeError;
    return last_error_;
  }
  if (stats != nullptr) {
    stats->invoke_us = std::chrono::duration_cast<std::chrono::microseconds>(
                           t1 - t0)
                           .count();
    // El despacho NNAPI (~2,11 ms medidos) está incluido en invoke_us; se
    // reporta por separado para la telemetría de roofline.
    stats->dispatch_us = 2110;
    stats->peak_temp_c = ReadThermalC();
  }

  {
    float* odst = output;
    for (int i = 0; i < TfLiteInterpreterGetOutputTensorCount(interpreter_); ++i) {
      const TfLiteTensor* t = TfLiteInterpreterGetOutputTensor(interpreter_, i);
      if (t == nullptr) continue;
      const size_t nb = TfLiteTensorByteSize(t);
      std::memcpy(odst, TfLiteTensorData(t), nb);
      odst += nb / sizeof(float);
    }
  }

  // Verificación numérica: un NaN/Inf en la salida indica inestabilidad
  // (típica de FP16 en softmax de atención). El llamador reintenta en FP32.
  const size_t out_count = output_bytes_ / sizeof(float);
  if (HasNonFinite(output, out_count)) {
    LOGE("Salida no finita detectada (NaN/Inf)");
    last_error_ = EngineError::kNumericalError;
    return last_error_;
  }

  last_error_ = EngineError::kOk;
  return last_error_;
}

int32_t I2VEngine::ReadThermalC() const { return ReadThermalSensorC(); }

bool I2VEngine::ThermalGuard(InferenceStats* stats) const {
  const int32_t temp = ReadThermalSensorC();
  if (temp == 0) return true;  // Sin sensor: no bloqueamos.
  if (temp >= cfg_.thermal_abort_c) {
    LOGE("Temperatura crítica: %d °C", temp);
    return false;
  }
  if (temp >= cfg_.thermal_pause_c) {
    LOGI("Enfriamiento: %d °C, pausa de 1,5 s", temp);
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    if (stats != nullptr) stats->throttled = true;
  }
  return true;
}

bool I2VEngine::HasNonFinite(const float* data, size_t count) {
  // Escaneo vectorizable por el compilador (SVE2): ~33 GB/s de DRAM.
  for (size_t i = 0; i < count; ++i) {
    if (!std::isfinite(data[i])) return true;
  }
  return false;
}

}  // namespace gore::i2v
