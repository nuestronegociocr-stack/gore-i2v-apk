// jni_bridge.cpp — Puente JNI entre Kotlin (com.gore.i2v.I2VEngine) y el
// motor nativo. Solo traduce tipos; toda la lógica vive en i2v_engine.cpp y
// tensor_pool.cpp. Nunca se propagan excepciones C++ a través de JNI: los
// errores se devuelven como códigos enteros (EngineError).

#include <jni.h>

#include <android/log.h>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <signal.h>
#include <string.h>
#include <unistd.h>

#include <unordered_map>

#include "i2v_engine.h"
#include "tensor_pool.h"

#define LOG_TAG "GoreI2V"
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)

namespace {

// Handle opaco guardado en el campo `nativeHandle` de la clase Kotlin.
struct NativeHandle {
  gore::i2v::I2VEngine engine;
  gore::i2v::TensorPool input_pool;
  gore::i2v::TensorPool output_pool;
  explicit NativeHandle(const gore::i2v::EngineConfig& cfg) : engine(cfg) {}
};

// Handles = IDs pequeños y positivos en una tabla. NUNCA se pasa un puntero
// como jlong: en dispositivos con punteros etiquetados (PR_TAGGED_ADDR_ENABLE
// + PAC/MTE, como este Xiaomi MT6899) el byte alto del puntero lleva una
// etiqueta de seguridad y el valor se lee NEGATIVO como jlong — Kotlin
// rechazaba el handle aunque el motor hubiera cargado el modelo perfecto.
std::mutex g_handles_mutex;
std::unordered_map<jlong, std::unique_ptr<NativeHandle>> g_handles;
jlong g_next_id = 1;

jlong ToHandle(std::unique_ptr<NativeHandle> h) {
  std::lock_guard<std::mutex> lock(g_handles_mutex);
  const jlong id = g_next_id++;
  g_handles.emplace(id, std::move(h));
  return id;
}

NativeHandle* FromHandle(jlong id) {
  std::lock_guard<std::mutex> lock(g_handles_mutex);
  auto it = g_handles.find(id);
  return it == g_handles.end() ? nullptr : it->second.get();
}

void ReleaseHandle(jlong id) {
  std::lock_guard<std::mutex> lock(g_handles_mutex);
  g_handles.erase(id);
}

// Detalle legible del último fallo de nativeCreate (lo consume Kotlin vía
// nativeLastError para el toast + la telemetría).
char g_detail[512] = "";

// --- Manejador de crash nativo -------------------------------------------
// Un SIGSEGV/SIGABRT nativo mata la app sin dejar evento de telemetría. El
// handler escribe la evidencia con syscalls de solo-lectura/escritura y
// termina; al siguiente arranque, Kotlin lo lee y lo sube como evento
// 'native_crash'. Así ningún crash futuro vuelve a ser silencioso.
char g_crash_path[512] = "";
char g_crash_stage[128] = "";

void CrashHandler(int sig, siginfo_t* info, void* /*uctx*/) {
  char buf[640];
  int n = snprintf(buf, sizeof(buf),
                   "sig=%d si_code=%d si_addr=%p stage=%s detail=%s",
                   sig, info != nullptr ? info->si_code : 0,
                   info != nullptr ? info->si_addr : nullptr,
                   g_crash_stage, g_detail);
  if (n > 0 && g_crash_path[0] != '\0') {
    int fd = open(g_crash_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd >= 0) {
      ssize_t ignored = write(fd, buf, static_cast<size_t>(n));
      (void)ignored;
      close(fd);
    }
  }
  _exit(128 + sig);
}

}  // namespace

extern "C" {

// long nativeCreate(String modelPath, int backend, int threads, boolean fp16,
//                   boolean allowXnnpack)
// Códigos: >0 = handle OK; -1 = E/S/formato; -2 = AllocateTensors/pools;
//          -4 = jstring/UTF nulo (diagnóstico).
JNIEXPORT jlong JNICALL
Java_com_gore_i2v_I2VEngine_nativeCreate(JNIEnv* env, jobject thiz,
                                         jstring model_path, jint backend,
                                         jint threads, jboolean allow_fp16,
                                         jboolean allow_xnnpack) {
  g_detail[0] = '\0';
  if (model_path == nullptr) {
    snprintf(g_detail, sizeof(g_detail), "model_path jstring es NULL");
    LOGE("%s", g_detail);
    return -4;
  }
  const char* path = env->GetStringUTFChars(model_path, nullptr);
  if (path == nullptr) {
    snprintf(g_detail, sizeof(g_detail), "GetStringUTFChars devolvio NULL");
    LOGE("%s", g_detail);
    return -4;
  }

  gore::i2v::EngineConfig cfg;
  cfg.model_path = path;
  cfg.backend = (backend == 0) ? gore::i2v::Backend::kNeuronNnapi
                               : gore::i2v::Backend::kCpuXnnpack;
  cfg.num_threads = threads;
  cfg.allow_fp16 = (allow_fp16 == JNI_TRUE);
  cfg.allow_xnnpack = (allow_xnnpack == JNI_TRUE);

  snprintf(g_detail, sizeof(g_detail), "path=%s", path);
  env->ReleaseStringUTFChars(model_path, path);

  auto* handle = new NativeHandle(cfg);
  const auto err = handle->engine.Load();
  if (err != gore::i2v::EngineError::kOk) {
    snprintf(g_detail, sizeof(g_detail), "Load err=%d: %s",
             static_cast<int>(err), handle->engine.LastDetail().c_str());
    LOGE("%s", g_detail);
    delete handle;
    // Códigos negativos para diagnóstico desde Kotlin:
    //   -1 = error de E/S o formato del .tflite
    //   -2 = AllocateTensors falló (op no soportada / sin memoria)
    return (err == gore::i2v::EngineError::kModelIoError) ? -1 : -2;
  }
  // Pools dimensionados según el grafo: 2 buffers de E/S (ping-pong entre
  // pasos de difusión), reutilizados en los 16 frames.
  if (!handle->input_pool.Init(handle->engine.InputBytes(), 2) ||
      !handle->output_pool.Init(handle->engine.OutputBytes(), 2)) {
    snprintf(g_detail, sizeof(g_detail), "TensorPool.Init falló (in=%zu out=%zu)",
             handle->engine.InputBytes(), handle->engine.OutputBytes());
    LOGE("%s", g_detail);
    delete handle;
    return -2;
  }
  return ToHandle(std::unique_ptr<NativeHandle>(handle));
}

// String nativeLastError() — detalle del último fallo de nativeCreate.
JNIEXPORT jstring JNICALL
Java_com_gore_i2v_I2VEngine_nativeLastError(JNIEnv* env, jobject /*thiz*/) {
  return env->NewStringUTF(g_detail);
}

// void nativeInstallCrashLog(String path) — instala el handler de crash.
JNIEXPORT void JNICALL Java_com_gore_i2v_I2VEngine_nativeInstallCrashLog(
    JNIEnv* env, jobject, jstring path) {
  const char* p = env->GetStringUTFChars(path, nullptr);
  if (p == nullptr) return;
  snprintf(g_crash_path, sizeof(g_crash_path), "%s", p);
  env->ReleaseStringUTFChars(path, p);
  struct sigaction sa;
  memset(&sa, 0, sizeof(sa));
  sa.sa_sigaction = CrashHandler;
  sa.sa_flags = SA_SIGINFO;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGSEGV, &sa, nullptr);
  sigaction(SIGABRT, &sa, nullptr);
  sigaction(SIGBUS, &sa, nullptr);
  sigaction(SIGFPE, &sa, nullptr);
  sigaction(SIGILL, &sa, nullptr);
  LOGI("Crash handler instalado en %s", g_crash_path);
}

// void nativeSetCrashStage(String stage) — etapa actual para el reporte.
JNIEXPORT void JNICALL Java_com_gore_i2v_I2VEngine_nativeSetCrashStage(
    JNIEnv* env, jobject, jstring s) {
  const char* p = env->GetStringUTFChars(s, nullptr);
  if (p == nullptr) return;
  snprintf(g_crash_stage, sizeof(g_crash_stage), "%s", p);
  env->ReleaseStringUTFChars(s, p);
}

// String nativeTakeLastCrash() — lee y borra el log del último crash ("" si no hay).
JNIEXPORT jstring JNICALL Java_com_gore_i2v_I2VEngine_nativeTakeLastCrash(
    JNIEnv* env, jobject) {
  if (g_crash_path[0] == '\0') return env->NewStringUTF("");
  int fd = open(g_crash_path, O_RDONLY);
  if (fd < 0) return env->NewStringUTF("");
  char buf[640];
  const ssize_t n = read(fd, buf, sizeof(buf) - 1);
  close(fd);
  if (n <= 0) return env->NewStringUTF("");
  buf[n] = '\0';
  unlink(g_crash_path);
  return env->NewStringUTF(buf);
}

// void nativeDestroy(long handle)
JNIEXPORT void JNICALL Java_com_gore_i2v_I2VEngine_nativeDestroy(
    JNIEnv*, jobject, jlong handle) {
  ReleaseHandle(handle);
}

// int[] nativeInputDims(long handle) — dims del primer tensor de entrada
// (para que Kotlin verifique que el modelo coincide con NUM_FRAMES).
JNIEXPORT jintArray JNICALL Java_com_gore_i2v_I2VEngine_nativeInputDims(
    JNIEnv* env, jobject, jlong handle) {
  NativeHandle* h = FromHandle(handle);
  const int kMax = 8;
  jint dims[kMax];
  jint n = 0;
  if (h != nullptr) {
    const TfLiteTensor* t = TfLiteInterpreterGetInputTensor(
        h->engine.interpreter(), 0);
    if (t != nullptr) {
      n = TfLiteTensorNumDims(t);
      if (n > kMax) n = kMax;
      for (jint i = 0; i < n; ++i) {
        dims[i] = static_cast<jint>(TfLiteTensorDim(t, i));
      }
    }
  }
  jintArray out = env->NewIntArray(n);
  if (out != nullptr && n > 0) env->SetIntArrayRegion(out, 0, n, dims);
  return out;
}

// int nativeInvoke(long handle, float[] input, float[] output, long[] stats)
// stats[0]=invoke_us, stats[1]=peak_temp_c, stats[2]=flags(throttled|fallback)
JNIEXPORT jint JNICALL Java_com_gore_i2v_I2VEngine_nativeInvoke(
    JNIEnv* env, jobject, jlong handle, jfloatArray input, jfloatArray output,
    jlongArray stats) {
  NativeHandle* h = FromHandle(handle);
  if (h == nullptr) return static_cast<jint>(gore::i2v::EngineError::kNotLoaded);

  const jsize in_len = env->GetArrayLength(input);
  const jsize out_len = env->GetArrayLength(output);
  if (in_len == 0 || out_len == 0) {
    return static_cast<jint>(gore::i2v::EngineError::kInvokeError);
  }

  // GetPrimitiveArrayCritical: acceso directo al buffer sin copia (el GC no
  // puede mover el array mientras el puntero está en uso).
  jfloat* in_ptr = static_cast<jfloat*>(env->GetPrimitiveArrayCritical(input, nullptr));
  jfloat* out_ptr = static_cast<jfloat*>(env->GetPrimitiveArrayCritical(output, nullptr));
  if (in_ptr == nullptr || out_ptr == nullptr) {
    if (in_ptr != nullptr) env->ReleasePrimitiveArrayCritical(input, in_ptr, 0);
    if (out_ptr != nullptr) env->ReleasePrimitiveArrayCritical(output, out_ptr, 0);
    return static_cast<jint>(gore::i2v::EngineError::kInvokeError);
  }

  gore::i2v::InferenceStats st;
  const auto err = h->engine.Invoke(in_ptr, out_ptr, &st);

  env->ReleasePrimitiveArrayCritical(input, in_ptr, 0);
  env->ReleasePrimitiveArrayCritical(output, out_ptr, 0);

  if (stats != nullptr && env->GetArrayLength(stats) >= 3) {
    jlong values[3] = {st.invoke_us, st.peak_temp_c,
                       (st.throttled ? 1 : 0) | (st.used_fallback ? 2 : 0)};
    env->SetLongArrayRegion(stats, 0, 3, values);
  }
  return static_cast<jint>(err);
}

// int nativeBackend(long handle) — 0 = NPU(NNAPI), 1 = CPU(XNNPACK)
JNIEXPORT jint JNICALL Java_com_gore_i2v_I2VEngine_nativeBackend(
    JNIEnv*, jobject, jlong handle) {
  NativeHandle* h = FromHandle(handle);
  if (h == nullptr) return 1;
  return (h->engine.ActiveBackend() == gore::i2v::Backend::kNeuronNnapi) ? 0
                                                                           : 1;
}

// Registro explícito de los métodos nativos en JNI_OnLoad.
//
// POR QUÉ: cada `external fun` de Kotlin pertenece a UNA clase concreta y
// la JVM lo resuelve por nombre+firma EN ESA CLASE:
//   · `nativeCreate`/`nativeDestroy` → `companion object` → I2VEngine$Companion
//   · `nativeInvoke`/`nativeBackend` → métodos de instancia de I2VEngine
// Registrados en la clase equivocada, ART lanza NoSuchMethodError y — en
// builds debuggable — aborta el proceso (SIGABRT) al primer uso.
// RegisterNatives ancla las funciones por puntero y elimina además el
// mangling de nombres (`I2VEngine_00024Companion_...`).
static const JNINativeMethod kCompanionMethods[] = {
    {"nativeCreate", "(Ljava/lang/String;IIZZ)J",
     reinterpret_cast<void*>(Java_com_gore_i2v_I2VEngine_nativeCreate)},
    {"nativeDestroy", "(J)V",
     reinterpret_cast<void*>(Java_com_gore_i2v_I2VEngine_nativeDestroy)},
    {"nativeLastError", "()Ljava/lang/String;",
     reinterpret_cast<void*>(Java_com_gore_i2v_I2VEngine_nativeLastError)},
    {"nativeInstallCrashLog", "(Ljava/lang/String;)V",
     reinterpret_cast<void*>(Java_com_gore_i2v_I2VEngine_nativeInstallCrashLog)},
    {"nativeSetCrashStage", "(Ljava/lang/String;)V",
     reinterpret_cast<void*>(Java_com_gore_i2v_I2VEngine_nativeSetCrashStage)},
    {"nativeTakeLastCrash", "()Ljava/lang/String;",
     reinterpret_cast<void*>(Java_com_gore_i2v_I2VEngine_nativeTakeLastCrash)},
};

static const JNINativeMethod kInstanceMethods[] = {
    {"nativeInvoke", "(J[F[F[J)I",
     reinterpret_cast<void*>(Java_com_gore_i2v_I2VEngine_nativeInvoke)},
    {"nativeBackend", "(J)I",
     reinterpret_cast<void*>(Java_com_gore_i2v_I2VEngine_nativeBackend)},
    {"nativeInputDims", "(J)[I",
     reinterpret_cast<void*>(Java_com_gore_i2v_I2VEngine_nativeInputDims)},
};

}  // extern "C"

// Fuera de extern "C" para que JNI_OnLoad lleve el nombre C correcto igualmente
// (las funciones JNIEXPORT de arriba siguen en extern "C").
extern "C" JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void* /*reserved*/) {
  JNIEnv* env = nullptr;
  if (vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) != JNI_OK) {
    return JNI_ERR;
  }
  struct Registration {
    const char* class_name;
    const JNINativeMethod* methods;
    jint method_count;
  };
  static const Registration kRegistrations[] = {
      {"com/gore/i2v/I2VEngine$Companion", kCompanionMethods,
       static_cast<jint>(sizeof(kCompanionMethods) /
                         sizeof(kCompanionMethods[0]))},
      {"com/gore/i2v/I2VEngine", kInstanceMethods,
       static_cast<jint>(sizeof(kInstanceMethods) /
                         sizeof(kInstanceMethods[0]))},
  };
  for (const Registration& r : kRegistrations) {
    jclass cls = env->FindClass(r.class_name);
    if (cls == nullptr) {
    return JNI_ERR;
    }
    if (env->RegisterNatives(cls, r.methods, r.method_count) != JNI_OK) {
      return JNI_ERR;
    }
  }
  return JNI_VERSION_1_6;
}
