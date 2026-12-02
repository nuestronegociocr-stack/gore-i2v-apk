// jni_bridge.cpp — Puente JNI entre Kotlin (com.gore.i2v.I2VEngine) y el
// motor nativo. Solo traduce tipos; toda la lógica vive en i2v_engine.cpp y
// tensor_pool.cpp. Nunca se propagan excepciones C++ a través de JNI: los
// errores se devuelven como códigos enteros (EngineError).

#include <jni.h>

#include <memory>

#include "i2v_engine.h"
#include "tensor_pool.h"

namespace {

// Handle opaco guardado en el campo `nativeHandle` de la clase Kotlin.
struct NativeHandle {
  gore::i2v::I2VEngine engine;
  gore::i2v::TensorPool input_pool;
  gore::i2v::TensorPool output_pool;
  explicit NativeHandle(const gore::i2v::EngineConfig& cfg) : engine(cfg) {}
};

jlong ToHandle(NativeHandle* h) {
  return reinterpret_cast<jlong>(h);
}

NativeHandle* FromHandle(jlong h) {
  return reinterpret_cast<NativeHandle*>(h);
}

}  // namespace

extern "C" {

// long nativeCreate(String modelPath, int backend, int threads, boolean fp16)
JNIEXPORT jlong JNICALL
Java_com_gore_i2v_I2VEngine_nativeCreate(JNIEnv* env, jobject thiz,
                                         jstring model_path, jint backend,
                                         jint threads, jboolean allow_fp16) {
  const char* path = env->GetStringUTFChars(model_path, nullptr);
  if (path == nullptr) return 0;

  gore::i2v::EngineConfig cfg;
  cfg.model_path = path;
  cfg.backend = (backend == 0) ? gore::i2v::Backend::kNeuronNnapi
                               : gore::i2v::Backend::kCpuXnnpack;
  cfg.num_threads = threads;
  cfg.allow_fp16 = (allow_fp16 == JNI_TRUE);

  env->ReleaseStringUTFChars(model_path, path);

  auto* handle = new NativeHandle(cfg);
  const auto err = handle->engine.Load();
  if (err != gore::i2v::EngineError::kOk) {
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
    delete handle;
    return -2;
  }
  return ToHandle(handle);
}

// void nativeDestroy(long handle)
JNIEXPORT void JNICALL Java_com_gore_i2v_I2VEngine_nativeDestroy(
    JNIEnv*, jobject, jlong handle) {
  delete FromHandle(handle);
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
    {"nativeCreate", "(Ljava/lang/String;IIZ)J",
     reinterpret_cast<void*>(Java_com_gore_i2v_I2VEngine_nativeCreate)},
    {"nativeDestroy", "(J)V",
     reinterpret_cast<void*>(Java_com_gore_i2v_I2VEngine_nativeDestroy)},
};

static const JNINativeMethod kInstanceMethods[] = {
    {"nativeInvoke", "(J[F[F[J)I",
     reinterpret_cast<void*>(Java_com_gore_i2v_I2VEngine_nativeInvoke)},
    {"nativeBackend", "(J)I",
     reinterpret_cast<void*>(Java_com_gore_i2v_I2VEngine_nativeBackend)},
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
