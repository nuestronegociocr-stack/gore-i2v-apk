package com.gore.i2v

import android.util.Log

/**
 * Wrapper Kotlin del motor nativo Gore I2V (C++17 + TFLite + delegate NNAPI).
 *
 * En el Xiaomi 15T (MT6899) el backend por defecto es la NPU 880 vía NNAPI
 * (mtk-neuron_shim / NeuroPilot 8.2.6); si el driver rechaza el grafo, el
 * motor degrada automáticamente a XNNPACK CPU. Ver docs/BLUEPRINT.md.
 *
 * Uso:
 *   val engine = I2VEngine.create(modelPath) ?: error("no se pudo cargar")
 *   val stats = engine.invoke(input, output)
 *   engine.close()
 */
class I2VEngine private constructor(private var nativeHandle: Long) : AutoCloseable {

    /** Backend efectivo tras la resolución del delegate. */
    enum class Backend { NPU_NNAPI, CPU_XNNPACK }

    /** Estadísticas de una invocación, para telemetría. */
    data class Stats(
        val invokeUs: Long,
        val peakTempC: Long,
        val throttled: Boolean,
        val usedFallback: Boolean,
    )

    /** Errores tipados del motor (espejo de EngineError en C++). */
    enum class Error(val code: Int) {
        OK(0), MODEL_IO(1), DELEGATE(2), ALLOCATION(3),
        INVOKE(4), NUMERICAL(5), THERMAL_ABORT(6), NOT_LOADED(7),
        UNKNOWN(-1),
    }

    val backend: Backend
        get() = if (nativeBackend(nativeHandle) == 0) Backend.NPU_NNAPI else Backend.CPU_XNNPACK

    /**
     * Ejecuta el grafo una vez. Los arrays se acceden sin copia vía
     * GetPrimitiveArrayCritical en el puente JNI.
     */
    fun invoke(input: FloatArray, output: FloatArray): Result<Stats> {
        check(nativeHandle != 0L) { "Motor descargado" }
        val stats = LongArray(3)
        val code = nativeInvoke(nativeHandle, input, output, stats)
        val err = Error.entries.firstOrNull { it.code == code } ?: Error.UNKNOWN
        if (err != Error.OK) return Result.failure(IllegalStateException("I2V error: $err"))
        return Result.success(
            Stats(
                invokeUs = stats[0],
                peakTempC = stats[1],
                throttled = (stats[2] and 1L) != 0L,
                usedFallback = (stats[2] and 2L) != 0L,
            )
        )
    }

    override fun close() {
        if (nativeHandle != 0L) {
            nativeDestroy(nativeHandle)
            nativeHandle = 0L
        }
    }

    // --- JNI (implementados en native/src/jni_bridge.cpp) ---
    private external fun nativeInvoke(handle: Long, input: FloatArray, output: FloatArray, stats: LongArray): Int
    private external fun nativeBackend(handle: Long): Int
    private external fun nativeInputDims(handle: Long): IntArray

    /** Dimensiones del primer tensor de entrada (vacío si no disponibles). */
    fun inputDims(): IntArray = try { nativeInputDims(nativeHandle) } catch (t: Throwable) { IntArray(0) }

    companion object {
        init {
            System.loadLibrary("gore_i2v")
        }

        /**
         * Crea y carga el motor. Devuelve null si el modelo no se pudo mapear
         * o el grafo no se pudo compilar (el error queda en Logcat, tag GoreI2V).
         */
        /** Último error de carga, en texto legible (para UI + telemetría). */
        @Volatile
        var lastError: String? = null

        fun create(
            modelPath: String,
            backend: Backend = Backend.NPU_NNAPI,
            threads: Int = 4,
            allowFp16: Boolean = false,
            allowXnnpack: Boolean = false,
        ): I2VEngine? {
            // Cualquier Throwable (UnsatisfiedLinkError, error nativo del shim…)
            // se convierte en null: la app NUNCA debe crashear por un modelo.
            val handle = try {
                nativeCreate(
                    modelPath,
                    if (backend == Backend.NPU_NNAPI) 0 else 1,
                    threads,
                    allowFp16,
                    allowXnnpack,
                )
            } catch (t: Throwable) {
                lastError = "JNI: ${t.message ?: t.javaClass.simpleName}"
                Log.e("GoreI2V", "nativeCreate lanzó para $modelPath", t)
                -3L
            }
            val detail = try { nativeLastError() } catch (t: Throwable) { null }
            return when {
                handle > 0L -> {
                    lastError = null
                    I2VEngine(handle)
                }
                handle == -1L -> {
                    lastError = "no se pudo abrir/parsear el .tflite" +
                        (detail?.takeIf { it.isNotBlank() }?.let { " ($it)" } ?: "")
                    null
                }
                handle == -2L -> {
                    lastError = "AllocateTensors/pools falló" +
                        (detail?.takeIf { it.isNotBlank() }?.let { " ($it)" } ?: "")
                    null
                }
                else -> {
                    if (lastError == null) {
                        lastError = "error del motor nativo" +
                            (detail?.takeIf { it.isNotBlank() }?.let { " ($it)" } ?: " (sin detalle)")
                    }
                    null
                }
            }
        }

        private external fun nativeCreate(modelPath: String, backend: Int, threads: Int, allowFp16: Boolean, allowXnnpack: Boolean): Long
        private external fun nativeDestroy(handle: Long)
        private external fun nativeLastError(): String
        private external fun nativeInstallCrashLog(path: String)
        private external fun nativeSetCrashStage(stage: String)
        private external fun nativeTakeLastCrash(): String

        /** Instala el capturador de crashes nativos (llamar al arrancar). */
        fun installCrashLog(path: String) {
            try { nativeInstallCrashLog(path) } catch (t: Throwable) {
                Log.e("GoreI2V", "installCrashLog", t)
            }
        }

        /** Marca la etapa actual: si el código nativo muere, queda en el reporte. */
        fun setCrashStage(stage: String) {
            try { nativeSetCrashStage(stage) } catch (t: Throwable) { /* diagnóstico */ }
        }

        /** Lee y borra el log del último crash nativo ("" si no hay). */
        fun takeLastCrash(): String {
            return try { nativeTakeLastCrash() } catch (t: Throwable) { "" }
        }
    }
}
