package com.gore.i2v

import android.os.Handler
import android.os.Looper

/**
 * Bus de estado del trabajo en segundo plano (descarga / generación).
 *
 * El [WorkService] publica eventos aquí; la [MainActivity] se registra como
 * listener para pintar la UI. Si la actividad se destruye (rotación, salir
 * de la app) el trabajo sigue y al volver se re-encancha: nada se pierde.
 */
object WorkBus {

    interface Listener {
        fun onLog(msg: String)
        fun onDownloadProgress(p: ModelManager.DownloadProgress)
        fun onDownloadDone(report: ModelManager.DownloadReport)
        fun onGenProgress(stage: String, frac: Float)
        fun onGenStage(st: Pipeline.StageStat)
        fun onGenDone(result: Pipeline.Result)
        fun onGenError(message: String)
    }

    private val main = Handler(Looper.getMainLooper())

    /** Estado global (sobrevive a la actividad). */
    @Volatile var running: Boolean = false
    @Volatile var phase: String = ""          // "download" | "generate" | ""
    @Volatile var lastGenResult: Pipeline.Result? = null
    @Volatile var lastGenError: String? = null

    @Volatile var listener: Listener? = null

    fun log(msg: String) = main.post { listener?.onLog(msg) }

    fun downloadProgress(p: ModelManager.DownloadProgress) =
        main.post { listener?.onDownloadProgress(p) }

    fun downloadDone(r: ModelManager.DownloadReport) =
        main.post { listener?.onDownloadDone(r) }

    fun genProgress(stage: String, frac: Float) =
        main.post { listener?.onGenProgress(stage, frac) }

    fun genStage(st: Pipeline.StageStat) =
        main.post { listener?.onGenStage(st) }

    fun genDone(res: Pipeline.Result) {
        lastGenResult = res
        main.post { listener?.onGenDone(res) }
    }

    fun genError(msg: String) {
        lastGenError = msg
        main.post { listener?.onGenError(msg) }
    }
}
