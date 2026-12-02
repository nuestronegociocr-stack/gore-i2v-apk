package com.gore.i2v

import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.util.Log
import android.content.pm.ServiceInfo
import android.graphics.BitmapFactory
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import org.json.JSONObject
import java.io.File

/**
 * Servicio en primer plano que ejecuta la descarga de modelos y la
 * generación de videos FUERA del ciclo de vida de la actividad.
 *
 * - Notificación persistente ("Descargando modelos… 45%") → Android no
 *   mata el proceso aunque se apague la pantalla o se salga de la app.
 * - PARTIAL_WAKE_LOCK → el CPU/red siguen activos con pantalla apagada.
 * - Los resultados se publican en [WorkBus] para la UI.
 */
class WorkService : Service() {

    private var wakeLock: PowerManager.WakeLock? = null
    private var lastNotifyMs = 0L

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.getStringExtra("job")) {
            "download" -> startDownload()
            "generate" -> startGenerate()
        }
        return START_NOT_STICKY
    }

    // ------------------------------------------------- Notificación + FGS

    private fun promote(text: String) {
        val channelId = "gore_i2v_work"
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            nm.createNotificationChannel(
                NotificationChannel(channelId, "Gore I2V — trabajo", NotificationManager.IMPORTANCE_LOW)
            )
        }
        val notification = NotificationCompat.Builder(this, channelId)
            .setSmallIcon(android.R.drawable.stat_sys_download)
            .setContentTitle("Gore I2V")
            .setContentText(text)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setProgress(100, 0, true)
            .build()
        ServiceCompat.startForeground(
            this, 42, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
        )
    }

    private fun updateNotification(text: String, pct: Int) {
        val now = System.currentTimeMillis()
        if (now - lastNotifyMs < 800) return   // no saturar la barra de estado
        lastNotifyMs = now
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        val notification = NotificationCompat.Builder(this, "gore_i2v_work")
            .setSmallIcon(android.R.drawable.stat_sys_download)
            .setContentTitle("Gore I2V")
            .setContentText(text)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setProgress(100, pct.coerceIn(0, 100), pct < 0)
            .build()
        nm.notify(42, notification)
    }

    private fun acquireWakeLock() {
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "gorei2v:work").apply {
            setReferenceCounted(false)
            acquire(45 * 60 * 1000L)   // tope de seguridad: 45 min
        }
    }

    override fun onDestroy() {
        wakeLock?.let { if (it.isHeld) it.release() }
        super.onDestroy()
    }

    // ------------------------------------------------------------ Trabajos

    private fun startDownload() {
        if (WorkBus.running) return
        WorkBus.running = true
        WorkBus.phase = "download"
        promote("Descargando modelos…")
        acquireWakeLock()
        Thread {
            try {
                val mm = ModelManager(applicationContext)
                val report = mm.downloadAll(
                    onLog = { msg -> WorkBus.log(msg) },
                    onProgress = { p ->
                        WorkBus.downloadProgress(p)
                        val pct =
                            if (p.globalBytesTotal > 0) (p.globalBytesRead * 100 / p.globalBytesTotal).toInt()
                            else -1
                        updateNotification(
                            "Descargando ${p.fileName} — " +
                                "%.2f / %.2f GB".format(p.globalBytesRead / 1e9, p.globalBytesTotal / 1e9),
                            pct,
                        )
                    },
                )
                WorkBus.downloadDone(report)
            } catch (t: Throwable) {
                WorkBus.log("Error de descarga: ${t.message ?: t.javaClass.simpleName}")
                WorkBus.downloadDone(
                    ModelManager.DownloadReport(emptyList(), listOf("error"), emptyList())
                )
            } finally {
                WorkBus.running = false
                WorkBus.phase = ""
                ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
                stopSelf()
            }
        }.start()
    }

    private fun startGenerate() {
        if (WorkBus.running) return
        WorkBus.running = true
        WorkBus.phase = "generate"
        promote("Generando video…")
        acquireWakeLock()
        Thread {
            try {
                val input = File(filesDir, "pending_input.png")
                val bmp = BitmapFactory.decodeFile(input.absolutePath)
                    ?: throw IllegalStateException("No se encontró la imagen de entrada")
                val mm = ModelManager(applicationContext)
                // Latido cada 30 s: si la app muere en silencio (lmkd/OOM), el
                // último latido muestra la trayectoria de RAM y la etapa exacta.
                val currentStage = java.util.concurrent.atomic.AtomicReference("inicio")
                val hb = Thread {
                    try {
                        while (true) {
                            Thread.sleep(20_000)
                            try {
                                val rep = TelemetryReporter.get(applicationContext)
                                val o = JSONObject()
                                o.put("event_type", "gen_heartbeat")
                                val d = JSONObject()
                                d.put("stage", currentStage.get())
                                d.put("ram_avail_mb", readMemAvailableMb())
                                o.put("nnapi", d)
                                rep.report(o)
                            } catch (t: Throwable) {
                                Log.w("GoreI2V", "heartbeat falló (se reintenta)", t)
                            }
                        }
                    } catch (_: InterruptedException) { }
                }
                hb.isDaemon = true
                hb.start()
                try {
                    val pipeline = Pipeline(
                        mm.modelsDir,
                        onProgress = { stage, frac ->
                            currentStage.set(stage)
                            WorkBus.genProgress(stage, frac)
                            updateNotification("Generando: $stage — ${(frac * 100).toInt()}%", (frac * 100).toInt())
                        },
                        onStage = { st -> WorkBus.genStage(st) },
                    )
                    val result = pipeline.generate(bmp)
                    WorkBus.genDone(result)
                } finally {
                    hb.interrupt()
                }
            } catch (t: Throwable) {
                WorkBus.genError(t.message ?: t.javaClass.simpleName)
            } finally {
                WorkBus.running = false
                WorkBus.phase = ""
                ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
                stopSelf()
            }
        }.start()
    }

    private fun readMemAvailableMb(): Long {
        return try {
            val kb = File("/proc/meminfo").readLines()
                .firstOrNull { it.startsWith("MemAvailable") }
                ?.filter { it.isDigit() }?.toLongOrNull() ?: return -1
            kb / 1024  // MemAvailable viene en kB
        } catch (t: Throwable) { -1 }
    }

    companion object {
        fun start(context: Context, job: String) {
            val intent = Intent(context, WorkService::class.java).putExtra("job", job)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                context.startForegroundService(intent)
            } else {
                context.startService(intent)
            }
        }
    }
}
