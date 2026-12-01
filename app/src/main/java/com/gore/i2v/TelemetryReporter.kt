package com.gore.i2v

import android.content.Context
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.os.Handler
import android.os.Looper
import android.util.Log
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger

/**
 * Telemetría en tiempo real de Gore I2V → Supabase (PostgREST).
 *
 * Flujo:
 *  1. Cada generación (y el arranque de la app) produce un JSONObject con
 *     las columnas de la tabla public.telemetry + un bloque "nnapi" (jsonb)
 *     con el snapshot completo del dispositivo (DeviceInfo).
 *  2. El evento se encola en disco (telemetry_queue.jsonl): si no hay red,
 *     no se pierde — se reintenta con backoff exponencial y al recuperar
 *     conectividad (NetworkCallback).
 *  3. El POST va a {SUPABASE_URL}/rest/v1/telemetry con la anon key.
 *     La tabla ya tiene RLS con INSERT para anon.
 *
 * Todo es opt-in: sin el switch activado y sin URL+key, no se envía nada.
 * El dashboard (Vercel), la hoja de Sheets y los reportes Gmail leen de la
 * misma tabla — la app es la única fuente en tiempo real.
 */
class TelemetryReporter private constructor(private val appContext: Context) {

    private val tag = "GoreI2V"
    private val queueFile = File(appContext.filesDir, "telemetry_queue.jsonl")
    private val executor = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())
    private val failures = AtomicInteger(0)
    private val lock = Any()

    @Volatile var lastUploadAt: Long = 0L
        private set
    @Volatile var lastError: String? = null
        private set

    init {
        // Reintento automático al recuperar conectividad.
        try {
            val cm = appContext.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
            cm.registerDefaultNetworkCallback(object : ConnectivityManager.NetworkCallback() {
                override fun onAvailable(network: Network) {
                    executor.execute { flush() }
                }
            })
        } catch (e: Exception) {
            Log.w(tag, "Telemetría: sin NetworkCallback (${e.message})")
        }
    }

    /** Encola un evento y dispara el envío (no bloquea al llamador). */
    fun report(payload: JSONObject) {
        if (!TelemetryConfig.isEnabled(appContext)) return
        if (!TelemetryConfig.isConfigured(appContext)) {
            Log.w(tag, "Telemetría: falta URL/anon key — evento descartado")
            return
        }
        executor.execute {
            enqueue(payload.toString())
            flush()
        }
    }

    /** Construye el payload de una generación completada. */
    fun generationEvent(result: Pipeline.Result, frames: Int, fps: Int): JSONObject {
        val device = DeviceInfo.collect(appContext)
        val nnapi = JSONObject()
        nnapi.put("invoke_us_total", result.invokeUsTotal)
        nnapi.put("peak_temp_c", result.peakTempC)
        nnapi.put("used_fallback", result.usedFallback)
        nnapi.put("thermal_status", device.optInt("thermal_status", -1))
        nnapi.put("ram_avail_mb", device.optLong("ram_avail_mb", -1))
        nnapi.put("ram_total_mb", device.optLong("ram_total_mb", -1))
        nnapi.put("battery_pct", device.optInt("battery_pct", -1))
        nnapi.put("battery_charging", device.optBoolean("battery_charging", false))
        nnapi.put("network", device.optString("network", "unknown"))
        nnapi.put("sdk_int", device.optInt("sdk_int", -1))
        nnapi.put("cpu_cores", device.optInt("cpu_cores", -1))
        nnapi.put("timestamp_utc", device.optString("timestamp_utc", ""))

        val payload = JSONObject()
        payload.put("device", deviceLabel(device))
        payload.put("soc", "${device.optString("soc_manufacturer")} ${device.optString("soc_model")}")
        payload.put("dram_gbs", JSONObject.NULL)
        payload.put("nnapi", nnapi)
        payload.put("event_type", "generation")
        payload.put("app_version", BuildConfig.VERSION_NAME)
        payload.put("backend", result.backend.name)
        payload.put("total_ms", result.totalMs)
        payload.put("peak_rss_mb", result.peakRssMb)
        payload.put("throttled", result.throttled)
        payload.put("frames", frames)
        payload.put("fps", fps)
        return payload
    }

    /** Payload de arranque (solo dispositivo, sin generación). */
    fun appStartEvent(): JSONObject {
        val device = DeviceInfo.collect(appContext)
        val payload = JSONObject()
        payload.put("device", deviceLabel(device))
        payload.put("soc", "${device.optString("soc_manufacturer")} ${device.optString("soc_model")}")
        payload.put("dram_gbs", JSONObject.NULL)
        payload.put("nnapi", device)
        payload.put("event_type", "app_start")
        payload.put("app_version", BuildConfig.VERSION_NAME)
        return payload
    }

    private fun deviceLabel(device: JSONObject): String =
        "${device.optString("manufacturer")} ${device.optString("model")} (${device.optString("device")})"

    // --- Cola en disco ---

    private fun enqueue(line: String) {
        synchronized(lock) {
            queueFile.appendText(line + "\n")
            trimQueueLocked()
        }
    }

    private fun trimQueueLocked() {
        val lines = queueFile.readLines().filter { it.isNotBlank() }
        if (lines.size > MAX_QUEUE) {
            queueFile.writeText(lines.takeLast(MAX_QUEUE).joinToString("\n") + "\n")
        }
    }

    fun queueSize(): Int = synchronized(lock) {
        if (!queueFile.exists()) 0 else queueFile.readLines().count { it.isNotBlank() }
    }

    // --- Envío ---

    private fun flush() {
        if (!TelemetryConfig.isEnabled(appContext)) return
        if (!TelemetryConfig.isConfigured(appContext)) return
        if (!isOnline()) {
            scheduleRetry()
            return
        }

        val lines = synchronized(lock) {
            if (!queueFile.exists()) emptyList()
            else queueFile.readLines().filter { it.isNotBlank() }
        }
        if (lines.isEmpty()) return

        var failedAt = lines.size
        for ((i, line) in lines.withIndex()) {
            if (!post(line)) {
                failedAt = i
                break
            }
        }
        val sentCount = failedAt
        val remaining = lines.drop(failedAt)
        synchronized(lock) {
            queueFile.writeText(if (remaining.isEmpty()) "" else remaining.joinToString("\n") + "\n")
        }
        if (sentCount > 0) {
            lastUploadAt = System.currentTimeMillis()
            lastError = null
            failures.set(0)
            Log.i(tag, "Telemetría: $sentCount evento(s) subidos a Supabase")
        }
        if (remaining.isNotEmpty()) scheduleRetry()
    }

    private fun post(jsonLine: String): Boolean {
        val url = TelemetryConfig.url(appContext)
        val key = TelemetryConfig.anonKey(appContext)
        var conn: HttpURLConnection? = null
        return try {
            conn = (URL("$url/rest/v1/telemetry") as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 10_000
                readTimeout = 15_000
                setRequestProperty("Content-Type", "application/json")
                setRequestProperty("apikey", key)
                setRequestProperty("Authorization", "Bearer $key")
                setRequestProperty("Prefer", "return=minimal")
                doOutput = true
            }
            conn.outputStream.use { it.write(jsonLine.toByteArray(Charsets.UTF_8)) }
            val code = conn.responseCode
            if (code in 200..299) {
                true
            } else {
                lastError = "HTTP $code"
                Log.w(tag, "Telemetría: POST rechazado ($code)")
                false
            }
        } catch (e: Exception) {
            lastError = e.message
            Log.w(tag, "Telemetría: fallo de red (${e.message})")
            false
        } finally {
            conn?.disconnect()
        }
    }

    private fun isOnline(): Boolean {
        val cm = appContext.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
        val caps = cm.getNetworkCapabilities(cm.activeNetwork) ?: return false
        return caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) &&
            caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED)
    }

    private fun scheduleRetry() {
        val n = failures.incrementAndGet()
        val delay = minOf(30_000L * (1L shl minOf(n, 4)), 300_000L)
        mainHandler.postDelayed({ executor.execute { flush() } }, delay)
    }

    companion object {
        private const val MAX_QUEUE = 500

        @Volatile private var instance: TelemetryReporter? = null

        fun get(context: Context): TelemetryReporter {
            return instance ?: synchronized(this) {
                instance ?: TelemetryReporter(context.applicationContext).also { instance = it }
            }
        }
    }
}
