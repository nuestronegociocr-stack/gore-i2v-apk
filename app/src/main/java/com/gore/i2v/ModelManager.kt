package com.gore.i2v

import android.content.Context
import android.os.StatFs
import android.util.Log
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

/**
 * Gestor de modelos (descarga + verificación + estado).
 *
 * Fuentes (en orden):
 *  1. Release `models-latest` de GitHub (canonical).
 *  2. Drive (manifiesto v3, respaldo).
 *
 * DESCARGAS REANUDABLES: si el proceso se interrumpe (pantalla apagada,
 * app cerrada, batería), la siguiente pasada continúa donde quedó usando
 * peticiones HTTP Range — nada se vuelve a bajar desde cero.
 *
 * El denoiser de 2.3 GB viaja partido (part00 + part01) y se reensambla en
 * el teléfono; el SHA-256 se verifica sobre el archivo YA reensamblado.
 */
class ModelManager(private val context: Context) {

    val modelsDir: File = File(context.filesDir, "models").apply { mkdirs() }

    private val required = listOf(
        "vae_encoder.tflite",
        "denoiser_2step.tflite",
        "vae_decoder.tflite",
    )

    /** Tamaños mínimos aceptables (bytes) — un stub de prueba no pasa. */
    private val minBytes = mapOf(
        "vae_encoder.tflite" to 30_000_000L,
        "denoiser_2step.tflite" to 2_000_000_000L,
        "vae_decoder.tflite" to 45_000_000L,
    )

    data class Status(
        val ready: Boolean,
        val missing: List<String>,
        val totalGb: Double,
        val freeGb: Long,
        val backendLabel: String,
        val summary: String,
    )

    data class DownloadReport(
        val ok: List<String>,
        val failed: List<String>,
        val skipped: List<String>,
        val cancelled: Boolean = false,
    )

    /** Progreso rico de descarga (para la UI). */
    data class DownloadProgress(
        val fileName: String,
        val fileIndex: Int,          // 0-based dentro de la lista a descargar
        val fileCount: Int,
        val fileBytesRead: Long,
        val fileBytesTotal: Long,    // 0 = desconocido
        val bytesPerSec: Long,       // velocidad suavizada
        val globalBytesRead: Long,
        val globalBytesTotal: Long,  // 0 = desconocido
    )

    @Volatile
    var cancelRequested = false

    fun status(): Status {
        val missing = required.filter { f ->
            val file = File(modelsDir, f)
            !file.exists() || file.length() < (minBytes[f] ?: 1L)
        }
        val totalBytes = required.sumOf { f ->
            val file = File(modelsDir, f)
            if (file.exists()) file.length() else 0L
        }
        val freeGb = freeStorageGb()
        val ready = missing.isEmpty() && freeGb >= 2
        val summary = if (ready) {
            "Modelos listos (%.1f GB)".format(totalBytes / 1e9)
        } else if (missing.isEmpty()) {
            "Poco espacio libre ($freeGb GB) — necesitas ≥ 2 GB"
        } else {
            "Modelos NO instalados (${missing.size} faltantes) — pulsa «Descargar modelos»"
        }
        return Status(
            ready = ready,
            missing = missing,
            totalGb = totalBytes / 1e9,
            freeGb = freeGb,
            backendLabel = "NPU 880 (mtk-neuron_shim) → fallback CPU",
            summary = summary,
        )
    }

    // ---------------------------------------------------------- Descarga

    /**
     * Descarga los modelos desde el manifiesto público y verifica SHA-256.
     * Reanudable: los chunks `.part` y `.chunkN` persisten entre intentos.
     * Llamar desde un hilo de trabajo. Cancelable vía [cancelRequested].
     */
    fun downloadAll(
        onLog: (String) -> Unit,
        onProgress: (DownloadProgress) -> Unit,
    ): DownloadReport {
        val t0 = System.currentTimeMillis()
        cancelRequested = false
        val ok = mutableListOf<String>()
        val failed = mutableListOf<String>()
        val skipped = mutableListOf<String>()
        var totalBytes = 0L

        fun emit(bytes: Long, error: String?) {
            try {
                TelemetryReporter.get(context).downloadEvent(
                    ok = failed.isEmpty(),
                    source = "github-releases",
                    filesOk = ok.size, filesFailed = failed.size, filesSkipped = skipped.size,
                    bytes = bytes, ms = System.currentTimeMillis() - t0, error = error,
                )
            } catch (e: Exception) {
                Log.w("GoreI2V", "Telemetría descarga: ${e.message}")
            }
        }

        val manifestText = try {
            fetchText(MANIFEST_URL)
        } catch (e: Exception) {
            onLog("Manifiesto de GitHub inalcanzable (${e.message}) — probando Drive …")
            try {
                fetchText(MANIFEST_URL_FALLBACK)
            } catch (e2: Exception) {
                onLog("Manifiesto inalcanzable en ambas fuentes: ${e2.message}")
                emit(0, "manifest: ${e2.message}")
                return DownloadReport(ok, listOf("manifest"), skipped)
            }
        }

        val entries = JSONObject(manifestText).getJSONArray("files")
        onLog("Manifiesto: ${entries.length()} entradas")

        // Solo modelos reales: *.tflite y *.tflite.partNN. Docs/scripts se ignoran.
        class Job(val name: String, val entry: JSONObject)
        val jobs = mutableListOf<Job>()
        for (i in 0 until entries.length()) {
            val f = entries.getJSONObject(i)
            val name = f.getString("name")
            val kind = f.optString("kind", "model")
            if (kind != "model") {
                onLog("Omitido (${kind}): ${f.optString("url", name).take(60)}…")
                continue
            }
            if (!name.matches(Regex(""".+\.tflite(\.part\d+)?"""))) {
                onLog("Omitido (no modelo): $name")
                continue
            }
            jobs += Job(name, f)
        }

        // Agrupar partes: "xxx.tflite.partNN" pertenecen al "xxx.tflite" final.
        val finals = LinkedHashMap<String, MutableList<Job>>()
        for (j in jobs) {
            val m = Regex("""(.+\.tflite)\.part(\d+)""").matchEntire(j.name)
            if (m != null) {
                finals.getOrPut(m.groupValues[1]) { mutableListOf() } += j
            } else {
                finals.getOrPut(j.name) { mutableListOf() } += j
            }
        }

        val globalTotal = finals.values.sumOf { parts ->
            parts.sumOf { it.entry.optLong("bytes", 0L) }
        }
        var idx = 0
        val count = finals.size

        for ((finalName, parts) in finals) {
            if (cancelRequested) {
                onLog("Descarga cancelada por el usuario")
                emit(totalBytes, "cancelado")
                return DownloadReport(ok, failed, skipped, cancelled = true)
            }
            idx++
            val target = File(modelsDir, finalName)
            val entry = parts[0].entry
            val expectedSha = entry.optString("sha256", "")
            val expectedBytes = entry.optLong("bytes", 0L)

            // ¿Ya presente y verificado?
            if (target.exists() && expectedSha.isNotEmpty() && sha256(target) == expectedSha) {
                skipped += finalName
                totalBytes += target.length()
                onLog("$finalName: ya presente y verificado")
                continue
            }

            val partSources: List<Pair<String, String>> =
                entry.optJSONArray("parts")?.let { arr ->
                    (0 until arr.length()).map { arr.getString(it) to "" }
                } ?: parts.map { it.entry.optString("url", "") to it.entry.optString("id", "") }

            val tmpFinal = File(modelsDir, "$finalName.part")
            try {
                val speed = SpeedMeter()
                fun progressCb(read: Long, total: Long): Unit {
                    onProgress(
                        DownloadProgress(
                            fileName = finalName,
                            fileIndex = idx - 1,
                            fileCount = count,
                            fileBytesRead = read,
                            fileBytesTotal = if (expectedBytes > 0) expectedBytes else total,
                            bytesPerSec = speed.update(read),
                            globalBytesRead = totalBytes + read,
                            globalBytesTotal = globalTotal,
                        )
                    )
                }

                if (partSources.size == 1) {
                    // Archivo simple: reanudable directo a tmpFinal. Si tmpFinal
                    // ya está completo y verificado, se promueve sin descargar.
                    if (!(tmpFinal.exists() && expectedSha.isNotEmpty() && sha256(tmpFinal) == expectedSha)) {
                        onLog("Descargando $finalName …")
                        val (url, id) = partSources[0]
                        when {
                            url.isNotEmpty() -> downloadUrl(url, tmpFinal, ::progressCb)
                            id.isNotEmpty() -> downloadDrive(id, tmpFinal, ::progressCb)
                            else -> throw IllegalStateException("entrada sin «url» ni «id»")
                        }
                    } else {
                        onLog("$finalName: descarga previa completa — verificando")
                    }
                } else {
                    // Multiparte: cada chunk se reanuda por separado (Range/416)
                    // y solo se borran tras la verificación final.
                    val chunks = partSources.indices.map { File(modelsDir, "$finalName.chunk$it") }
                    for ((pIdx, src) in partSources.withIndex()) {
                        if (cancelRequested) throw java.util.concurrent.CancellationException("cancelado")
                        val chunk = chunks[pIdx]
                        val resumed = chunk.exists() && chunk.length() > 0
                        val partName =
                            "$finalName [parte ${pIdx + 1}/${partSources.size}]" +
                                if (resumed) " — reanudando desde ${chunk.length() / 1024 / 1024} MB" else ""
                        onLog("Descargando $partName …")
                        val cb: (Long, Long) -> Unit = { read, total -> progressCb(read, total) }
                        val (url, id) = src
                        when {
                            url.isNotEmpty() -> downloadUrl(url, chunk, cb)
                            id.isNotEmpty() -> downloadDrive(id, chunk, cb)
                            else -> throw IllegalStateException("entrada sin «url» ni «id»")
                        }
                    }
                    // Reensamblado desde cero (determinista, rápido: solo I/O).
                    tmpFinal.delete()
                    FileOutputStream(tmpFinal).use { out ->
                        for (chunk in chunks) {
                            chunk.inputStream().use { it.copyTo(out, 1024 * 1024) }
                        }
                    }
                }

                // Verificación común: tamaño + SHA-256 del archivo final.
                if (expectedBytes > 0 && tmpFinal.length() != expectedBytes) {
                    tmpFinal.delete()
                    failed += finalName
                    onLog("$finalName: tamaño incorrecto (${tmpFinal.length()} ≠ $expectedBytes) — descartado")
                    continue
                }
                val got = sha256(tmpFinal)
                if (expectedSha.isNotEmpty() && got != expectedSha) {
                    tmpFinal.delete()
                    failed += finalName
                    onLog("$finalName: SHA-256 inválido — descartado")
                    continue
                }
                if (target.exists()) target.delete()
                if (!tmpFinal.renameTo(target)) {
                    tmpFinal.copyTo(target, overwrite = true)
                    tmpFinal.delete()
                }
                // Limpiar chunks solo tras verificación exitosa.
                partSources.indices.forEach { File(modelsDir, "$finalName.chunk$it").delete() }
                ok += finalName
                totalBytes += target.length()
                onLog("$finalName: OK y verificado (${String.format("%.2f", target.length() / 1e9)} GB)")
            } catch (e: java.util.concurrent.CancellationException) {
                onLog("Descarga cancelada (el progreso queda guardado para reanudar)")
                emit(totalBytes, "cancelado")
                return DownloadReport(ok, failed, skipped, cancelled = true)
            } catch (e: Exception) {
                failed += finalName
                onLog("$finalName: ${e.message} (se reanudará en el próximo intento)")
            }
        }
        emit(totalBytes, if (failed.isEmpty()) null else "fallos: ${failed.joinToString(",")}")
        return DownloadReport(ok, failed, skipped)
    }

    /** Velocidad suavizada (bytes/s) con media móvil simple. */
    private class SpeedMeter {
        private var lastT = System.currentTimeMillis()
        private var lastBytes = 0L
        private var bps = 0L
        fun update(bytesTotal: Long): Long {
            val now = System.currentTimeMillis()
            val dt = now - lastT
            if (dt >= 700) {
                val inst = (bytesTotal - lastBytes) * 1000 / dt
                bps = if (bps == 0L) inst else (bps * 2 + inst) / 3
                lastT = now
                lastBytes = bytesTotal
            }
            return bps
        }
    }

    /** GET simple de texto (manifiesto JSON). */
    private fun fetchText(url: String): String =
        open(url).inputStream.bufferedReader().use { it.readText() }

    /**
     * Descarga reanudable con HTTP Range. Si [dest] tiene bytes, pide solo el
     * resto (206). Un 200 = el servidor no soporta Range → se reinicia limpio.
     * Un 416 = el archivo local ya está completo.
     */
    private fun downloadUrl(url: String, dest: File, onBytes: (Long, Long) -> Unit) {
        var offset = if (dest.exists()) dest.length() else 0L
        val conn = open(url)
        try {
            if (offset > 0) conn.setRequestProperty("Range", "bytes=$offset-")
            when (conn.responseCode) {
                200 -> if (offset > 0) { dest.delete(); offset = 0 }
                206 -> { /* reanudación correcta */ }
                416 -> return  // ya está completo
                else -> throw IllegalStateException("HTTP ${conn.responseCode} en ${url.substringAfterLast('/')}")
            }
            val remaining = conn.contentLengthLong
            val total = if (remaining > 0) remaining + offset else 0L
            conn.inputStream.use { inp ->
                FileOutputStream(dest, offset > 0).use { out ->
                    val buf = ByteArray(256 * 1024)
                    var read = offset
                    while (true) {
                        val n = inp.read(buf)
                        if (n < 0) break
                        out.write(buf, 0, n)
                        read += n
                        onBytes(read, total)
                    }
                }
            }
        } finally {
            conn.disconnect()
        }
    }

    /**
     * Descarga reanudable desde Drive (id) con la misma semántica Range/206/416.
     * Maneja el intersticial de confirmación de archivos grandes.
     */
    private fun downloadDrive(id: String, dest: File, onBytes: (Long, Long) -> Unit) {
        var url = "https://drive.google.com/uc?export=download&id=$id"
        var conn = open(url)
        try {
            if (conn.contentType?.contains("text/html") == true) {
                val html = conn.inputStream.bufferedReader().use { it.readText() }
                conn.disconnect()
                val token = Regex("confirm=([0-9A-Za-z_-]+)").find(html)?.groupValues?.get(1)
                    ?: Regex("name=\"uuid\" value=\"([^\"]+)\"").find(html)?.groupValues?.get(1)
                    ?: throw IllegalStateException("confirmación de Drive no encontrada")
                url = "https://drive.google.com/uc?export=download&confirm=$token&id=$id"
                conn = open(url)
            }
            var offset = if (dest.exists()) dest.length() else 0L
            if (offset > 0) conn.setRequestProperty("Range", "bytes=$offset-")
            when (conn.responseCode) {
                200 -> if (offset > 0) { dest.delete(); offset = 0 }
                206 -> { }
                416 -> return
                else -> throw IllegalStateException("HTTP ${conn.responseCode} en Drive/$id")
            }
            val remaining = conn.contentLengthLong
            val total = if (remaining > 0) remaining + offset else 0L
            conn.inputStream.use { inp ->
                FileOutputStream(dest, offset > 0).use { out ->
                    val buf = ByteArray(256 * 1024)
                    var read = offset
                    while (true) {
                        val n = inp.read(buf)
                        if (n < 0) break
                        out.write(buf, 0, n)
                        read += n
                        onBytes(read, total)
                    }
                }
            }
        } finally {
            conn.disconnect()
        }
    }

    private fun open(u: String): HttpURLConnection =
        (URL(u).openConnection() as HttpURLConnection).apply {
            connectTimeout = 15_000
            readTimeout = 180_000
            instanceFollowRedirects = true
        }

    /** SHA-256 en streaming (hex). */
    fun sha256(file: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { inp ->
            val buf = ByteArray(256 * 1024)
            while (true) {
                val n = inp.read(buf)
                if (n < 0) break
                md.update(buf, 0, n)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }

    // ------------------------------------------------------------- Estado

    /** Espacio libre en el almacenamiento interno, en GB. */
    private fun freeStorageGb(): Long {
        val stat = StatFs(modelsDir.absolutePath)
        return stat.availableBytes / (1024 * 1024 * 1024)
    }

    /** Memoria disponible (MemAvailable) en MB, o -1 si no se puede leer. */
    fun memAvailableMb(): Long {
        return try {
            File("/proc/meminfo").bufferedReader().useLines { seq ->
                seq.firstOrNull { l -> l.startsWith("MemAvailable") }
            }?.split("\\s+".toRegex())?.getOrNull(1)?.toLongOrNull() ?: -1
        } catch (_: Exception) {
            -1
        }
    }

    companion object {
        /** Manifiesto canónico: Release `models-latest` (GitHub). */
        const val MANIFEST_URL =
            "https://github.com/nuestronegociocr-stack/gore-i2v-apk/releases/download/models-latest/models_manifest.json"

        /** Respaldo: copia v3 del manifiesto en Drive (enlace público). */
        const val MANIFEST_URL_FALLBACK =
            "https://drive.google.com/uc?export=download&id=1sjOdAMCq-bF4EH7Jne1jaVOjDKFD9Sm9"
    }
}
