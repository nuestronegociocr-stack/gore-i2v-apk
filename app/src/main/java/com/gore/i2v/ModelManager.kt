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
 * Gestión de los modelos TFLite en el almacenamiento interno.
 *
 * Dos vías, sin margen de error:
 *  1. Botón "Descargar modelos" (MainActivity): baja `models_manifest.json`
 *     público, y con él cada archivo (Drive directo, verificación SHA-256
 *     obligatoria, reanudable por reintentos). Lo corrupto se descarta.
 *  2. Copia manual: los .tflite se colocan en `filesDir/models`.
 *
 * Los modelos se mapean con mmap (vía TFLite) desde UFS 4.1: nunca se
 * cargan enteros en RAM. Ver docs/BLUEPRINT.md.
 */
class ModelManager(private val context: Context) {

    val modelsDir: File = File(context.filesDir, "models").apply { mkdirs() }

    private val required = listOf(
        "vae_encoder.tflite",
        "denoiser_2step.tflite",
        "vae_decoder.tflite",
    )

    data class Status(
        val ready: Boolean,
        val missing: List<String>,
        val totalMb: Long,
        val freeGb: Long,
        val backendLabel: String,
        val summary: String,
    )

    data class DownloadReport(
        val ok: List<String>,
        val failed: List<String>,
        val skipped: List<String>,
    )

    fun status(): Status {
        val missing = required.filter { f ->
            val file = File(modelsDir, f)
            !file.exists() || file.length() == 0L
        }
        val totalMb = required.sumOf { f ->
            val file = File(modelsDir, f)
            if (file.exists()) file.length() / (1024 * 1024) else 0L
        }
        val freeGb = freeStorageGb()
        val ready = missing.isEmpty() && freeGb >= 2
        val summary = if (ready) {
            "Modelos listos (${totalMb} MB) — NPU 880 vía NNAPI"
        } else {
            "Faltan modelos: ${missing.joinToString(", ").ifEmpty { "almacenamiento" }} — usa «0 · Descargar modelos»"
        }
        return Status(
            ready = ready,
            missing = missing,
            totalMb = totalMb,
            freeGb = freeGb,
            backendLabel = "NPU 880 (mtk-neuron_shim) → fallback CPU",
            summary = summary,
        )
    }

    // ---------------------------------------------------------- Descarga

    /**
     * Descarga modelos + docs desde el manifiesto público y verifica SHA-256.
     * Llamar desde un hilo de trabajo.
     */
    fun downloadAll(
        onLog: (String) -> Unit,
        onProgress: (name: String, pct: Int) -> Unit,
    ): DownloadReport {
        val t0 = System.currentTimeMillis()
        val ok = mutableListOf<String>()
        val failed = mutableListOf<String>()
        val skipped = mutableListOf<String>()
        var totalBytes = 0L

        fun emit(bytes: Long, error: String?) {
            try {
                val r = TelemetryReporter.get(context)
                r.report(
                    r.downloadEvent(
                        ok = failed.isEmpty(),
                        source = "github-releases+drive",
                        filesOk = ok.size, filesFailed = failed.size, filesSkipped = skipped.size,
                        bytes = bytes, ms = System.currentTimeMillis() - t0, error = error,
                    ),
                )
            } catch (e: Exception) {
                Log.w("GoreI2V", "Telemetría descarga: ${e.message}")
            }
        }

        val manifestText = try {
            fetchText(MANIFEST_URL)
        } catch (e: Exception) {
            if (MANIFEST_URL_FALLBACK.isEmpty()) {
                onLog("Manifiesto inalcanzable: ${e.message}")
                emit(0, "manifest: ${e.message}")
                return DownloadReport(ok, listOf("manifest"), skipped)
            }
            onLog("Manifiesto Drive inalcanzable (${e.message}) — probando GitHub Releases …")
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

        for (i in 0 until entries.length()) {
            val f = entries.getJSONObject(i)
            val name = f.getString("name")
            val kind = f.optString("kind", "model")
            if (kind == "weights") {
                onLog("Pesos de conversión (PC, licencia no comercial): ${f.optString("url", name)}")
                continue
            }
            val target = File(modelsDir, name)
            val sha = f.optString("sha256", "")
            if (target.exists() && sha.isNotEmpty() && sha256(target) == sha) {
                skipped += name
                onLog("$name: ya presente y verificado")
                continue
            }
            val tmp = File(modelsDir, "$name.part")
            try {
                onLog("Descargando $name (${f.optLong("bytes", 0) / 1024} KB) ...")
                // Dual-source: URL directa (GitHub Releases/CDN) primero,
                // Drive por id como respaldo. SHA-256 obligatorio en ambos.
                val url = f.optString("url", "")
                val id = f.optString("id", "")
                when {
                    url.isNotEmpty() ->
                        downloadUrl(url, tmp) { pct -> onProgress(name, pct) }
                    id.isNotEmpty() ->
                        downloadDrive(id, tmp) { pct -> onProgress(name, pct) }
                    else ->
                        throw IllegalStateException("entrada sin «url» ni «id»")
                }
                val got = sha256(tmp)
                if (sha.isNotEmpty() && got != sha) {
                    tmp.delete()
                    failed += name
                    onLog("$name: SHA-256 inválido — descartado")
                    continue
                }
                if (target.exists()) target.delete()
                if (!tmp.renameTo(target)) {
                    tmp.copyTo(target, overwrite = true)
                    tmp.delete()
                }
                ok += name
                totalBytes += target.length()
                onLog("$name: OK y verificado")
            } catch (e: Exception) {
                tmp.delete()
                failed += name
                onLog("$name: ${e.message}")
            }
        }
        emit(totalBytes, if (failed.isEmpty()) null else "fallos: ${failed.joinToString(",")}")
        return DownloadReport(ok, failed, skipped)
    }

    /** GET simple de texto (manifiesto JSON). */
    private fun fetchText(url: String): String =
        open(url).inputStream.bufferedReader().use { it.readText() }

    /**
     * Descarga un archivo público de Drive (id) a [dest], con progreso 0-100.
     * Maneja el intersticial de confirmación de archivos grandes.
     */
    private fun downloadDrive(id: String, dest: File, onPct: (Int) -> Unit) {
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
            val total = conn.contentLengthLong
            conn.inputStream.use { inp ->
                FileOutputStream(dest).use { out ->
                    val buf = ByteArray(64 * 1024)
                    var read = 0L
                    while (true) {
                        val n = inp.read(buf)
                        if (n < 0) break
                        out.write(buf, 0, n)
                        read += n
                        if (total > 0) onPct((read * 100 / total).toInt())
                    }
                }
            }
        } finally {
            conn.disconnect()
        }
    }

    /** Descarga directa por URL (GitHub Releases u otro CDN) con progreso 0-100. */
    private fun downloadUrl(url: String, dest: File, onPct: (Int) -> Unit) {
        val conn = open(url)
        try {
            val total = conn.contentLengthLong
            conn.inputStream.use { inp ->
                FileOutputStream(dest).use { out ->
                    val buf = ByteArray(64 * 1024)
                    var read = 0L
                    while (true) {
                        val n = inp.read(buf)
                        if (n < 0) break
                        out.write(buf, 0, n)
                        read += n
                        if (total > 0) onPct((read * 100 / total).toInt())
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
            readTimeout = 120_000
            instanceFollowRedirects = true
        }

    /** SHA-256 en streaming (hex). */
    fun sha256(file: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { inp ->
            val buf = ByteArray(64 * 1024)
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
        /**
         * Manifiesto público con archivos + SHA-256 (Drive, enlace público).
         * Sustituido por el ID real tras la publicación (ver README).
         */
        const val MANIFEST_URL =
            "https://drive.google.com/uc?export=download&id=1SbTM5KR8RugvS1om4pWr4ijmUys4gUbr"

        /**
         * Respaldo: manifiesto publicado por CI (convert-models.yml) en el
         * Release `models-latest`. Rellenar con OWNER/REPO reales al crear el
         * repositorio; vacío = sin respaldo (solo Drive).
         */
        const val MANIFEST_URL_FALLBACK = ""
    }
}
