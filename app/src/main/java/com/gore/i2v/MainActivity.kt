package com.gore.i2v

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.util.Log
import android.view.View
import android.widget.*
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject

/**
 * Gore I2V — Image-to-Video local en Xiaomi 15T (MT6899).
 *
 * Flujo: descargar modelos (botón 0, con SHA-256) → seleccionar imagen →
 * generar 16 frames (2 pasos destilados) → reproducir MP4.
 * Telemetría automática opcional → Supabase → dashboard en vivo.
 */
class MainActivity : AppCompatActivity() {

    private val tag = "GoreI2V"
    private lateinit var modelManager: ModelManager

    private lateinit var statusText: TextView
    private lateinit var backendText: TextView
    private lateinit var previewImage: ImageView
    private lateinit var progressBar: ProgressBar
    private lateinit var progressText: TextView
    private lateinit var downloadButton: Button
    private lateinit var pickButton: Button
    private lateinit var generateButton: Button
    private lateinit var videoPlayer: VideoView
    private lateinit var logText: TextView

    // --- Telemetría ---
    private lateinit var telemetrySwitch: Switch
    private lateinit var telemetryUrlField: EditText
    private lateinit var telemetryKeyField: EditText
    private lateinit var telemetrySaveButton: Button
    private lateinit var telemetryStatusText: TextView

    private var selectedBitmap: Bitmap? = null

    private val pickImage = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri: Uri? ->
        if (uri != null) loadBitmap(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        modelManager = ModelManager(this)
        buildUi()
        initTelemetryUi()
        refreshModelStatus()
        updateTelemetryStatus()
    }

    // ------------------------------------------------------------------ UI

    private fun buildUi() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(32, 32, 32, 32)
        }

        val title = TextView(this).apply {
            text = "Gore I2V — Xiaomi 15T"
            textSize = 22f
            setPadding(0, 0, 0, 4)
        }
        val subtitle = TextView(this).apply {
            text = "Image-to-Video 100% local · NPU 880 (NNAPI) · AnimateDiff-Lightning 2 pasos"
            textSize = 12f
            setPadding(0, 0, 0, 16)
        }
        statusText = TextView(this).apply { textSize = 14f; setPadding(0, 0, 0, 4) }
        backendText = TextView(this).apply { textSize = 12f; setPadding(0, 0, 0, 8) }

        // Bloque de telemetría (switch + config Supabase + estado de cola).
        val telemetryBlock = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(16, 16, 16, 16)
            setBackgroundColor(0xFF16202B.toInt())
        }
        telemetrySwitch = Switch(this).apply {
            text = "Enviar telemetría automáticamente"
            setPadding(0, 0, 0, 8)
        }
        telemetryUrlField = EditText(this).apply {
            hint = "https://xxx.supabase.co"
            textSize = 12f
        }
        telemetryKeyField = EditText(this).apply {
            hint = "sb_publishable_…"
            textSize = 12f
        }
        telemetrySaveButton = Button(this).apply {
            text = "Guardar configuración"
            textSize = 12f
        }
        telemetryStatusText = TextView(this).apply { textSize = 11f }
        telemetryBlock.addView(telemetrySwitch)
        telemetryBlock.addView(telemetryUrlField)
        telemetryBlock.addView(telemetryKeyField)
        telemetryBlock.addView(telemetrySaveButton)
        telemetryBlock.addView(telemetryStatusText)

        previewImage = ImageView(this).apply {
            setBackgroundColor(0xFF1A2530.toInt())
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 480
            ).apply { setMargins(0, 16, 0, 16) }
            scaleType = ImageView.ScaleType.CENTER_CROP
        }

        downloadButton = Button(this).apply {
            text = "0 · Descargar modelos y docs (Drive)"
            setOnClickListener { onDownloadClicked() }
        }
        pickButton = Button(this).apply {
            text = "1 · Seleccionar imagen"
            setOnClickListener { pickImage.launch("image/*") }
        }
        generateButton = Button(this).apply {
            text = "2 · Generar video (16 frames)"
            isEnabled = false
            setOnClickListener { onGenerateClicked() }
        }

        progressBar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            progress = 0
            visibility = View.GONE
            setPadding(0, 16, 0, 4)
        }
        progressText = TextView(this).apply { textSize = 12f; visibility = View.GONE }

        videoPlayer = VideoView(this).apply {
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 480
            ).apply { setMargins(0, 16, 0, 8) }
            visibility = View.GONE
        }

        logText = TextView(this).apply {
            textSize = 11f
            setPadding(0, 8, 0, 0)
        }

        root.addView(title)
        root.addView(subtitle)
        root.addView(statusText)
        root.addView(backendText)
        root.addView(telemetryBlock)
        root.addView(previewImage)
        root.addView(downloadButton)
        root.addView(pickButton)
        root.addView(generateButton)
        root.addView(progressBar)
        root.addView(progressText)
        root.addView(videoPlayer)
        root.addView(logText)
        setContentView(ScrollView(this).apply { addView(root) })
    }

    // --------------------------------------------------------- Telemetría

    private fun initTelemetryUi() {
        telemetrySwitch.isChecked = TelemetryConfig.isEnabled(this)
        telemetryUrlField.setText(TelemetryConfig.url(this))
        telemetryKeyField.setText(TelemetryConfig.anonKey(this))
        telemetrySwitch.setOnCheckedChangeListener { _, on ->
            TelemetryConfig.setEnabled(this, on)
            if (on && TelemetryConfig.isConfigured(this)) {
                val rep = TelemetryReporter.get(this)
                rep.report(rep.appStartEvent())
                rep.uiEvent("telemetry_toggle", JSONObject().put("enabled", true))
                appendLog("Telemetría activada — eventos a Supabase")
            }
            updateTelemetryStatus()
        }
        telemetrySaveButton.setOnClickListener {
            TelemetryConfig.save(
                this,
                telemetryUrlField.text.toString().trim(),
                telemetryKeyField.text.toString().trim(),
            )
            TelemetryReporter.get(this).uiEvent("telemetry_config_saved")
            appendLog("Configuración de telemetría guardada")
            updateTelemetryStatus()
        }
    }

    private fun updateTelemetryStatus() {
        val reporter = TelemetryReporter.get(this)
        val on = TelemetryConfig.isEnabled(this) && TelemetryConfig.isConfigured(this)
        val last = if (reporter.lastUploadAt > 0) {
            "${(System.currentTimeMillis() - reporter.lastUploadAt) / 1000} s atrás"
        } else "nunca"
        val err = reporter.lastError?.let { " · error: $it" } ?: ""
        telemetryStatusText.text =
            "Telemetría: ${if (on) "ON" else "OFF"} · en cola ${reporter.queueSize()}" +
                " · último envío $last$err"
    }

    // ------------------------------------------------------------- Modelos

    private fun refreshModelStatus() {
        val status = modelManager.status()
        statusText.text = status.summary
        backendText.text = "Backend: ${status.backendLabel} · Almacenamiento libre: ${status.freeGb} GB"
        generateButton.isEnabled = status.ready && selectedBitmap != null
    }

    private fun onDownloadClicked() {
        downloadButton.isEnabled = false
        pickButton.isEnabled = false
        generateButton.isEnabled = false
        progressBar.visibility = View.VISIBLE
        progressText.visibility = View.VISIBLE
        TelemetryReporter.get(this).uiEvent("download_models_click")

        lifecycleScope.launch(Dispatchers.IO) {
            val report = modelManager.downloadAll(
                onLog = { msg -> runOnUiThread { appendLog(msg) } },
                onProgress = { name, pct ->
                    runOnUiThread {
                        progressBar.progress = pct
                        progressText.text = "$name — $pct %"
                    }
                },
            )
            withContext(Dispatchers.Main) {
                appendLog(
                    "Descarga terminada: ${report.ok.size} OK · " +
                        "${report.skipped.size} ya verificados · ${report.failed.size} fallos"
                )
                progressBar.visibility = View.GONE
                progressText.visibility = View.GONE
                downloadButton.isEnabled = true
                pickButton.isEnabled = true
                refreshModelStatus()
            }
        }
    }

    private fun loadBitmap(uri: Uri) {
        lifecycleScope.launch(Dispatchers.IO) {
            val bmp = contentResolver.openInputStream(uri)?.use {
                BitmapFactory.decodeStream(it)
            }
            withContext(Dispatchers.Main) {
                if (bmp != null) {
                    selectedBitmap = bmp
                    previewImage.setImageBitmap(bmp)
                    generateButton.isEnabled = modelManager.status().ready
                    appendLog("Imagen cargada: ${bmp.width}×${bmp.height}")
                    TelemetryReporter.get(this@MainActivity).uiEvent(
                        "image_picked",
                        JSONObject().put("width", bmp.width).put("height", bmp.height),
                    )
                } else {
                    appendLog("No se pudo decodificar la imagen")
                    TelemetryReporter.get(this@MainActivity)
                        .errorEvent("image_picked", "BitmapFactory devolvió null")
                }
            }
        }
    }

    // ----------------------------------------------------------- Generación

    private fun onGenerateClicked() {
        val bmp = selectedBitmap ?: return
        val status = modelManager.status()
        if (!status.ready) {
            appendLog("Faltan modelos: ${status.missing.joinToString(", ")}")
            return
        }
        pickButton.isEnabled = false
        generateButton.isEnabled = false
        progressBar.visibility = View.VISIBLE
        progressText.visibility = View.VISIBLE
        videoPlayer.visibility = View.GONE

        lifecycleScope.launch(Dispatchers.IO) {
            try {
                val reporter = TelemetryReporter.get(this@MainActivity)
                reporter.uiEvent(
                    "generate_click",
                    JSONObject().put("frames", 16).put("fps", 8)
                        .put("img_w", bmp.width).put("img_h", bmp.height),
                )
                val pipeline = Pipeline(
                    modelManager.modelsDir,
                    onProgress = { stage, frac ->
                        runOnUiThread {
                            progressBar.progress = (frac * 100).toInt()
                            progressText.text = "Etapa: $stage (${(frac * 100).toInt()} %)"
                        }
                    },
                    onStage = { st ->
                        reporter.stageEvent(st.name, st.ms, st.invokeUs, st.peakTempC, st.backend, st.ok, st.note)
                    },
                )
                val result = pipeline.generate(bmp)
                withContext(Dispatchers.Main) {
                    appendLog(
                        "Listo en ${result.totalMs} ms · RSS pico ${result.peakRssMb} MB · " +
                            "backend ${result.backend} · throttled=${result.throttled}"
                    )
                    // Telemetría en tiempo real → Supabase (opt-in, con cola offline).
                    reporter.report(reporter.generationEvent(result, frames = 16, fps = 8))
                    updateTelemetryStatus()
                    android.os.Handler(android.os.Looper.getMainLooper())
                        .postDelayed({ updateTelemetryStatus() }, 3_000)
                    videoPlayer.visibility = View.VISIBLE
                    videoPlayer.setVideoPath(result.outputFile.absolutePath)
                    videoPlayer.setOnPreparedListener { it.isLooping = true }
                    videoPlayer.start()
                }
            } catch (e: Exception) {
                Log.e(tag, "Error de generación", e)
                TelemetryReporter.get(this@MainActivity)
                    .errorEvent("generation", e.message ?: e.javaClass.simpleName)
                withContext(Dispatchers.Main) {
                    appendLog("Error: ${e.message}")
                }
            } finally {
                withContext(Dispatchers.Main) {
                    pickButton.isEnabled = true
                    generateButton.isEnabled = true
                    progressText.text = "Completado"
                }
            }
        }
    }

    private fun appendLog(msg: String) {
        logText.text = (logText.text?.toString() ?: "") + "\n" + "• $msg"
    }
}
