package com.gore.i2v

import android.content.ContentValues
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.LayerDrawable
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.util.Log
import android.view.Gravity
import android.view.View
import android.widget.*
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File

/**
 * Gore I2V — Image-to-Video local en Xiaomi 15T (MT6899).
 *
 * Interfaz estilo "editor profesional" (oscuro) con 4 pantallas:
 *   CREATE   → elegir imagen + generar
 *   DOWNLOAD → progreso real por archivo (MB, MB/s, tiempo restante)
 *   GENERATE → 5 etapas visibles con tiempo por etapa
 *   RESULT   → reproducir / guardar / compartir + estadísticas
 */
class MainActivity : AppCompatActivity() {

    private val tag = "GoreI2V"
    private lateinit var modelManager: ModelManager

    // --- Barra de estado ---
    private lateinit var modelsChip: TextView
    private lateinit var backendChip: TextView
    private lateinit var freeChip: TextView

    // --- Preview ---
    private lateinit var previewImage: ImageView
    private lateinit var videoPlayer: VideoView
    private lateinit var previewPlaceholder: TextView

    // --- Pantalla CREATE ---
    private lateinit var createPanel: LinearLayout
    private lateinit var downloadButton: Button
    private lateinit var pickButton: Button
    private lateinit var generateButton: Button
    private lateinit var hintText: TextView

    // --- Pantalla DOWNLOAD ---
    private lateinit var downloadPanel: LinearLayout
    private lateinit var dlGlobalBar: ProgressBar
    private lateinit var dlGlobalText: TextView
    private lateinit var dlCounterText: TextView
    private lateinit var dlFileList: LinearLayout
    private lateinit var dlCancelButton: Button
    private val dlRows = mutableMapOf<String, Triple<TextView, TextView, ProgressBar>>()

    // --- Pantalla GENERATE ---
    private lateinit var generatePanel: LinearLayout
    private lateinit var genOverallBar: ProgressBar
    private lateinit var genOverallText: TextView
    private val stageKeys = listOf(
        "vae_encoder" to "VAE encoder · imagen → latente",
        "load_denoiser" to "Cargar denoiser (2.3 GB)",
        "denoiser_step1" to "Denoiser · paso 1 de 2",
        "denoiser_step2" to "Denoiser · paso 2 de 2",
        "vae_decode_encode" to "VAE decode · 16 frames",
    )
    private val stageRows = mutableListOf<Triple<TextView, TextView, ProgressBar>>()

    // --- Pantalla RESULT ---
    private lateinit var resultPanel: LinearLayout
    private lateinit var statsText: TextView
    private lateinit var saveButton: Button
    private lateinit var shareButton: Button

    // --- Ajustes (telemetría) ---
    private lateinit var settingsPanel: LinearLayout
    private lateinit var telemetrySwitch: Switch
    private lateinit var telemetryUrlField: EditText
    private lateinit var telemetryKeyField: EditText
    private lateinit var telemetrySaveButton: Button
    private lateinit var telemetryStatusText: TextView

    // --- Registro técnico ---
    private lateinit var logToggle: TextView
    private lateinit var logText: TextView

    private var selectedBitmap: Bitmap? = null
    private var lastResultFile: File? = null
    private var savedGalleryUri: Uri? = null
    private var genT0 = System.currentTimeMillis()
    private var dlT0 = System.currentTimeMillis()

    private val notifPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { }

    // ------------------------------------------------------------- Colores
    private object C {
        val BG = 0xFF0C0C11.toInt()
        val SURFACE = 0xFF16161D.toInt()
        val SURFACE2 = 0xFF1E1E27.toInt()
        val STROKE = 0xFF2A2A36.toInt()
        val ACCENT = 0xFF7C5CFF.toInt()
        val GREEN = 0xFF2DD4A7.toInt()
        val AMBER = 0xFFFFB454.toInt()
        val RED = 0xFFFF5C6C.toInt()
        val TEXT = 0xFFF4F4F8.toInt()
        val DIM = 0xFF9C9CB0.toInt()
    }

    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()

    private fun bgShape(fill: Int, radius: Float = 18f, stroke: Int = C.STROKE): GradientDrawable =
        GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = radius
            setColor(fill)
            setStroke(dp(1), stroke)
        }

    private fun styledButton(text: String, fill: Int, txtColor: Int): Button =
        Button(this).apply {
            this.text = text
            setTextColor(txtColor)
            textSize = 15f
            isAllCaps = false
            typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
            background = bgShape(fill)
            stateListAnimator = null
            setPadding(dp(18), dp(14), dp(18), dp(14))
        }

    private fun chip(text: String): TextView =
        TextView(this).apply {
            this.text = text
            setTextColor(C.TEXT)
            textSize = 11f
            setPadding(dp(14), dp(6), dp(14), dp(6))
            background = bgShape(C.SURFACE2, radius = 999f)
        }

    private fun styledBar(barColor: Int = C.ACCENT): ProgressBar =
        ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 1000
            progress = 0
            progressDrawable = LayerDrawable(
                arrayOf<android.graphics.drawable.Drawable>(
                    GradientDrawable().apply { cornerRadius = 99f; setColor(C.SURFACE2) },
                    GradientDrawable().apply { cornerRadius = 99f; setColor(barColor) },
                )
            ).apply {
                setId(0, android.R.id.background)
                setId(1, android.R.id.progress)
            }
        }

    private val pickImage = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri: Uri? ->
        if (uri != null) loadBitmap(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = C.BG
        modelManager = ModelManager(this)
        buildUi()
        initTelemetryUi()
        refreshModelStatus()
        updateTelemetryStatus()
        TelemetryReporter.get(this).report(TelemetryReporter.get(this).appStartEvent())

        // Forenses nativos: si el código C++ murió en la sesión anterior, el
        // log queda aquí y se sube como evento 'native_crash' (nunca más un
        // crash silencioso).
        I2VEngine.installCrashLog(File(filesDir, "native_crash.log").absolutePath)
        val lastCrash = I2VEngine.takeLastCrash()
        if (lastCrash.isNotBlank()) {
            val rep = TelemetryReporter.get(this)
            val o = rep.appStartEvent()
            o.put("event_type", "native_crash")
            (o.optJSONObject("nnapi") ?: JSONObject().also { o.put("nnapi", it) })
                .put("crash_info", lastCrash)
            rep.report(o)
        }

        // Permiso de notificaciones (Android 13+): notificación del servicio.
        if (Build.VERSION.SDK_INT >= 33 &&
            checkSelfPermission(android.Manifest.permission.POST_NOTIFICATIONS) !=
            android.content.pm.PackageManager.PERMISSION_GRANTED
        ) {
            notifPermissionLauncher.launch(android.Manifest.permission.POST_NOTIFICATIONS)
        }
    }

    // ------------------------------------------- Trabajo en segundo plano

    private val workListener = object : WorkBus.Listener {
        override fun onLog(msg: String) = appendLog(msg)

        override fun onDownloadProgress(p: ModelManager.DownloadProgress) {
            val row = dlRows.getOrPut(p.fileName) {
                val nameView = TextView(this@MainActivity).apply {
                    text = p.fileName
                    setTextColor(C.TEXT); textSize = 13f
                    typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
                }
                val metaView = TextView(this@MainActivity).apply {
                    setTextColor(C.DIM); textSize = 11f
                    typeface = Typeface.MONOSPACE
                }
                val bar = styledBar()
                val col = LinearLayout(this@MainActivity).apply {
                    orientation = LinearLayout.VERTICAL
                    setPadding(0, dp(8), 0, dp(2))
                    addView(nameView)
                    addView(metaView)
                    addView(bar, LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT, dp(8)
                    ).apply { topMargin = dp(4) })
                }
                dlFileList.addView(col)
                Triple(nameView, metaView, bar)
            }
            val (nameView, metaView, bar) = row
            nameView.text = "▸ ${p.fileName}"
            val doneMb = p.fileBytesRead / 1e6
            val totalMb = if (p.fileBytesTotal > 0) p.fileBytesTotal / 1e6 else 0.0
            val speedMb = p.bytesPerSec / 1e6
            val etaSec = if (p.bytesPerSec > 0 && p.fileBytesTotal > 0)
                (p.fileBytesTotal - p.fileBytesRead) / p.bytesPerSec else -1
            metaView.text = if (totalMb > 0)
                "%.0f / %.0f MB · %.1f MB/s · %s".format(doneMb, totalMb, speedMb, humanEta(etaSec))
            else "%.0f MB · %.1f MB/s".format(doneMb, speedMb)
            bar.progress =
                if (p.fileBytesTotal > 0) (p.fileBytesRead * 1000 / p.fileBytesTotal).toInt() else 300
            if (p.globalBytesTotal > 0) {
                val gPct = (p.globalBytesRead * 1000 / p.globalBytesTotal).toInt()
                dlGlobalBar.progress = gPct
                val gEta = if (p.bytesPerSec > 0)
                    (p.globalBytesTotal - p.globalBytesRead) / p.bytesPerSec else -1
                dlGlobalText.text = "%.2f / %.2f GB · %.1f MB/s · faltan %s".format(
                    p.globalBytesRead / 1e9, p.globalBytesTotal / 1e9, speedMb, humanEta(gEta),
                )
            }
            if (p.fileIndex >= 0) {
                dlTitleUpdate(p.fileIndex + 1, p.fileCount, (System.currentTimeMillis() - dlT0) / 1000)
            }
        }

        override fun onDownloadDone(report: ModelManager.DownloadReport) {
            appendLog(
                "Descarga terminada: ${report.ok.size} OK · " +
                    "${report.skipped.size} ya verificados · ${report.failed.size} fallos" +
                    if (report.cancelled) " (cancelada — el progreso queda guardado)" else ""
            )
            backToCreate()
            refreshModelStatus()
            updateTelemetryStatus()
        }

        override fun onGenProgress(stage: String, frac: Float) {
            genOverallBar.progress = (frac * 1000).toInt()
            val elapsed = (System.currentTimeMillis() - genT0) / 1000
            val eta = if (frac > 0.02f) (elapsed * (1 - frac) / frac).toLong() else -1
            genOverallText.text =
                "Etapa: $stage · ${(frac * 100).toInt()} % · ${elapsed} s · faltan ${humanEta(eta)}"
            highlightStage(stage)
        }

        override fun onGenStage(st: Pipeline.StageStat) {
            completeStage(st.name, st.ms, st.ok)
            try {
                val rep = TelemetryReporter.get(this@MainActivity)
                rep.stageEvent(st.name, st.ms, st.invokeUs, st.peakTempC, st.backend, st.ok, st.note)
            } catch (_: Exception) { }
        }

        override fun onGenDone(result: Pipeline.Result) {
            appendLog(
                "Listo en ${result.totalMs} ms · RSS pico ${result.peakRssMb} MB · " +
                    "backend ${result.backend} · throttled=${result.throttled}"
            )
            try {
                val rep = TelemetryReporter.get(this@MainActivity)
                rep.report(rep.generationEvent(result, frames = 16, fps = 8))
            } catch (_: Exception) { }
            updateTelemetryStatus()
            lastResultFile = result.outputFile
            savedGalleryUri = null
            saveButton.isEnabled = true
            saveButton.text = "GUARDAR EN GALERÍA"
            shareButton.isEnabled = false
            statsText.text =
                "%.1f s · RAM pico %d MB · %s · throttling: %s".format(
                    result.totalMs / 1000.0, result.peakRssMb, result.backend,
                    if (result.throttled) "sí" else "no",
                )
            videoPlayer.visibility = View.VISIBLE
            previewImage.visibility = View.GONE
            previewPlaceholder.visibility = View.GONE
            videoPlayer.setVideoPath(result.outputFile.absolutePath)
            videoPlayer.setOnPreparedListener { it.isLooping = true }
            videoPlayer.start()
            showScreen(create = false, download = false, generate = false, result = true)
        }

        override fun onGenError(message: String) {
            appendLog("Error: $message")
            TelemetryReporter.get(this@MainActivity).errorEvent("generation", message)
            Toast.makeText(
                this@MainActivity,
                "La generación falló: $message",
                Toast.LENGTH_LONG,
            ).show()
            backToCreate()
        }
    }

    override fun onStart() {
        super.onStart()
        WorkBus.listener = workListener
        // Re-encancharse a un trabajo en curso o mostrar un resultado terminado
        // mientras la app estaba cerrada / pantalla apagada.
        when {
            WorkBus.running && WorkBus.phase == "download" ->
                showScreen(create = false, download = true, generate = false, result = false)
            WorkBus.running && WorkBus.phase == "generate" ->
                showScreen(create = false, download = false, generate = true, result = false)
            !WorkBus.running && WorkBus.lastGenResult != null &&
                resultPanel.visibility != View.VISIBLE -> {
                workListener.onGenDone(WorkBus.lastGenResult!!)
                WorkBus.lastGenResult = null
            }
        }
    }

    override fun onStop() {
        WorkBus.listener = null
        super.onStop()
    }

    // ------------------------------------------------------------------ UI

    private fun buildUi() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(C.BG)
            setPadding(dp(16), dp(12), dp(16), dp(16))
        }

        // ---- Barra superior ----
        val topBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val title = TextView(this).apply {
            text = "GORE I2V"
            setTextColor(C.TEXT)
            textSize = 26f
            typeface = Typeface.DEFAULT_BOLD
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }
        val settingsGear = styledButton("⚙", C.SURFACE2, C.TEXT).apply {
            layoutParams = LinearLayout.LayoutParams(dp(52), dp(52))
            textSize = 18f
            setPadding(0, 0, 0, 0)
            setOnClickListener {
                settingsPanel.visibility =
                    if (settingsPanel.visibility == View.VISIBLE) View.GONE else View.VISIBLE
            }
        }
        topBar.addView(title)
        topBar.addView(settingsGear)

        val subtitle = TextView(this).apply {
            text = "Imagen → Video 100 % local · NPU 880 (NNAPI) · AnimateDiff-Lightning 2 pasos"
            setTextColor(C.DIM)
            textSize = 12f
            setPadding(0, dp(2), 0, dp(10))
        }

        val chipRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(0, 0, 0, dp(12))
        }
        modelsChip = chip("Modelos: …")
        backendChip = chip("NPU 880 · NNAPI")
        freeChip = chip("— GB libres")
        chipRow.addView(modelsChip)
        chipRow.addView(backendChip, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { marginStart = dp(6) })
        chipRow.addView(freeChip, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { marginStart = dp(6) })

        // ---- Ajustes (telemetría) ----
        settingsPanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(12), dp(16), dp(12))
            background = bgShape(C.SURFACE)
            visibility = View.GONE
        }
        telemetrySwitch = Switch(this).apply {
            text = "Enviar telemetría automáticamente"
            setTextColor(C.TEXT)
        }
        telemetryUrlField = EditText(this).apply {
            hint = "https://xxx.supabase.co"
            setHintTextColor(C.DIM)
            setTextColor(C.TEXT)
            textSize = 12f
            background = bgShape(C.SURFACE2)
            setPadding(dp(12), dp(8), dp(12), dp(8))
        }
        telemetryKeyField = EditText(this).apply {
            hint = "sb_publishable_…"
            setHintTextColor(C.DIM)
            setTextColor(C.TEXT)
            textSize = 12f
            background = bgShape(C.SURFACE2)
            setPadding(dp(12), dp(8), dp(12), dp(8))
        }
        telemetrySaveButton = styledButton("Guardar configuración", C.SURFACE2, C.TEXT)
        telemetryStatusText = TextView(this).apply { setTextColor(C.DIM); textSize = 11f }
        settingsPanel.addView(telemetrySwitch)
        settingsPanel.addView(telemetryUrlField, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(8) })
        settingsPanel.addView(telemetryKeyField, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(8) })
        settingsPanel.addView(telemetrySaveButton, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(10) })
        settingsPanel.addView(telemetryStatusText, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(6) })
        val batteryButton = styledButton(
            "Proteger de la optimización de batería (MIUI la mata en segundo plano)",
            C.SURFACE2, C.AMBER,
        ).apply {
            setOnClickListener {
                try {
                    startActivity(android.content.Intent(
                        android.provider.Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS,
                        Uri.parse("package:$packageName"),
                    ))
                } catch (e: Exception) {
                    startActivity(android.content.Intent(
                        android.provider.Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS
                    ))
                }
            }
        }
        settingsPanel.addView(batteryButton, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, dp(52)
        ).apply { topMargin = dp(10) })

        // ---- Preview (compartido por CREATE/GENERATE/RESULT) ----
        val previewFrame = FrameLayout(this).apply {
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, dp(380)
            ).apply { bottomMargin = dp(14) }
            background = bgShape(C.SURFACE, radius = 22f)
            clipToOutline = true
        }
        previewImage = ImageView(this).apply {
            scaleType = ImageView.ScaleType.CENTER_CROP
            visibility = View.GONE
        }
        videoPlayer = VideoView(this).apply { visibility = View.GONE }
        previewPlaceholder = TextView(this).apply {
            text = "Elige una imagen para empezar"
            setTextColor(C.DIM)
            textSize = 15f
            gravity = Gravity.CENTER
        }
        previewFrame.addView(previewImage, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT
        ))
        previewFrame.addView(videoPlayer, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT
        ))
        previewFrame.addView(previewPlaceholder, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT
        ))

        // ---- Pantalla CREATE ----
        createPanel = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        pickButton = styledButton("1 · ELEGIR IMAGEN", C.SURFACE2, C.TEXT).apply {
            setOnClickListener { pickImage.launch("image/*") }
        }
        generateButton = styledButton("2 · GENERAR VIDEO (16 FRAMES)", C.ACCENT, C.BG).apply {
            isEnabled = false
            setOnClickListener { onGenerateClicked() }
        }
        downloadButton = styledButton("DESCARGAR MODELOS (2.4 GB)", C.AMBER, C.BG).apply {
            setOnClickListener { onDownloadClicked() }
        }
        hintText = TextView(this).apply {
            setTextColor(C.DIM)
            textSize = 12f
            gravity = Gravity.CENTER
            setPadding(0, dp(8), 0, 0)
        }
        createPanel.addView(downloadButton, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, dp(56)
        ))
        createPanel.addView(pickButton, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, dp(56)
        ).apply { topMargin = dp(10) })
        createPanel.addView(generateButton, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, dp(64)
        ).apply { topMargin = dp(10) })
        createPanel.addView(hintText)

        // ---- Pantalla DOWNLOAD ----
        downloadPanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
            setPadding(dp(16), dp(14), dp(16), dp(14))
            background = bgShape(C.SURFACE)
        }
        val dlTitle = TextView(this).apply {
            text = "Descargando modelos"
            setTextColor(C.TEXT); textSize = 17f
            typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
        }
        dlGlobalBar = styledBar()
        dlGlobalText = TextView(this).apply {
            setTextColor(C.DIM); textSize = 12f
            typeface = Typeface.MONOSPACE
            setPadding(0, dp(6), 0, dp(8))
        }
        dlFileList = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        dlCancelButton = styledButton("CANCELAR DESCARGA", C.SURFACE2, C.RED).apply {
            setOnClickListener {
                modelManager.cancelRequested = true
                dlCancelButton.isEnabled = false
                dlGlobalText.text = "Cancelando…"
            }
        }
        downloadPanel.addView(dlTitle)
        dlCounterText = TextView(this).apply {
            setTextColor(C.DIM); textSize = 12f
            typeface = Typeface.MONOSPACE
            setPadding(0, dp(4), 0, 0)
        }
        downloadPanel.addView(dlCounterText)
        downloadPanel.addView(dlGlobalBar, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, dp(14)
        ).apply { topMargin = dp(10) })
        downloadPanel.addView(dlGlobalText)
        downloadPanel.addView(dlFileList)
        downloadPanel.addView(dlCancelButton, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, dp(52)
        ).apply { topMargin = dp(10) })

        // ---- Pantalla GENERATE ----
        generatePanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
            setPadding(dp(16), dp(14), dp(16), dp(14))
            background = bgShape(C.SURFACE)
        }
        val genTitle = TextView(this).apply {
            text = "Generando video"
            setTextColor(C.TEXT); textSize = 17f
            typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
        }
        genOverallBar = styledBar()
        genOverallText = TextView(this).apply {
            setTextColor(C.DIM); textSize = 12f
            typeface = Typeface.MONOSPACE
            setPadding(0, dp(6), 0, dp(10))
        }
        generatePanel.addView(genTitle)
        generatePanel.addView(genOverallBar, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, dp(14)
        ).apply { topMargin = dp(10) })
        generatePanel.addView(genOverallText)

        for ((_, label) in stageKeys) {
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setPadding(0, dp(5), 0, dp(5))
            }
            val nameView = TextView(this).apply {
                text = label
                setTextColor(C.DIM); textSize = 12f
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            }
            val bar = styledBar(C.GREEN).apply {
                layoutParams = LinearLayout.LayoutParams(dp(90), dp(8))
            }
            val timeView = TextView(this).apply {
                text = "—"
                setTextColor(C.DIM); textSize = 11f
                typeface = Typeface.MONOSPACE
                gravity = Gravity.END
                layoutParams = LinearLayout.LayoutParams(dp(74), LinearLayout.LayoutParams.WRAP_CONTENT)
            }
            row.addView(nameView)
            row.addView(bar)
            row.addView(timeView)
            generatePanel.addView(row)
            stageRows += Triple(nameView, timeView, bar)
        }

        // ---- Pantalla RESULT ----
        resultPanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
            setPadding(dp(16), dp(14), dp(16), dp(14))
            background = bgShape(C.SURFACE)
        }
        val resultTitle = TextView(this).apply {
            text = "✓ Video generado"
            setTextColor(C.GREEN); textSize = 17f
            typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
        }
        statsText = TextView(this).apply {
            setTextColor(C.DIM); textSize = 12f
            typeface = Typeface.MONOSPACE
            setPadding(0, dp(6), 0, dp(10))
        }
        val resultRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        saveButton = styledButton("GUARDAR EN GALERÍA", C.ACCENT, C.BG).apply {
            layoutParams = LinearLayout.LayoutParams(0, dp(54), 1f)
            setOnClickListener { saveToGallery() }
        }
        shareButton = styledButton("COMPARTIR", C.SURFACE2, C.TEXT).apply {
            layoutParams = LinearLayout.LayoutParams(0, dp(54), 1f).apply { marginStart = dp(8) }
            isEnabled = false
            setOnClickListener { shareVideo() }
        }
        val againButton = styledButton("OTRO VIDEO", C.SURFACE2, C.TEXT).apply {
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, dp(54)
            ).apply { topMargin = dp(8) }
            setOnClickListener { backToCreate() }
        }
        resultRow.addView(saveButton)
        resultRow.addView(shareButton)
        resultPanel.addView(resultTitle)
        resultPanel.addView(statsText)
        resultPanel.addView(resultRow)
        resultPanel.addView(againButton)

        // ---- Registro técnico ----
        logToggle = TextView(this).apply {
            text = "Registro técnico  ▾"
            setTextColor(C.DIM); textSize = 12f
            setPadding(0, dp(14), 0, dp(4))
            setOnClickListener {
                logText.visibility = if (logText.visibility == View.VISIBLE) View.GONE else View.VISIBLE
                text = if (logText.visibility == View.VISIBLE) "Registro técnico  ▴" else "Registro técnico  ▾"
            }
        }
        logText = TextView(this).apply {
            setTextColor(C.DIM); textSize = 10f
            visibility = View.GONE
        }

        root.addView(topBar)
        root.addView(subtitle)
        root.addView(chipRow)
        root.addView(settingsPanel)
        root.addView(previewFrame)
        root.addView(createPanel)
        root.addView(downloadPanel)
        root.addView(generatePanel)
        root.addView(resultPanel)
        root.addView(logToggle)
        root.addView(logText)
        setContentView(ScrollView(this).apply {
            setBackgroundColor(C.BG)
            addView(root)
        })
    }

    private fun showScreen(create: Boolean, download: Boolean, generate: Boolean, result: Boolean) {
        createPanel.visibility = if (create) View.VISIBLE else View.GONE
        downloadPanel.visibility = if (download) View.VISIBLE else View.GONE
        generatePanel.visibility = if (generate) View.VISIBLE else View.GONE
        resultPanel.visibility = if (result) View.VISIBLE else View.GONE
    }

    private fun backToCreate() {
        showScreen(create = true, download = false, generate = false, result = false)
        videoPlayer.stopPlayback()
        videoPlayer.visibility = View.GONE
        previewImage.visibility = if (selectedBitmap != null) View.VISIBLE else View.GONE
        previewPlaceholder.visibility = if (selectedBitmap == null) View.VISIBLE else View.GONE
        refreshModelStatus()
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
        modelsChip.text = if (status.ready) "✓ Modelos listos (%.1f GB)".format(status.totalGb)
        else "✗ Modelos NO instalados"
        modelsChip.background = bgShape(
            if (status.ready) C.GREEN else C.RED, radius = 999f,
            stroke = if (status.ready) C.GREEN else C.RED,
        )
        modelsChip.setTextColor(C.BG)
        freeChip.text = "${status.freeGb} GB libres"
        val modelsOk = status.ready
        val imgOk = selectedBitmap != null
        generateButton.isEnabled = modelsOk && imgOk
        hintText.text = when {
            !modelsOk -> "Faltan los modelos (~2.4 GB). Pulsa «Descargar modelos»."
            !imgOk -> "Modelos listos. Ahora elige una imagen."
            else -> "Todo listo — pulsa GENERAR VIDEO."
        }
    }

    private fun onDownloadClicked() {
        if (WorkBus.running) return
        dlT0 = System.currentTimeMillis()
        TelemetryReporter.get(this).uiEvent("download_models_click")
        dlFileList.removeAllViews()
        dlRows.clear()
        dlCancelButton.isEnabled = true
        dlGlobalText.text = "Preparando descarga…"
        dlCounterText.text = ""
        showScreen(create = false, download = true, generate = false, result = false)
        // El trabajo corre en WorkService (primer plano + wake lock): sobrevive
        // a pantalla apagada y a salir de la app.
        WorkService.start(this, "download")
    }

    private fun dlTitleUpdate(index: Int, count: Int, elapsedSec: Long) {
        dlCounterText.text = "Archivo $index de $count · ${elapsedSec} s transcurridos"
    }

    private fun humanEta(sec: Long): String = when {
        sec < 0 -> "—"
        sec < 60 -> "${sec} s"
        else -> "${sec / 60} m ${sec % 60} s"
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
                    previewImage.visibility = View.VISIBLE
                    previewPlaceholder.visibility = View.GONE
                    videoPlayer.visibility = View.GONE
                    appendLog("Imagen cargada: ${bmp.width}×${bmp.height}")
                    TelemetryReporter.get(this@MainActivity).uiEvent(
                        "image_picked",
                        JSONObject().put("width", bmp.width).put("height", bmp.height),
                    )
                    refreshModelStatus()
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
            refreshModelStatus()
            return
        }
        if (WorkBus.running) return
        genT0 = System.currentTimeMillis()
        for ((nameView, timeView, bar) in stageRows) {
            nameView.setTextColor(C.DIM)
            timeView.text = "—"
            timeView.setTextColor(C.DIM)
            bar.progress = 0
        }
        genOverallBar.progress = 0
        genOverallText.text = "Guardando imagen y arrancando…"
        showScreen(create = false, download = false, generate = true, result = false)

        lifecycleScope.launch(Dispatchers.IO) {
            // La imagen se guarda en disco para que el servicio la use aunque
            // la actividad muera (pantalla apagada, salir de la app).
            try {
                File(filesDir, "pending_input.png").outputStream().use {
                    bmp.compress(Bitmap.CompressFormat.PNG, 100, it)
                }
                TelemetryReporter.get(this@MainActivity).uiEvent(
                    "generate_click",
                    JSONObject().put("frames", 16).put("fps", 8)
                        .put("img_w", bmp.width).put("img_h", bmp.height),
                )
                withContext(Dispatchers.Main) {
                    WorkService.start(this@MainActivity, "generate")
                }
            } catch (e: Throwable) {
                Log.e(tag, "Error preparando generación", e)
                withContext(Dispatchers.Main) {
                    appendLog("Error: ${e.message ?: e.javaClass.simpleName}")
                    backToCreate()
                }
            }
        }
    }

    private fun highlightStage(label: String) {
        val l = label.lowercase()
        val idx = when {
            l == "done" -> stageRows.size
            l.contains("denoise") ->
                (1..3).firstOrNull { stageRows[it].second.text == "—" } ?: 3
            l.contains("encode") && !l.contains("decode") -> 0
            l.contains("decode") -> 4
            else -> -1
        }
        if (idx < 0) return
        for (i in stageRows.indices) {
            val (nameView, timeView, bar) = stageRows[i]
            val completed = timeView.text != "—" && timeView.text != "…"
            if (completed) continue  // las etapas ya marcadas no se tocan
            when {
                i < idx -> bar.progress = 1000
                i == idx -> {
                    nameView.setTextColor(C.TEXT)
                    if (bar.progress < 500) bar.progress = 500
                    if (timeView.text == "—") timeView.text = "…"
                }
                else -> {
                    nameView.setTextColor(C.DIM)
                    bar.progress = 0
                    timeView.text = "—"
                }
            }
        }
    }

    private fun completeStage(name: String, ms: Long, ok: Boolean) {
        val idx = stageKeys.indexOfFirst { it.first == name }
        if (idx < 0 || idx >= stageRows.size) return
        val (nameView, timeView, bar) = stageRows[idx]
        bar.progress = 1000
        timeView.text = "%.1f s".format(ms / 1000.0)
        timeView.setTextColor(if (ok) C.GREEN else C.RED)
        nameView.setTextColor(if (ok) C.TEXT else C.RED)
    }

    // ------------------------------------------------------------- Galería

    private fun saveToGallery() {
        val src = lastResultFile ?: return
        lifecycleScope.launch(Dispatchers.IO) {
            val uri = try {
                val values = ContentValues().apply {
                    put(MediaStore.Video.Media.DISPLAY_NAME, "gore_i2v_${System.currentTimeMillis()}.mp4")
                    put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                        put(MediaStore.Video.Media.RELATIVE_PATH, "Movies/GoreI2V")
                    }
                }
                val u = contentResolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values)
                if (u != null) {
                    contentResolver.openOutputStream(u)?.use { out ->
                        src.inputStream().use { it.copyTo(out) }
                    }
                }
                u
            } catch (e: Exception) {
                Log.e(tag, "Guardar en galería", e)
                null
            }
            withContext(Dispatchers.Main) {
                if (uri != null) {
                    savedGalleryUri = uri
                    shareButton.isEnabled = true
                    saveButton.text = "✓ GUARDADO"
                    saveButton.isEnabled = false
                    appendLog("Video guardado en Galería → Movies/GoreI2V")
                } else {
                    Toast.makeText(this@MainActivity, "No se pudo guardar en la galería", Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    private fun shareVideo() {
        val uri = savedGalleryUri ?: return
        val intent = android.content.Intent(android.content.Intent.ACTION_SEND).apply {
            type = "video/mp4"
            putExtra(android.content.Intent.EXTRA_STREAM, uri)
            addFlags(android.content.Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        startActivity(android.content.Intent.createChooser(intent, "Compartir video"))
    }

    // ----------------------------------------------------------------- Log

    private fun appendLog(msg: String) {
        logText.text = (logText.text?.toString() ?: "") + "\n" + "• $msg"
    }
}
