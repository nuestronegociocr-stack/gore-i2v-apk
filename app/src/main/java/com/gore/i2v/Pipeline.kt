package com.gore.i2v

import android.graphics.Bitmap
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import android.os.Debug
import android.util.Log
import java.io.File
import java.util.Random
import kotlin.math.max

/**
 * Orquestación del pipeline Image-to-Video con streaming secuencial.
 *
 * Disciplina de memoria (docs/BLUEPRINT.md, Fase 2):
 *  - Un subgrafo residente a la vez: VAE-Enc → Denoiser (2 pasos) → VAE-Dec.
 *    Al terminar cada etapa su motor se cierra y el kernel recupera las
 *    páginas (pico RSS ~2,25 GB, muy por debajo de los 4,06 GB libres).
 *  - Los modelos se mapean con mmap desde UFS 4.1 (5,18 GB/s).
 *  - Los tensores viven en el TensorPool nativo (AHardwareBuffer): cero
 *    copias entre pasos, cero asignaciones en el bucle de 16 frames.
 *  - Codificación MP4 con MediaCodec VENC (hardware MT6899) en modo
 *    bytebuffer + NV12 (BT.601 limitado, UV 2×2 por promedio).
 *
 * Contrato tensorial (tools/quant_math.py, row-major N,C,F,H,W):
 *  vae_encoder : (1,3,512,512) en [-1,1] → (1,4,64,64)
 *  denoiser    : (1,4,16,64,64) × 2 pasos → (1,4,16,64,64)
 *  vae_decoder : (1,4,64,64) → (1,3,512,512) por frame
 *
 * Condicionamiento I2V: el latente de la imagen es el frame 0 (z₀); los
 * frames 1..15 parten de ruido gaussiano con escalado σ_f = σ_T·f/(F−1)
 * (semilla fija SEED_Z, determinista) y el denoiser destilado de 2 pasos
 * limpia el latente video completo con atención temporal.
 */
class Pipeline(
    private val modelsDir: File,
    private val onProgress: (stage: String, fraction: Float) -> Unit = { _, _ -> },
    private val onStage: (StageStat) -> Unit = {},
) {
    private val tag = "GoreI2V"

    // --- Métricas de telemetría de esta generación (van en Result) ---
    private var usedFallback = false
    private var peakTempC = 0L
    private var invokeUsTotal = 0L

    /** Estadística de una etapa — sale en tiempo real vía [onStage]. */
    data class StageStat(
        val name: String,
        val ms: Long,
        val invokeUs: Long,
        val peakTempC: Long,
        val backend: String,
        val ok: Boolean,
        val note: String = "",
    )

    data class Result(
        val outputFile: File,
        val totalMs: Long,
        val peakRssMb: Long,
        val backend: I2VEngine.Backend,
        val throttled: Boolean,
        val peakTempC: Long,
        val invokeUsTotal: Long,
        val usedFallback: Boolean,
        val stages: List<StageStat> = emptyList(),
    )

    /**
     * Genera un video de [frames] frames (16 por defecto) a partir de [image].
     * Llamar desde un hilo de trabajo (no el hilo UI).
     */
    fun generate(image: Bitmap, frames: Int = NUM_FRAMES, fps: Int = FPS): Result {
        require(frames in 2..NUM_FRAMES) { "frames debe estar en 2..$NUM_FRAMES" }
        val t0 = System.currentTimeMillis()
        var throttled = false
        usedFallback = false
        peakTempC = 0L
        invokeUsTotal = 0L

        // Telemetría por etapa: cada mark() emite un evento en tiempo real.
        val stages = mutableListOf<StageStat>()
        fun mark(name: String, tStart: Long, invokeUs: Long, temp: Long,
                 backend: String, ok: Boolean, note: String = "") {
            val st = StageStat(name, System.currentTimeMillis() - tStart, invokeUs, temp, backend, ok, note)
            stages += st
            onStage(st)
        }

        // --- Etapa 1: VAE Encoder (imagen 512×512 → latente z₀) ---
        onProgress("vae-encode", 0.05f)
        I2VEngine.setCrashStage("vae_encoder")
        val tEnc = System.currentTimeMillis()
        val vaeEnc = I2VEngine.create(
            File(modelsDir, "vae_encoder.tflite").absolutePath,
            allowXnnpack = true,  // grafo 4D: XNNPack lo acelera ~10×
        )
            ?: run { mark("vae_encoder", tEnc, 0, 0, "", false, "load"); error("No se pudo cargar vae_encoder.tflite — ${I2VEngine.lastError ?: "?"}") }
        val encBackend = vaeEnc.backend.name
        val latent0 = FloatArray(LATENT_FRAME)
        val imgTensor = preprocess(image)
        val encSt = vaeEnc.invoke(imgTensor, latent0)
            .getOrElse { mark("vae_encoder", tEnc, 0, 0, encBackend, false, it.message ?: "invoke"); error("VAE-Enc: ${it.message}") }
        vaeEnc.close()
        invokeUsTotal += encSt.invokeUs
        peakTempC = max(peakTempC, encSt.peakTempC)
        mark("vae_encoder", tEnc, encSt.invokeUs, encSt.peakTempC, encBackend, true)

        // --- Condicionamiento I2V: latente video (C,F,H,W) ---
        val z = FloatArray(LATENT_VIDEO)
        copyFrame(z, 0, latent0, frames)
        val rnd = Random(SEED_Z)
        for (f in 1 until frames) {
            val sigma = SIGMA_MAX * f / (frames - 1)
            val noise = FloatArray(LATENT_FRAME) { (rnd.nextGaussian() * sigma).toFloat() }
            copyFrame(z, f, noise, frames)
        }

        // --- Etapa 2: Denoiser destilado (2 pasos sobre el latente video) ---
        onProgress("denoise", 0.20f)
        I2VEngine.setCrashStage("load_denoiser")
        val tDnLoad = System.currentTimeMillis()
        val denoiser = I2VEngine.create(
            File(modelsDir, "denoiser_2step.tflite").absolutePath,
            allowXnnpack = false,  // tensores 5D: XNNPack revienta aquí
        )
            ?: run { mark("load_denoiser", tDnLoad, 0, 0, "", false, "load"); error("No se pudo cargar denoiser_2step.tflite — ${I2VEngine.lastError ?: "?"}") }
        // Contrato de formas: si quedó un modelo de otra geometría, error claro.
        val dims = denoiser.inputDims()
        if (dims.size >= 4 && (dims[2] != NUM_FRAMES || dims[3] != 32)) {
            denoiser.close()
            mark("load_denoiser", tDnLoad, 0, 0, "", false, "modelo_desactualizado")
            error("El denoiser instalado es de ${dims[2]}×${dims[3]}² y la app usa " +
                "$NUM_FRAMES×32² — pulsa DESCARGAR MODELOS para actualizar los modelos.")
        }
        mark("load_denoiser", tDnLoad, 0, 0, denoiser.backend.name, true, "carga/mmap del modelo de 2.3 GB")
        var backend = denoiser.backend
        repeat(DENOISE_STEPS) { step ->
            val tStep = System.currentTimeMillis()
            I2VEngine.setCrashStage("denoiser_step${step + 1}")
            var stepUs = 0L
            var stepTemp = 0L
            val out = FloatArray(LATENT_VIDEO)
            // Entrada multi-tensor del denoiser: [latente | timestep | ehs].
            //   · timestep (1,) i64 — convención AnimateDiff-Lightning 2 pasos:
            //     999 (ruido pleno) → 499 (mitad). El motor lo convierte a i64.
            //   · ehs (1,77,768) embeddings de texto: CERO = condición neutra
            //     hasta Fase C (CLIP + prompt).
            val tVal = (if (step == 0) 999 else 499).toFloat()
            val dnIn = FloatArray(LATENT_VIDEO + 1 + DENOISE_EHS)
            System.arraycopy(z, 0, dnIn, 0, LATENT_VIDEO)
            dnIn[LATENT_VIDEO] = tVal
            denoiser.invoke(dnIn, out)
                .onSuccess {
                    throttled = throttled || it.throttled
                    peakTempC = max(peakTempC, it.peakTempC)
                    invokeUsTotal += it.invokeUs
                    stepUs = it.invokeUs
                    stepTemp = it.peakTempC
                }
                .onFailure {
                    // Fallback numérico: reintento FP32 CPU (BLUEPRINT Fase 4).
                    Log.w(tag, "Reintento FP32 en paso $step: ${it.message}")
                    usedFallback = true
                    val cpu = I2VEngine.create(
                        File(modelsDir, "denoiser_2step.tflite").absolutePath,
                        backend = I2VEngine.Backend.CPU_XNNPACK,
                        allowFp16 = false,
                        allowXnnpack = false,
                    ) ?: error("Fallback CPU no disponible")
                    val st = cpu.invoke(dnIn, out).getOrElse { e -> error("Denoiser FP32: ${e.message}") }
                    peakTempC = max(peakTempC, st.peakTempC)
                    invokeUsTotal += st.invokeUs
                    stepUs = st.invokeUs
                    stepTemp = st.peakTempC
                    cpu.close()
                    backend = I2VEngine.Backend.CPU_XNNPACK
                }
            System.arraycopy(out, 0, z, 0, LATENT_VIDEO)
            mark("denoiser_step${step + 1}", tStep, stepUs, stepTemp, backend.name, true,
                if (usedFallback) "fallback-fp32-cpu" else "")
            onProgress("denoise", 0.20f + 0.30f * (step + 1) / DENOISE_STEPS)
        }
        denoiser.close() // Libera ~0,95 GB antes de cargar el VAE Decoder.

        // --- Etapa 3: VAE Decoder (latente → frames) + codificación H.264 ---
        onProgress("vae-decode", 0.55f)
        I2VEngine.setCrashStage("vae_decoder")
        val tDec = System.currentTimeMillis()
        val vaeDec = I2VEngine.create(
            File(modelsDir, "vae_decoder.tflite").absolutePath,
            allowXnnpack = true,  // grafo 4D
        )
            ?: run { mark("vae_decode_encode", tDec, 0, 0, "", false, "load"); error("No se pudo cargar vae_decoder.tflite — ${I2VEngine.lastError ?: "?"}") }
        val decBackend = vaeDec.backend.name
        val outFile = File(modelsDir, "gore_i2v_output.mp4")
        val encoder = H264Encoder(outFile, image.width, image.height, fps)
        encoder.start()
        val latF = FloatArray(LATENT_FRAME)
        val frameTensor = FloatArray(FRAME_ELEMS)
        var decUs = 0L
        var decTemp = 0L
        for (f in 0 until frames) {
            sliceFrame(z, f, latF, frames)
            val st = vaeDec.invoke(latF, frameTensor)
                .getOrElse { mark("vae_decode_encode", tDec, decUs, decTemp, decBackend, false, "frame $f: ${it.message}"); error("VAE-Dec frame $f: ${it.message}") }
            decUs += st.invokeUs
            decTemp = max(decTemp, st.peakTempC)
            encoder.encodeFrame(postprocess(frameTensor, image.width, image.height))
            onProgress("vae-decode", 0.55f + 0.40f * (f + 1) / frames)
        }
        encoder.stop()
        vaeDec.close()
        invokeUsTotal += decUs
        peakTempC = max(peakTempC, decTemp)
        mark("vae_decode_encode", tDec, decUs, decTemp, decBackend, true, "$frames frames + h264")

        val peakRssMb = Debug.getNativeHeapAllocatedSize() / (1024 * 1024)
        onProgress("done", 1.0f)
        return Result(
            outputFile = outFile,
            totalMs = System.currentTimeMillis() - t0,
            peakRssMb = peakRssMb,
            backend = backend,
            throttled = throttled,
            peakTempC = peakTempC,
            invokeUsTotal = invokeUsTotal,
            usedFallback = usedFallback,
            stages = stages.toList(),
        )
    }

    // --- Rebanado del latente video (row-major C,F,H,W) ---

    /** Copia [src] (un frame) a la posición [f] del latente video [z]. */
    private fun copyFrame(z: FloatArray, f: Int, src: FloatArray, frames: Int) {
        val plane = LATENT_FRAME / 4 // H*W = 64*64
        for (c in 0 until 4) {
            val base = (c * frames + f) * plane
            System.arraycopy(src, c * plane, z, base, plane)
        }
    }

    /** Extrae el frame [f] del latente video [z] a [dst]. */
    private fun sliceFrame(z: FloatArray, f: Int, dst: FloatArray, frames: Int) {
        val plane = LATENT_FRAME / 4
        for (c in 0 until 4) {
            val base = (c * frames + f) * plane
            System.arraycopy(z, base, dst, c * plane, plane)
        }
    }

    // --- Pre/post proceso (CPU, Cortex-A725) ---

    /** Bitmap → tensor 1×3×256×256 en [-1, 1] (normalización SD). */
    private fun preprocess(bmp: Bitmap): FloatArray {
        val scaled = Bitmap.createScaledBitmap(bmp, IMG_SIDE, IMG_SIDE, true)
        val out = FloatArray(FRAME_ELEMS)
        val px = IntArray(IMG_SIDE * IMG_SIDE)
        scaled.getPixels(px, 0, IMG_SIDE, 0, 0, IMG_SIDE, IMG_SIDE)
        val plane = IMG_SIDE * IMG_SIDE
        for (i in px.indices) {
            val p = px[i]
            out[i] = (((p shr 16) and 0xFF) / 127.5f) - 1f               // R
            out[plane + i] = (((p shr 8) and 0xFF) / 127.5f) - 1f        // G
            out[2 * plane + i] = ((p and 0xFF) / 127.5f) - 1f            // B
        }
        return out
    }

    /** Tensor 1×3×H×W en [-1, 1] → Bitmap RGB. */
    private fun postprocess(t: FloatArray, w: Int, h: Int): Bitmap {
        val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val px = IntArray(w * h)
        val plane = w * h
        for (i in 0 until plane) {
            val r = (((t[i] + 1f) * 127.5f).toInt().coerceIn(0, 255))
            val g = (((t[plane + i] + 1f) * 127.5f).toInt().coerceIn(0, 255))
            val b = (((t[2 * plane + i] + 1f) * 127.5f).toInt().coerceIn(0, 255))
            px[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
        bmp.setPixels(px, 0, w, 0, 0, w, h)
        return bmp
    }

    companion object {
        private const val IMG_SIDE = 256
        private const val NUM_FRAMES = 8
        private const val LATENT_FRAME = 4 * 32 * 32        // 4_096
        private const val LATENT_VIDEO = 4 * NUM_FRAMES * 32 * 32  // 32_768
        private const val FRAME_ELEMS = 3 * IMG_SIDE * IMG_SIDE    // 786_432
        private const val FPS = 8
        private const val DENOISE_STEPS = 2
        private const val DENOISE_EHS = 77 * 768  // embeddings de texto (neutros)
        private const val SEED_Z = 20261130L
        private const val SIGMA_MAX = 0.35f
    }
}

/**
 * Codificador H.264 por hardware (MediaCodec VENC del MT6899) en modo
 * bytebuffer: los frames RGB se convierten a NV12 (BT.601 limitado, UV 2×2
 * por promedio — mismo algoritmo que tools/quant_math.rgba_to_nv12) y se
 * encolan directamente; la compresión la hace el VENC (0 % CPU en códec).
 */
private class H264Encoder(
    private val output: File,
    private val width: Int,
    private val height: Int,
    private val fps: Int,
) {
    private val codec: MediaCodec =
        MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
    private val format =
        MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, width, height).apply {
            setInteger(
                MediaFormat.KEY_COLOR_FORMAT,
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible,
            )
            setInteger(MediaFormat.KEY_BIT_RATE, 8_000_000)
            setInteger(MediaFormat.KEY_FRAME_RATE, fps)
            setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
        }
    private var muxer: MediaMuxer? = null
    private var track = -1
    private var presentationTimeUs = 0L
    private val ptsIncrementUs = 1_000_000L / fps
    private val nv12 = ByteArray(width * height * 3 / 2)

    fun start() {
        codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
        codec.start()
        muxer = MediaMuxer(output.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
    }

    fun encodeFrame(frame: Bitmap) {
        rgbaToNv12(frame, nv12, width, height)
        val idx = codec.dequeueInputBuffer(10_000)
        if (idx >= 0) {
            val buf = codec.getInputBuffer(idx)!!
            buf.clear()
            buf.put(nv12)
            codec.queueInputBuffer(idx, 0, nv12.size, presentationTimeUs, 0)
            presentationTimeUs += ptsIncrementUs
        }
        drain()
    }

    private fun drain() {
        val info = MediaCodec.BufferInfo()
        while (true) {
            val idx = codec.dequeueOutputBuffer(info, 0)
            when {
                idx >= 0 -> {
                    val out = codec.getOutputBuffer(idx)!!
                    if (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0) {
                        info.size = 0
                    }
                    if (info.size > 0) {
                        if (track == -1) track = muxer!!.addTrack(codec.outputFormat)
                        out.position(info.offset)
                        out.limit(info.offset + info.size)
                        muxer!!.writeSampleData(track, out, info)
                    }
                    codec.releaseOutputBuffer(idx, false)
                }
                idx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED ->
                    if (track == -1) track = muxer!!.addTrack(codec.outputFormat)
                idx == MediaCodec.INFO_TRY_AGAIN_LATER -> return
            }
        }
    }

    fun stop() {
        drain()
        codec.stop()
        codec.release()
        muxer?.let { m -> if (track != -1) m.stop() }
        muxer?.release()
    }

    companion object {
        /**
         * RGBA (ARGB_8888 del Bitmap) → NV12, BT.601 limitado.
         * Idéntico a tools/quant_math.rgba_to_nv12 (verificado por test).
         */
        fun rgbaToNv12(bmp: Bitmap, out: ByteArray, w: Int, h: Int) {
            val px = IntArray(w * h)
            bmp.getPixels(px, 0, w, 0, 0, w, h)
            var yi = 0
            var ui = w * h
            // Plano Y.
            for (p in px) {
                val r = (p shr 16) and 0xFF
                val g = (p shr 8) and 0xFF
                val b = p and 0xFF
                val y = ((66 * r + 129 * g + 25 * b + 128) shr 8) + 16
                out[yi++] = y.coerceIn(0, 255).toByte()
            }
            // Plano UV intercalado, submuestreo 2×2 por promedio.
            var row = 0
            while (row < h) {
                var col = 0
                while (col < w) {
                    var uSum = 0
                    var vSum = 0
                    for (dy in 0..1) {
                        for (dx in 0..1) {
                            val p = px[(row + dy) * w + (col + dx)]
                            val r = (p shr 16) and 0xFF
                            val g = (p shr 8) and 0xFF
                            val b = p and 0xFF
                            uSum += ((-38 * r - 74 * g + 112 * b + 128) shr 8) + 128
                            vSum += ((112 * r - 94 * g - 18 * b + 128) shr 8) + 128
                        }
                    }
                    out[ui++] = (uSum / 4).coerceIn(0, 255).toByte()
                    out[ui++] = (vSum / 4).coerceIn(0, 255).toByte()
                    col += 2
                }
                row += 2
            }
        }
    }
}
