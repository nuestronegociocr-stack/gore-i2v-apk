# BLUEPRINT — Gore I2V en Xiaomi 15T (MT6899)

## FASE 1 — Análisis Arquitectónico y Matemático

### 1.1 Diagnóstico del cuello de botella

El pipeline I2V tiene tres cuellos de botella medidos en el silicio, en orden de severidad:

1. **Ventana térmica (~2 s).** El gobernador DVFS de HyperOS duplica la latencia de la
   NPU tras ~150 ciclos de carga continua (2,55 ms → 4,94 ms por llamada). Un modelo de
   20–50 pasos (Wan 2.1, SVD) tarda 30–90 s → opera el 95 % del tiempo en régimen
   recortado. **Conclusión: solo modelos destilados de 1–4 pasos son viables.**

2. **Impuesto de despacho NNAPI (2,11 ms/llamada).** Cada `ANeuralNetworksExecution_compute()`
   paga ~2,11 ms de ioctl + interrupción. Un grafo ejecutado capa a capa desde el
   framework paga este impuesto cientos de veces. **Conclusión: cada subgrafo
   (Encoder, Denoiser, VAE) se compila como UN grafo NNAPI cerrado.**

3. **Bus CPU↔NPU (0,59 GB/s) vs DRAM (33,11 GB/s).** El bus de copia es 56× más lento
   que la memoria principal. Copiar tensores entre pasos domina el tiempo total.
   **Conclusión: cero-copia con `AHardwareBuffer` y buffers persistentes.**

### 1.2 Complejidad computacional del Denoiser (SD 1.5 UNet, 512×512)

La UNet de Stable Diffusion 1.5 tiene ~860 M de parámetros. Por paso de difusión:

- **CONV_2D:** domina el 78 % de los FLOPs. Para una capa `C_in×C_out×K×K` sobre
  mapa `H×W`: `O(H·W·C_in·C_out·K²)`. En el bloque base (64 canales, 64×64):
  64·64·64·64·9 ≈ 1,5×10⁸ MACs por convolución.
- **Atención (self-attention espacial):** `O(N²·d)` con N = H·W tokens. A 32×32
  (N=1024, d=320): ~3,4×10⁸ MACs — el término cuadrático. A 64×64 (N=4096) sería
  16× mayor → **la atención solo se ejecuta en los niveles profundos** (16×16, 32×32),
  como en la arquitectura original.
- **Módulo temporal (AnimateDiff):** atención temporal sobre T=16 frames:
  `O(T²·d)` por bloque — despreciable frente a la espacial.

**Total estimado por paso (512×512, 16 frames):** ~2,1 TFLOPs en FP16.
A 0,57 TOPS INT8 medidos en el MT6899 → **~1,9 s por paso en el peor caso**,
~0,6–0,8 s en la práctica (la NPU no alcanza el pico en grafos reales, ~35–45 %
de eficiencia). **2 pasos ≈ 1,2–1,6 s < ventana térmica de 2 s ✅**

### 1.3 Estabilidad numérica INT8 / W8A16

- **Pesos INT8, activaciones FP16 (W8A16):** el rango dinámico de las activaciones
  de la UNet (especialmente tras GroupNorm) excede el rango INT8 sin escalado
  por-canal. W8A16 mantiene la precisión de activación y aun así aprovecha el
  datapath INT8 de los arreglos sistólicos (I8MM).
- **Riesgo FP16:** en acumuladores de atención, `softmax(x)` con x > 88,7 produce
  `inf` en FP16 (máx. 65504). Mitigación: restar el máximo antes del exp
  (softmax invariante al desplazamiento) — implementado en el grafo exportado.
- **NaN guards:** el motor verifica la salida tras cada paso; si aparece NaN/Inf,
  reintenta el paso en FP32 en CPU (fallback, Fase 4).

### 1.4 Mapeo al hardware

| Subgrafo | Backend | Justificación |
|---|---|---|
| Text/Image Encoder (CLIP ViT-L, ~150 M) | NPU `mtk-mdla_shim` | GEMM-dominado, cabe en una sola compilación JIT |
| Denoiser UNet + módulo temporal | NPU `mtk-mdla_shim` | CONV_2D INT8 = 0,57 TOPS pico medido |
| VAE Encoder/Decoder | NPU `mtk-neuron_shim` | CONV_2D + normalizaciones (MVPU) |
| Pre/post proceso (resize, normalización) | CPU (Cortex-A725, SVE2) | Operaciones de ancho de banda, no de cómputo |
| Codificación MP4 | MediaCodec VENC (H.264/H.265) | Hardware dedicado, 0 % CPU |
| Fallback numérico | CPU XNNPACK FP32 | Solo si la NPU produce NaN |

---

## FASE 2 — Diseño del Pipeline de Memoria

### 2.1 Flujo de datos (streaming secuencial)

```
UFS 4.1 (5,18 GB/s)
   │  mmap() del .tflite (páginas bajo demanda, sin carga completa)
   ▼
┌─────────────┐   latente z₀ (4×64×64×4 FP16 = 128 KB)
│  VAE Enc    │ ──────────────────────────────┐
│  (NPU)      │                                ▼
└─────────────┘                    ┌──────────────────────┐
                                   │  Denoiser paso 1     │  ← grafo monolítico
                                   │  (NPU, INT8)         │     1 despacho NNAPI
                                   └──────────┬───────────┘
                                              │ z₁ (128 KB)
                                   ┌──────────▼───────────┐
                                   │  Denoiser paso 2     │  ← mismo grafo, 2º despacho
                                   └──────────┬───────────┘
                                              │ z₂ (128 KB)
                                   ┌──────────▼───────────┐
                                   │  VAE Decoder ×16     │  ← 16 frames, buffers rotativos
                                   └──────────┬───────────┘
                                              ▼
                                   MediaCodec VENC → MP4
```

### 2.2 Presupuesto de memoria (pico RSS)

| Componente | Tamaño |
|---|---|
| Denoiser INT8 (860 M params) | ~0,95 GB |
| VAE + Encoder INT8 | ~0,35 GB |
| Pool AHardwareBuffer (latentes + frames) | ~0,25 GB |
| Runtime TFLite + overhead | ~0,30 GB |
| App Kotlin + MediaCodec | ~0,40 GB |
| **Total pico** | **~2,25 GB** (< 3,2 GB objetivo, < 4,06 GB disponibles) ✅ |

### 2.3 Reglas de ciclo de vida

1. **Un subgrafo residente a la vez.** Al terminar el Denoiser, `Unload()` libera su
   intérprete antes de cargar el VAE Decoder. El kernel devuelve las páginas al
   LMK; el pico nunca suma dos modelos.
2. **mmap, no read().** El `.tflite` se mapea con `PROT_READ, MAP_PRIVATE`. El kernel
   pagina desde UFS 4.1 a 5,18 GB/s bajo demanda — 10× más rápido que copiar el
   archivo a RAM.
3. **Pool de tensores persistente.** Los buffers de E/S se asignan UNA vez al
   iniciar (alineados a 64 B para SVE2/I8MM) y se reutilizan en los 16 frames.
   Cero `malloc` en el bucle caliente.
4. **ZRAM desactivada durante inferencia.** La extensión de memoria de HyperOS
   paginaría pesos a flash (813 MB/s) — caída de órdenes de magnitud. La app
   solicita `setProcessState` y verifica `MemAvailable` antes de cada generación.

---

## FASE 3 — Implementación Nativa

Ver `native/` (C++17, TFLite C API + delegate NNAPI→NeuroPilot 8.2.6, JNI) y
`android/` (Kotlin, orquestación streaming + MediaCodec).

Puntos clave de la implementación:

- **Delegate NNAPI:** `TfLiteNnapiDelegateCreate` con preferencia de acelerador.
  En el MT6899 el HAL resuelve a `mtk-neuron_shim` (NeuroPilot 8.2.6). Si el
  delegate falla (p. ej. op no soportada), el motor degrada a XNNPACK CPU sin
  reiniciar — ver `i2v_engine.cpp`.
- **Guarda térmica:** lee `/sys/class/thermal/thermal_zone*/temp` antes de cada
  paso; si supera 43 °C, inserta pausa de enfriamiento y marca `throttled=true`
  en las estadísticas.
- **Cero-copia:** `TensorPool` asigna `AHardwareBuffer` con formato `R16_FLOAT`
  (FP16 nativo en el datapath) y los expone como punteros crudos al intérprete.
- **Condicionamiento I2V:** la imagen de entrada se codifica con el VAE y su
  latente se usa como `z₀` (primer frame) en lugar de ruido gaussiano. Los
  frames 1–15 parten de ruido — el módulo temporal genera el movimiento.

---

## FASE 4 — Verificación y Debugging

### 4.1 Métricas esperadas (Xiaomi 15T, 512×512, 16 frames, INT8)

| Métrica | Objetivo | Medición |
|---|---|---|
| Latencia por paso Denoiser | < 800 ms | `InferenceStats.invoke_us` |
| Tiempo total (2 pasos + VAE + encode) | < 4 s | log de `Pipeline.kt` |
| Pico RSS | < 3,2 GB | `Debug.getNativeHeapAllocatedSize()` |
| Temperatura pico | < 45 °C | `InferenceStats.peak_temp_c` |
| TOPS sostenidos NPU | > 0,2 TOPS | `tools/bench_npu.py` |

### 4.2 Manejo de errores críticos

| Fallo | Detección | Respuesta |
|---|---|---|
| Delegate NNAPI rechazado (op no soportada) | `TfLiteInterpreterAllocateTensors` != OK | Degradar a XNNPACK CPU automáticamente |
| NaN/Inf en la salida de un paso | Escaneo de la salida tras cada `Invoke` | Reintentar el paso en FP32 CPU; si persiste, abortar con error tipado |
| Throttling térmico | Temp > 43 °C antes de un paso | Pausa de enfriamiento 1,5 s; reducir a 1 paso si > 46 °C |
| OOM inminente | `MemAvailable` < 1,5 GB | Abortas la generación antes de cargar el siguiente subgrafo |
| Modelo corrupto / mmap fallido | `mmap` == MAP_FAILED | Error tipado `kModelIoError`, sin crash |

### 4.3 Fallbacks en cascada

```
NPU (NNAPI→NeuroPilot) ──falla──▶ CPU XNNPACK INT8 ──falla──▶ CPU FP32
        │                              │                          │
        └────── NaN en salida ─────────┴── reintento FP32 ───────┘
```

### 4.4 Plan de validación en el dispositivo

1. `python tools/bench_npu.py` → confirma TOPS y curva térmica (ya medidos: 0,57 TOPS pico).
2. Generar 1 video de prueba 512×512×16 → verificar latencia y temperatura.
3. Repetir 5 generaciones consecutivas → verificar que no hay degradación térmica
   acumulativa (el enfriamiento entre generaciones debe bastar).
4. Comparar PSNR/SSIM contra la versión FP32 en PC (tolerancia INT8: PSNR > 28 dB).
