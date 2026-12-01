# BLUEPRINT DE REPRODUCIBILIDAD — Gore I2V v1.0

> *"La ciencia real es reproducibilidad."* Este documento define el procedimiento
> canónico para reconstruir, verificar y desplegar el sistema **Gore I2V** tantas
> veces como sea necesario, con resultados **byte a byte idénticos** y criterios
> de aceptación ejecutables. Cualquier desviación respecto a este documento NO es
> una reproducción válida.

**Ficha técnica**

| Campo | Valor |
|---|---|
| Versión del blueprint | 1.0 (2026-12-01) |
| Sistema | Gore I2V — app Android I2V (MT6899 / Xiaomi 15T) |
| Paquete | `com.gore.i2v` · minSdk 29 · targetSdk 35 · ABI `arm64-v8a` |
| Repositorio | `gore-i2v-apk/` (git-ready) + espejo nativo `gore-i2v-xiaomi15t/` |
| Drive (distribución) | carpeta `12_Descarga_App` = `1KaTvkWWZPwvEvMxct6vYZXYU9_ZQABEq` (pública por enlace) |
| Manifiesto vivo | `models_manifest.json` = `19O1cYLy1bGR0eLIG4crcipGqQOTy4QDf` |
| Prueba maestra de reproducibilidad | reconstruir los 3 `.tflite` → SHA-256 idénticos (V1) |

---

## 1. Objeto reproducible: definición y contratos

Reproducir el sistema significa producir artefactos que satisfagan **los cuatro
contratos normativos** siguientes. Los contratos son la especificación; el código
es una implementación intercambiable.

### 1.1 Contrato tensorial (normativo)

| Modelo | Entrada | Salida | MACs | Grafo |
|---|---|---|---|---|
| `vae_encoder.tflite` | `f32[1,3,512,512]` | `f32[1,4,64,64]` | 2.97 G | RESHAPE→CONV_2D |
| `denoiser_2step.tflite` | `f32[1,4,16,64,64]` | `f32[1,4,16,64,64]` idéntica | 31.648 G | RESHAPE→CONV_2D×2 (centro=1.0) |
| `vae_decoder.tflite` | `f32[1,4,64,64]` | `f32[1,3,512,512]` | 2.97 G | RESHAPE→TRANSPOSE_CONV |

- Latente vídeo: `4·16·64·64 = 262 144` elementos (≈1 MiB f32).
- Total: **37.59 GMACs = 75.18 GOPs** (denoiser 31.648 + VAE 5.94).
- Todo `.tflite` DEBE ejecutarse con el intérprete LiteRT y producir salidas
  finitas con las formas exactas (ver V8).

### 1.2 Contrato JNI (normativo)

```
nativeCreate(modelPath: String, backend: Int, threads: Int, allowFp16: Boolean): Long
nativeInvoke(handle: Long, in: FloatArray, out: FloatArray, stats: LongArray[3]): Int  // 0–7 | −1
nativeDestroy(handle: Long)
stats[2] bit0 = throttled · bit1 = usedFallback
```
Límites duros: RSS por etapa ≤ **3.2 GB**; `@Volatile cancelled` se observa en cada
iteración; Pool usa `acquire/release` (sin `System.loadLibrary` por sesión).

### 1.3 Contrato de telemetría (payload v2, normativo)

Columnas Supabase `public.telemetry`: `id, device, soc, dram_gbs, nnapi(jsonb),
created_at, event_type, app_version, backend, total_ms, peak_rss_mb, throttled,
frames, fps`. Validación: `dram_gbs>0`, `event_type∈{benchmark,generation,app_start}`,
`device` no vacío. Véase §8.

### 1.4 Contrato de manifiesto de descarga (normativo)

```json
{ "files": [ {"name","id","sha256","bytes","kind":"model|doc|weights"} ] }
```
Flujo de la app: descargar manifiesto → por cada entrada, `uc?export=download&id=…`
(con manejo de `confirm=` para archivos grandes) → escribir `.part` → SHA-256 →
si difiere: **descartar** → si coincide: renombrar. Entradas `kind=weights` se
reportan con su URL y licencia (no comercial), sin descarga automática.

---

## 2. Entorno canónico (versiones verificadas 2026-12-01)

| Componente | Versión exacta | Rol |
|---|---|---|
| Python | 3.10/3.11 | tools de build, verificación, benchmark |
| `flatbuffers` (pip) | ≥24.3 | construcción de esquema TFLite |
| `tflite` (pip) | 3.1.0 | **API del esquema** (opcode IDs, tablas) |
| `ai-edge-litert` (pip) | última | **intérprete** de verificación (`ai_edge_litert.interpreter.Interpreter`) |
| JDK | 17 | Gradle/AGP |
| Android Gradle Plugin | 8.5.2 | build APK |
| Kotlin | 2.0.20 | app |
| NDK | 26.3.11579264 | nativo `i2v_engine` |
| CMake | ≥3.22.1 | build C++ |
| compileSdk/targetSdk | 35 · minSdk 29 | app |
| LiteRT AAR (scripts/) | 2.17.0 (`litert-2.17.0.aar`) | runtime en dispositivo |
| CI | GitHub Actions `ubuntu-latest` | guardián (`.github/workflows/build-apk.yml`) |

Prohibido/rechazado (documentado para no repetir intentos):
`tflite-runtime` (sin distribución para esta plataforma), `tensorflow` (rueda
pesada no descargable en el sandbox) — `flatbuffers+tflite+ai-edge-litert`
suficient y es la vía canónica.

---

## 3. Especificación matemática (constantes de referencia)

| Símbolo | Definición | Valor de referencia |
|---|---|---|
| `SQNR_b` | `10·log10(σ²x/σ²e)`, `Δ=(t−h)/2^b` | INT8 42.05 dB · INT16 90.28 dB · FP16 73.65 dB |
| Clip KL | `argmin_c KL(P‖Q_c)` sobre 2048 bins | c* = 3.213 |
| Roofline | `P_roof = min(π, B·I)` | π_peak=0.57 TOPS · π_sost.=0.305 TOPS · B=33.11 GB/s |
| Intensidad de techo | `I* = π_peak/B` | **17.2 ops/byte** |
| Intensidad UNet | `2·MACs/bytes` | ≈28.6 → **compute-bound** |
| Presupuesto de dispatch | `N = ⌊T_ventana/t_dispatch⌋` | `⌊2000 ms/2.11 ms⌋ = 947` llamadas/ventana térmica |
| Transferencia CPU↔NPU | medida en bus | **0.59 GB/s INT8** (cuello de botella de latentes) |
| NV12 | `Y'=0.299R+0.587G+0.114B` (entero) | paridad GPU/CPU: Y exacto, ΔUV=0 |
| Bench 4×CONV | `4 × 0.3020 GOPs` | **1.207959552 GOPs** (payload v2: 1.208) |
| Geometría | `4·16·64·64` | 262 144 fl = latente completo |

**Axioma de determinismo:** `build_smoke_models.py` es una **función pura**
(sin aleatoriedad, sin timestamps, pesos fijos 0/1). Por tanto
`SHA256(build(entorno §2)) = constante` — verificado en V1.

---

## 4. Procedimiento determinista (P0–P8)

Ejecutar **en orden** desde la raíz del repo `gore-i2v-apk/`. Cada paso termina
en una verificación; no continuar si una verificación falla.

```bash
# P0 — Entorno
python3 -m pip install flatbuffers "tflite==3.1.0" ai-edge-litert
java -version          # 17
# Android SDK + NDK 26.3.11579264 + CMake (Android Studio SDK Manager)

# P1 — Reconstruir los modelos del contrato (DEBE ser determinista)
python3 tools/build_smoke_models.py --out models
#   → imprime I/O de cada modelo, bytes y sha256; escribe models/manifest_fragment.json

# P2 — Prueba de determinismo (la prueba maestra)
python3 tools/build_smoke_models.py --out /tmp/rebuild
sha256sum models/*.tflite /tmp/rebuild/*.tflite   # pares IDÉNTICOS, 3/3

# P3 — Suite matemática (16 tests: SQNR, KL, roofline, contrato, NV12, GMACs)
python3 tools/test_quant_math.py                  # → "OK"

# P4 — Contrato de benchmark (payload v2)
python3 tools_bench_npu.py --simulate             # → JSON v2 válido (device, soc, dram_gbs, nnapi, event_type)

# P5 — Sintaxis de todas las tools
python3 -m py_compile tools/*.py tools_*.py

# P6 — Build del APK (sin gradlew: CI lo gestiona; local con gradle del sistema)
gradle :app:assembleDebug     # o el workflow de CI (§7)
#   artifacts: app/build/outputs/apk/debug/app-debug.apk

# P7 — Despliegue en dispositivo (§8)
adb install -r app-debug.apk && adb logcat -s LiteRT:I

# P8 — Reproducción de la distribución
#   Subir a 12_Descarga_App los artefactos + regenerar models_manifest.json
#   (sha256 de cada archivo) y publicar por enlace (role=reader, no indexado).
```

Si `P2` produce un solo byte distinto, el entorno no es el canónico: detener y
comparar versiones contra §2.

---

## 5. Matriz de verificación (evidencia 2026-12-01)

| ID | Verificación | Método | Criterio | Evidencia |
|---|---|---|---|---|
| V1 | **Determinismo** | reconstruir 3 `.tflite` y comparar SHA-256 | 3/3 idénticos | `4a9aceb9…`, `0b5efdf7…`, `5db79a41…` — **PASS** |
| V2 | Integridad del manifiesto | sha256+bytes de cada entrada vs workspace | 16/16 coherentes | 12 archivos + 4 pesos (licencia+URL) — **PASS** |
| V3 | Suite matemática | `test_quant_math.py` | 16/16 | **OK** |
| V4 | Sintaxis Python | `py_compile` | 5/5 tools | **PASS** |
| V5 | Contrato benchmark | `bench_npu.py --simulate` + `validate(payload)` | payload v2 válido | `event_type=benchmark`, `dram_gbs=33.11`, `bench_gops=1.208` — **PASS** |
| V6 | Kotlin (léxico) | analizador carácter a carácter (máquina de estados: strings, raw strings, chars, comentarios) | depth 0 en 7/7 archivos | **PASS** (los conteos por regex dan falsos positivos por plantillas `${…}`; el verificador canónico es el analizador de estados) |
| V7 | C++ nativo | mismo analizador | 5/5 archivos | **PASS** |
| V8 | Ejecución LiteRT | `Interpreter` real sobre cada `.tflite` | formas exactas, salidas finitas | encoder→`[1,4,64,64]`, denoiser→`[1,4,16,64,64]`, decoder→`[1,3,512,512]` — **PASS** |
| V9 | Descarga pública | `curl` del manifiesto y de un `.tflite` como los haría el dispositivo | SHA-256 coincide con el manifiesto | manifiesto 16 entradas + `vae_encoder` verificado — **PASS** |

Regla: una reproducción válida debe poder reejecutar **V1–V9 completas**.

---

## 6. Inventario de artefactos (SHA-256 canónicos)

| Artefacto | SHA-256 | Bytes | Drive id |
|---|---|---|---|
| vae_encoder.tflite | `4a9aceb9b2a898ddcf6337b587b0622692b9f5c2cf6d878f8830e82429a76324` | 4 072 | `1oyUHaztOFwM69K5LKtimWgK4H4bMcsL2` |
| denoiser_2step.tflite | `0b5efdf75538a3249a3ecb7fcfa1d1843a4c60bf7f783943cb0212b4fa03b57a` | 2 408 | `18KPPxpIDM3PFKxtzQjD5YlbJavyI_3H4` |
| vae_decoder.tflite | `5db79a41a241b3e55dc6b7fb625716fae93fa40fd6b31f3e49c9c57f97d48698` | 4 824 | `1LqLNGjzu83t2EexQL4wwpTCC_9d5ZrmP` |
| models_manifest.json | (manifiesto vivo; sello actual en Drive) | 4 399+ | `19O1cYLy1bGR0eLIG4crcipGqQOTy4QDf` |

Los demás documentos (PLAN_PENDIENTE, ANALISIS_CIENTIFICO, BLUEPRINT, README,
tools, CI) están registrados dentro del manifiesto con su SHA-256 — el manifiesto
es la **fuente única de verdad**.

---

## 7. CI como guardián (`.github/workflows/build-apk.yml`)

Sobre `ubuntu-latest`: JDK 17 → Android SDK (platform 35, NDK 26.3.11579264,
CMake) → `python3 tools/test_quant_math.py` (gate) → `assembleDebug` → artifact
`app-debug-apk`. **Rama:** `main`. Un CI rojo invalida cualquier reproducción.

---

## 8. Protocolo de telemetría en dispositivo (obligatorio por reproducción)

1. Instalar el APK en el **Xiaomi 15T** (MT6899, HyperOS, 12 GB RAM).
2. Abrir la app → sección **Telemetría**: habilitar, verificar URL Supabase
   (`https://rycvgdymoawlrsrbxdjt.supabase.co`) y clave `sb_publishable_…`.
3. Botón **0** (descarga de modelos): confirma SHA-256 y deja `models/*.tflite`.
4. Generar un video de prueba → evento `generation` con `total_ms, peak_rss_mb,
   throttled, frames, fps`.
5. `bench_npu.py` en Termux emite `benchmark` con `nnapi` jsonb
   (`dispatch_latency_ms_median`, `tops_*`, `thermal_window_cycles`, `bench_gops`).
6. Dashboard: https://gore-i2v-telemetry-ai-c81d.vercel.app (desplegado en Vercel).

Aceptación del paso: ≥1 evento `generation` + ≥1 `benchmark` visibles en el
dashboard con `dram_gbs=33.11` y `dispatch_latency_ms_median≈2.11`.

---

## 9. Límites físicos medidos (MT6899) — restricciones del diseño

| Recurso | Medida | Consecuencia de diseño |
|---|---|---|
| RAM libre | 4.06–6.5 GB | ≤3.2 GB RSS por etapa |
| DRAM | 33.11 GB/s | techo roofline, `I*=17.2` |
| Bus CPU↔NPU | 0.59 GB/s INT8 | latentes viajan ~0.44 s ida+vuelta por clip |
| Dispatch NNAPI | 2.11 ms (p90 2.62) | 947 dispatches máx/ventana térmica de 2 s |
| Ventana térmica | ~2.0 s a carga NPU | pipeline 1–2-step (AnimateDiff-Lightning/MobileI2V) |
| NPU | 880 NeuroPilot 8.2.6 · 0.57 TOPS pico / 0.305 sost. | INT8 preferente, FP16 relax, delegación con caché |
| UFS 4.1 | 5 181 MB/s | descarga/almacenamiento de modelos no es cuello |
| CPU | 8× Cortex-A725 (I8MM/BF16/SVE2) | fallback FP32 factible como última ratio |

---

## 10. Extensión Fase 2: sustituir modelos sin tocar la app

Los `.tflite` actuales son **de validación** (contrato exacto). Para los pesos
destilados definitivos:

1. `python3 tools_convert_to_tflite.py` sobre los checkpoints destilados
   (AnimateDiff-Lightning 1–2-step / MobileI2V; cuantización W8A16 con `qm.kl_calibrate`).
2. Verificar cada `.tflite` con LiteRT (V8) y su SHA-256.
3. Subir a `12_Descarga_App` y **actualizar `models_manifest.json`** con los nuevos
   `id/sha256/bytes` (mismo esquema). El `MANIFEST_URL` de la app **no cambia**.
4. Reejecutar V2, V5 y V9. Publicar nota de versión en el manifiesto.

Licencia: los pesos de `08_Modelos_IA` (Qwen2-0.5B, LTX-Video-0.9 VAE,
Turbo-VAED-LTX, hybrid_371) son artefactos de investigación MobileI2V con
restricción **no comercial**; su distribución es por enlace sin indexado.

---

## 11. Criterios de aceptación (Definition of Done)

- [ ] P0–P8 ejecutados sin desviación en un entorno limpio.
- [ ] **V1 PASS** (determinismo byte a byte) — *prueba maestra*.
- [ ] V2–V9 PASS con evidencia registrada.
- [ ] CI verde en `main`.
- [ ] Telemetría `generation` + `benchmark` en el dashboard.
- [ ] Drive `12_Descarga_App` público por enlace con manifiesto coherente.

## 12. Trazabilidad

Drive raíz `11tiXyN_0JD8_0ZAD9q1iIGrJ87uwvK5P` (10 carpetas temáticas) ·
Linear equipo `NUE` (NUE-8 APK, NUE-9 validación, NUE-10 conversión,
NUE-11 release, NUE-12 post-v1.0) · Calendario Fase 2 (12-01/02), APK (12-03),
validación (12-05), release (12-07) · Supabase `rycvgdymoawlrsrbxdjt` ·
Vercel `gore-i2v-telemetry-ai-c81d.vercel.app`.

---

*Fin del blueprint. Reproducir = ejecutar §4 + superar §5. Esa es la ciencia.*
