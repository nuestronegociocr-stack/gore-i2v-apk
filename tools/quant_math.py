#!/usr/bin/env python3
"""
quant_math.py — Núcleo matemático determinista de Gore I2V (sin dependencias
pesadas: solo numpy). Usado por tools_convert_to_tflite.py y tools_bench_npu.py,
y verificado por tools/test_quant_math.py.

Contenido:
  1. Contrato tensorial del pipeline I2V (16 frames @ 512x512, VAE /8).
  2. Contadores analíticos de MACs/GOPs por subgrafo.
  3. Cuantización simétrica (INT8/INT16) y SQNR.
  4. Calibración por divergencia KL (algoritmo estilo TFLite).
  5. Presupuesto de despachos dentro de la ventana térmica.
  6. Conversión RGBA→NV12 (BT.601 limitado) — referencia del puerto Kotlin.
"""
from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------------------
# 1. Contrato tensorial (orden de tensores aplanados = row-major N,C,F,H,W)
# ---------------------------------------------------------------------------
IMG_SHAPE = (1, 3, 256, 256)          # VAE-Entrada: RGB en [-1, 1]
LATENT_FRAME_SHAPE = (1, 4, 32, 32)   # latente por frame (VAE /8)
LATENT_VIDEO_SHAPE = (1, 4, 8, 32, 32)  # latente video (C,F,H,W) — 8 frames × 32×32:
#   la atención espacial materializa matrices (heads, tokens, tokens): a 512²
#   cada bestia pesa 4.3 GB y el teléfono muere (lmkd) aunque sean 8 frames;
#   a 256² pesan ~134 MB → arena ~0.7 GB y todo corre ~4× más rápido.
FRAME_SHAPE = (1, 3, 256, 256)        # VAE-Salida por frame

IMG_ELEMS = int(np.prod(IMG_SHAPE))             # 786_432
LATENT_FRAME_ELEMS = int(np.prod(LATENT_FRAME_SHAPE))  # 16_384
LATENT_VIDEO_ELEMS = int(np.prod(LATENT_VIDEO_SHAPE))  # 131_072
FRAME_ELEMS = int(np.prod(FRAME_SHAPE))         # 786_432

NUM_FRAMES = 8
FPS = 8
VAE_FACTOR = 8
SEED_Z = 20261130          # semilla determinista del ruido temporal
SIGMA_MAX = 0.35           # σ_T del scheduler destilado (2 pasos)


def validate_tensor_contract() -> None:
    """Verifica la coherencia dimensional del contrato. Lanza AssertionError."""
    b, c, h, w = IMG_SHAPE
    assert h % VAE_FACTOR == 0 and w % VAE_FACTOR == 0, "H/W deben ser múltiplos de 8"
    assert LATENT_FRAME_SHAPE == (b, 4, h // VAE_FACTOR, w // VAE_FACTOR)
    assert LATENT_VIDEO_SHAPE == (b, 4, NUM_FRAMES, h // VAE_FACTOR, w // VAE_FACTOR)
    assert FRAME_SHAPE == IMG_SHAPE
    assert LATENT_VIDEO_ELEMS == LATENT_FRAME_ELEMS * NUM_FRAMES


# ---------------------------------------------------------------------------
# 2. MACs / GOPs (FMA = 2 OPs)
# ---------------------------------------------------------------------------
def conv2d_ops(cin: int, cout: int, hw: int, k: int = 3) -> int:
    """OPs de CONV_2D cuadrada k×k, stride 1, salida hw×hw."""
    return 2 * cin * cout * hw * hw * k * k


def bench_conv_stack_ops(layers: int = 4, cin: int = 64, cout: int = 64,
                         hw: int = 64, k: int = 3) -> int:
    """OPs exactos del grafo sintético de bench_npu.py (CONV apiladas)."""
    return layers * conv2d_ops(cin, cout, hw, k)


# Constantes verificadas (ver test_quant_math.py):
#   1 CONV 3x3 64→64 @64x64 = 150_994_944 MACs = 0.302 GOPs
#   4 CONVs apiladas         = 1.208 GOPs (referencia del blueprint)
BENCH_CONV_LAYERS = 4
BENCH_GOPS = bench_conv_stack_ops(BENCH_CONV_LAYERS) / 1e9  # 1.207959552

# Conteo analítico del pipeline completo (SD1.5 UNet ≈ 0.86 GMACs/frame @64×64
# latente; +15 % por atención temporal de 16 frames; VAE-Enc 0.34 GMACs,
# VAE-Dec ≈ 0.35 GMACs/frame).
UNET_2D_GMACS = 0.860
TEMPORAL_FACTOR = 1.15
VAE_ENC_GMACS = 0.340
VAE_DEC_GMACS_PER_FRAME = 0.350
DENOISE_STEPS = 2


def pipeline_gops(num_frames: int = NUM_FRAMES) -> dict:
    """GOPs totales del pipeline I2V (2 ops/MAC)."""
    gmacs_denoise = UNET_2D_GMACS * TEMPORAL_FACTOR * num_frames * DENOISE_STEPS
    gmacs_vae = VAE_ENC_GMACS + VAE_DEC_GMACS_PER_FRAME * num_frames
    gmacs = gmacs_denoise + gmacs_vae
    return {"gmacs": gmacs, "gops": 2 * gmacs,
            "gmacs_denoise": gmacs_denoise, "gmacs_vae": gmacs_vae}


# ---------------------------------------------------------------------------
# 3. Cuantización simétrica y SQNR
# ---------------------------------------------------------------------------
def symmetric_quantize(x: np.ndarray, bits: int = 8,
                       per_channel: bool = False):
    """Cuantización simétrica uniforme. Devuelve (x_q, scale)."""
    qmax = 2 ** (bits - 1) - 1
    if per_channel and x.ndim >= 2:
        amax = np.max(np.abs(x), axis=tuple(range(1, x.ndim)), keepdims=True)
    else:
        amax = np.max(np.abs(x))
    scale = np.maximum(amax, 1e-12) / qmax
    x_q = np.round(x / scale) * scale
    return x_q, scale


def sqnr_db(x: np.ndarray, x_q: np.ndarray) -> float:
    """SQNR en dB: 10·log10(P_señal / P_error)."""
    noise = float(np.mean((x - x_q) ** 2))
    signal = float(np.mean(x ** 2))
    return 10.0 * math.log10(signal / max(noise, 1e-30))


# ---------------------------------------------------------------------------
# 4. Calibración por divergencia KL (algoritmo estilo TFLite)
#    Minimiza KL(ref ‖ cuantizado) sobre umbrales candidatos. Es el objetivo
#    correcto de calibración (no el MSE): recorta masa outlier extrema para
#    mejorar la fidelidad DISTRIBUTIVA de la masa central.
# ---------------------------------------------------------------------------
def kl_calibrate(x: np.ndarray, num_bits: int = 8, num_bins: int = 2048,
                 num_candidates: int = 80) -> dict:
    """
    Devuelve {"clip": umbral óptimo, "kl": KL mínima, "kl_amax": KL con amax}.
    x: tensor de calibración (1D o ND; se usa |x|).
    """
    ax = np.abs(x).ravel()
    amax = float(ax.max())
    if amax == 0.0:
        return {"clip": 0.0, "kl": 0.0, "kl_amax": 0.0}
    hist, edges = np.histogram(ax, bins=num_bins, range=(0.0, amax))
    hist = hist.astype(np.float64)
    total = hist.sum()
    levels = 2 ** num_bits - 1  # niveles de cuantización efectivos (simétrico)

    def kl_at_threshold(idx: int) -> float:
        """KL(ref ‖ quant) con los bins [0, idx) re-cuantizados a `levels`."""
        if idx < 2:
            return math.inf
        ref = hist[:idx].copy()
        out_mass = hist[idx:].sum()
        ref[-1] += out_mass          # la cola outlier colapsa en el último bin
        if ref.sum() == 0:
            return math.inf
        ref /= ref.sum()
        # Proyección uniforme a `levels` grupos (suma de masa por grupo),
        # expandida de vuelta a idx bins con masa uniforme dentro del grupo.
        groups = np.array_split(np.arange(idx), min(levels, idx))
        expanded = np.zeros_like(ref)
        for g in groups:
            expanded[g] = ref[g].sum() / len(g)
        m = (ref > 0) & (expanded > 0)
        return float(np.sum(ref[m] * np.log(ref[m] / expanded[m])))

    # Candidatos: cuantiles altos de la masa de |x|.
    cdf = np.cumsum(hist)
    candidates = np.linspace(0.90, 0.9999, num_candidates)
    best_idx, best_kl = num_bins, math.inf
    for frac in candidates:
        idx = int(np.searchsorted(cdf, frac * total))
        idx = min(max(idx, 2), num_bins)
        kl = kl_at_threshold(idx)
        if kl < best_kl:
            best_kl, best_idx = kl, idx

    kl_amax = kl_at_threshold(num_bins)
    return {"clip": float(edges[min(best_idx, num_bins - 1)]),
            "kl": best_kl, "kl_amax": kl_amax}


# ---------------------------------------------------------------------------
# 5. Presupuesto térmico
# ---------------------------------------------------------------------------
def dispatch_budget(thermal_window_s: float = 2.0,
                    dispatch_ms: float = 2.11) -> int:
    """Nº máximo de llamadas compute() dentro de la ventana térmica."""
    return int(thermal_window_s * 1000.0 / dispatch_ms)


# ---------------------------------------------------------------------------
# 6. RGBA→NV12 (BT.601 limitado, UV submuestreado 2×2 por promedio)
#    Referencia exacta del puerto Kotlin Pipeline.rgbaToNv12().
# ---------------------------------------------------------------------------
def rgba_to_nv12(px: np.ndarray) -> np.ndarray:
    """
    px: uint8 (H, W, 3) RGB. Devuelve uint8 (H*W*3//2,) en NV12:
    plano Y (H*W) + UV intercalado (H*W/2), H y W pares.
    """
    assert px.ndim == 3 and px.shape[2] == 3
    h, w, _ = px.shape
    assert h % 2 == 0 and w % 2 == 0
    r = px[:, :, 0].astype(np.int32)
    g = px[:, :, 1].astype(np.int32)
    b = px[:, :, 2].astype(np.int32)
    y = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16
    u = ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128
    v = ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128
    y = np.clip(y, 0, 255).astype(np.uint8)

    u2 = u.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    v2 = v.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    uv = np.empty((h // 2, w), dtype=np.uint8)
    uv[:, 0::2] = np.clip(u2, 0, 255).astype(np.uint8)
    uv[:, 1::2] = np.clip(v2, 0, 255).astype(np.uint8)
    return np.concatenate([y.ravel(), uv.ravel()])
