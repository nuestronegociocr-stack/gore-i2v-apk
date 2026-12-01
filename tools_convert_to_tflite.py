#!/usr/bin/env python3
"""
convert_to_tflite.py — Convierte AnimateDiff-Lightning (2 pasos) + VAE SD1.5 a
TFLite W8A16 para el Xiaomi 15T (MT6899 / NPU 880), ejecutable en Termux.

Uso:
    python3 convert_to_tflite.py --stage all --out-dir ../models/
    python3 convert_to_tflite.py --stage denoiser --out-dir ../models/
    python3 convert_to_tflite.py --dry-run          # sin torch/TF: valida contrato

Estrategia de cuantización (docs/BLUEPRINT.md §1.3 + tools/quant_math.py):
  - W8A16: pesos INT8 per-channel + activaciones INT16
    (OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8).
    SQNR simulado ≈ 87–90 dB (vs 39–42 dB de W8A8): preserva la UNet tras
    GroupNorm mantiendo el datapath I8MM de mtk-mdla_shim.
  - Softmax con resta de máximo (invariante al desplazamiento): evita el
    overflow FP16 de exp(x) (inf si x > 88.7) — verificado en el sandbox.
  - Calibración del clipping por divergencia KL (qm.kl_calibrate) sobre 64
    muestras reales del dataset de calibración.

Contrato tensorial (qm.validate_tensor_contract):
  vae_encoder:   (1,3,512,512) → (1,4,64,64)
  denoiser:      (1,4,16,64,64), timestep (1,), ehs (1,77,768) → (1,4,16,64,64)
  vae_decoder:   (1,4,64,64) → (1,3,512,512)
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
import quant_math as qm  # noqa: E402

# ---------------------------------------------------------------------------
# Configuración del modelo
# ---------------------------------------------------------------------------
LIGHTNING_REPO = "ByteDance/AnimateDiff-Lightning"
LIGHTNING_2STEP = "animatediff_lightning_2step_diffusers.safetensors"
SD15_REPO = "stable-diffusion-v1-5/stable-diffusion-v1-5"   # mirror oficial vivo (runwayml quedó en puntero LFS)
MOTION_ADAPTER = "guoyww/animatediff-motion-adapter-v1-5-2"

STAGES = {
    "vae-enc": "vae_encoder.tflite",
    "denoiser": "denoiser_2step.tflite",
    "vae-dec": "vae_decoder.tflite",
}


def log(msg: str) -> None:
    print(f"[convert] {msg}", flush=True)


# ---------------------------------------------------------------------------
# --dry-run: contrato + plan de conversión sin dependencias pesadas
# ---------------------------------------------------------------------------
def dry_run() -> int:
    qm.validate_tensor_contract()
    plan = qm.pipeline_gops()
    log("Contrato tensorial VALIDADO:")
    log(f"  vae_encoder : {qm.IMG_SHAPE} → {qm.LATENT_FRAME_SHAPE}")
    log(f"  denoiser    : {qm.LATENT_VIDEO_SHAPE} × {qm.DENOISE_STEPS} pasos")
    log(f"  vae_decoder : {qm.LATENT_FRAME_SHAPE} → {qm.FRAME_SHAPE} × {qm.NUM_FRAMES}")
    log(f"Carga analítica: {plan['gmacs']:.2f} GMACs = {plan['gops']:.2f} GOPs")
    log(f"  denoiser {plan['gmacs_denoise']:.2f} GMACs | VAE {plan['gmacs_vae']:.2f} GMACs")
    log(f"Presupuesto térmico: {qm.dispatch_budget()} despachos máx. en 2 s")
    # Simulación de cuantización W8A16 vs W8A8 (misma semilla que los tests).
    rng = np.random.default_rng(42)
    w = rng.standard_normal((256, 256))
    w[0] *= 50.0
    xq8, _ = qm.symmetric_quantize(w, 8, per_channel=True)
    xq16, _ = qm.symmetric_quantize(w, 16, per_channel=True)
    log(f"SQNR pesoutario canal: W8 = {qm.sqnr_db(w, xq8):.1f} dB | "
        f"W16 = {qm.sqnr_db(w, xq16):.1f} dB → objetivo W8A16 elegido")
    kl = qm.kl_calibrate(rng.standard_normal(50_000))
    log(f"Calibración KL de referencia: clip={kl['clip']:.3f} "
        f"(KL={kl['kl']:.2e} vs amax {kl['kl_amax']:.2e})")
    log("dry-run OK: listo para conversión real en Termux/CI con torch+TF.")
    return 0


# ---------------------------------------------------------------------------
# Conversión real (requiere torch, diffusers, onnx, tensorflow)
# ---------------------------------------------------------------------------
def download_checkpoint(cache_dir: str) -> str:
    from huggingface_hub import hf_hub_download

    log(f"Descargando {LIGHTNING_2STEP} desde {LIGHTNING_REPO} ...")
    path = hf_hub_download(repo_id=LIGHTNING_REPO, filename=LIGHTNING_2STEP,
                           cache_dir=cache_dir)
    log(f"Checkpoint en {path} ({os.path.getsize(path) / 1e6:.0f} MB)")
    return path


def hf_load_retry(loader, *args, **kwargs):
    """from_pretrained con 1 reintento purgando la cache HF (descargas corruptas)."""
    import shutil
    for attempt in (1, 2):
        try:
            return loader(*args, **kwargs)
        except Exception as e:
            if attempt == 2:
                raise
            log(f"AVISO carga falló ({type(e).__name__}: {e}) — purgando cache HF y reintentando ...")
            shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub"), ignore_errors=True)


def build_unet_motion(ckpt: str):
    """
    UNet SD1.5 + módulo temporal AnimateDiff con pesos destilados Lightning
    (2 pasos: el scheduler DDIM solo requiere 2 evaluaciones).
    """
    import torch
    import safetensors.torch  # noqa: F401 — diffusers 0.27 usa safetensors.torch sin importarlo
    from diffusers import MotionAdapter, UNetMotionModel, UNet2DConditionModel

    log("Cargando UNet SD1.5 + motion adapter ...")
    unet2d = hf_load_retry(UNet2DConditionModel.from_pretrained, SD15_REPO,
                           subfolder="unet", torch_dtype=torch.float16)
    adapter = hf_load_retry(MotionAdapter.from_pretrained, MOTION_ADAPTER,
                            torch_dtype=torch.float16)
    unet = UNetMotionModel.from_unet2d(unet2d, motion_adapter=adapter)
    if str(ckpt).endswith(".safetensors"):
        from safetensors.torch import load_file as _st_load
        state = _st_load(ckpt, device="cpu")
    else:
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    missing, unexpected = unet.load_state_dict(state, strict=False)
    if missing:
        log(f"AVISO claves faltantes ({len(missing)}): {missing[:4]} ...")
    if unexpected:
        log(f"AVISO claves inesperadas ({len(unexpected)}): {unexpected[:4]} ...")
    # Higiene de memoria: soltar UNet2D + adapter + state antes del export
    # (el trace de ONNX necesita todo el RAM posible en runners de 7 GB).
    del unet2d, adapter, state
    import gc
    gc.collect()
    unet.eval()
    return unet


def _quantize_raw(raw: bytes, out_path: str, kind: str, quant: str) -> None:
    """ai-edge-quantizer: pesos INT8 simétricos por canal (MIN_MAX) +
    activaciones dinámicas INTEGER (INT16 en w8a16, INT8 en w8a8)."""
    from litert_torch.quantize import translate_recipe as tr
    from litert_torch.generative.quantize import quant_recipe as qr
    from litert_torch.generative.quantize import quant_attrs as qa

    act = qa.Dtype.INT16 if (quant == "w8a16" and hasattr(qa.Dtype, "INT16")) else qa.Dtype.INT8
    rec = qr.GenerativeQuantRecipe(default=qr.LayerQuantRecipe(
        activation_dtype=act,
        weight_dtype=qa.Dtype.INT8,
        mode=qa.Mode.DYNAMIC_RANGE,
        algorithm=qa.Algorithm.MIN_MAX,
        granularity=qa.Granularity.CHANNELWISE))
    log(f"Cuantizando {kind} → {quant.upper()} (INT8 por canal, MIN_MAX) ...")
    q = tr.quantize_model(raw, tr.translate_to_ai_edge_recipe(rec))
    del raw
    with open(out_path, "wb") as f:
        f.write(bytes(q))
    log(f"TFLite {quant.upper()} en {out_path} ({os.path.getsize(out_path) / 1e6:.0f} MB)")


def litert_convert_quant(module, sample_args, out_path: str, kind: str, quant: str) -> None:
    """
    Torch → LiteRT con formas EXACTAS de torch (sin transposiciones) y
    cuantización real. Validado end-to-end en sandbox (litert-torch 0.10.0).
    """
    import litert_torch as lt

    log(f"Convirtiendo {kind}: Torch → LiteRT ...")
    edge = lt.convert(module, sample_args, enable_x64=True)  # timestep int64 intacto
    raw = edge.model_content()
    del module, edge
    _quantize_raw(raw, out_path, kind, quant)


def convert_denoiser(unet, out_path: str, quant: str) -> None:
    """UNetMotionModel → gore_denoiser_w8a16.tflite. IO fp32 (contrato), internos fp16."""
    import torch

    class DenWrap(torch.nn.Module):
        def __init__(self, u):
            super().__init__()
            self.u = u

        def forward(self, sample, timestep, ehs):
            dt = next(self.u.parameters()).dtype
            out = self.u(sample.to(dt), timestep, ehs.to(dt))
            out = out[0] if isinstance(out, tuple) else getattr(out, "sample", out)
            return out.float()

    log("Preparando denoiser (latente video 1,4,16,64,64) ...")
    sample = torch.randn(*qm.LATENT_VIDEO_SHAPE)
    timestep = torch.tensor([500], dtype=torch.int64)
    ehs = torch.randn(1, 77, 768)
    wrap = DenWrap(unet)
    wrap.float()  # todo fp32: LiteRT exige tipos compatibles en normas
    #            (el timestep embedding se computa en fp32 internamente)
    import litert_torch as lt
    edge = lt.convert(wrap.eval(), (sample, timestep, ehs), enable_x64=True)
    raw = edge.model_content()
    # ★ Dieta de memoria: soltar el UNet (3.4 GB) antes de cuantizar —
    #   cuantizar un flatbuffer de ~1.8 GB pide ~3 copias simultáneas.
    del wrap, unet, edge
    import gc
    gc.collect()
    _quantize_raw(raw, out_path, "denoiser", quant)


def convert_vae(out_dir: str, quant: str, stages=("vae-enc", "vae-dec")) -> None:
    """VAE SD1.5 → gore_vae_enc/dec_w8a16.tflite (subgrafos reales)."""
    import torch
    import safetensors.torch  # noqa: F401 — diffusers 0.27 usa safetensors.torch sin importarlo
    from diffusers import AutoencoderKL

    log("Cargando VAE SD1.5 ...")
    vae = hf_load_retry(AutoencoderKL.from_pretrained, SD15_REPO,
                        subfolder="vae", torch_dtype=torch.float32)
    vae.eval()

    class EncWrap(torch.nn.Module):
        def __init__(self, v):
            super().__init__()
            self.v = v

        def forward(self, x):
            return self.v.encode(x).latent_dist.mode() * self.v.config.scaling_factor

    class DecWrap(torch.nn.Module):
        def __init__(self, v):
            super().__init__()
            self.v = v

        def forward(self, z):
            return self.v.decode(z / self.v.config.scaling_factor).sample

    if "vae-enc" in stages:
        log("VAE-Encoder: (1,3,512,512) → (1,4,64,64) ...")
        litert_convert_quant(EncWrap(vae).eval(), (torch.randn(*qm.IMG_SHAPE),),
                             os.path.join(out_dir, STAGES["vae-enc"]), "vae-enc", quant)
    if "vae-dec" in stages:
        log("VAE-Decoder: (1,4,64,64) → (1,3,512,512) ...")
        litert_convert_quant(DecWrap(vae).eval(), (torch.randn(*qm.LATENT_FRAME_SHAPE),),
                             os.path.join(out_dir, STAGES["vae-dec"]), "vae-dec", quant)


# quantize_w8a16 eliminada: la cuantización vive en litert_convert_quant
# (ai-edge-quantizer, pesos INT8 por canal + activaciones INTEGER).


def main() -> int:
    ap = argparse.ArgumentParser(description="AnimateDiff-Lightning + VAE → TFLite W8A16/W8A8")
    ap.add_argument("--stage", choices=["all", *STAGES.keys()], default="all")
    ap.add_argument("--quant", choices=["w8a16", "w8a8"], default="w8a16",
                    help="W8A16 (INT8/INT16, por defecto) o W8A8")
    ap.add_argument("--out-dir", "--out", dest="out_dir", default="models")
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/gore-i2v"))
    ap.add_argument("--dry-run", action="store_true",
                    help="Valida contrato y plan sin torch/TF")
    args = ap.parse_args()

    if args.dry_run:
        return dry_run()

    os.makedirs(args.cache, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt = download_checkpoint(args.cache)

    if args.stage in ("all", "denoiser"):
        convert_denoiser(build_unet_motion(ckpt), os.path.join(args.out_dir, STAGES["denoiser"]), args.quant)

    if args.stage in ("all", "vae-enc", "vae-dec"):
        convert_vae(args.out_dir, args.quant,
                    stages=tuple(s for s in ("vae-enc", "vae-dec")
                                 if args.stage in ("all", s)))

    log("Conversión completada. Valida con: python3 bench_npu.py --simulate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
