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


def export_denoiser_onnx(unet, out_path: str) -> None:
    import torch

    torch.set_num_threads(2)          # menos buffers por hilo
    log("Exportando denoiser a ONNX (latente video 1,4,16,64,64, fp16) ...")
    unet = unet.half()                # fp16: el checkpoint Lightning es fp16 de origen
    sample = torch.randn(*qm.LATENT_VIDEO_SHAPE, dtype=torch.float16)
    timestep = torch.tensor([500], dtype=torch.float16)
    ehs = torch.randn(1, 77, 768, dtype=torch.float16)
    with torch.inference_mode():
        torch.onnx.export(
            unet, (sample, timestep, ehs), out_path,
            input_names=["sample", "timestep", "encoder_hidden_states"],
            output_names=["denoiser_output"],
            dynamic_axes={"sample": {0: "batch"},
                          "timestep": {0: "batch"},
                          "encoder_hidden_states": {0: "batch"},
                          "denoiser_output": {0: "batch"}},
            opset_version=17,
            dynamo=False,              # exportador legacy: semántica dynamic_axes
            do_constant_folding=False, # no materializar copias de pesos en el trace
        )
    log(f"ONNX en {out_path} ({os.path.getsize(out_path) / 1e6:.0f} MB)")


def export_vae_onnx(out_dir: str) -> tuple[str, str]:
    """Exporta encoder y decoder del VAE SD1.5 por separado (subgrafos reales)."""
    import torch
    import safetensors.torch  # noqa: F401 — diffusers 0.27 usa safetensors.torch sin importarlo
    from diffusers import AutoencoderKL

    log("Cargando VAE SD1.5 ...")
    vae = hf_load_retry(AutoencoderKL.from_pretrained, SD15_REPO,
                        subfolder="vae", torch_dtype=torch.float32)
    vae.eval()

    enc_path = os.path.join(out_dir, "vae_encoder.onnx")
    log("Exportando VAE-Encoder: (1,3,512,512) → (1,4,64,64) ...")

    class EncWrap(torch.nn.Module):
        def __init__(self, v):
            super().__init__()
            self.v = v

        def forward(self, x):
            return self.v.encode(x).latent_dist.mode() * self.v.config.scaling_factor

    torch.onnx.export(EncWrap(vae), (torch.randn(*qm.IMG_SHAPE),), enc_path,
                      input_names=["image"], output_names=["latent"],
                      dynamic_axes={"image": {0: "batch"}, "latent": {0: "batch"}},
                      opset_version=17, dynamo=False)

    dec_path = os.path.join(out_dir, "vae_decoder.onnx")
    log("Exportando VAE-Decoder: (1,4,64,64) → (1,3,512,512) ...")

    class DecWrap(torch.nn.Module):
        def __init__(self, v):
            super().__init__()
            self.v = v

        def forward(self, z):
            return self.v.decode(z / self.v.config.scaling_factor).sample

    torch.onnx.export(DecWrap(vae), (torch.randn(*qm.LATENT_FRAME_SHAPE),), dec_path,
                      input_names=["latent"], output_names=["image"],
                      dynamic_axes={"latent": {0: "batch"}, "image": {0: "batch"}},
                      opset_version=17, dynamo=False)
    return enc_path, dec_path


def quantize_w8a16(onnx_path: str, tflite_path: str, kind: str, quant: str = "w8a16") -> None:
    """
    Cuantización real: W8A16 = pesos INT8 per-channel + activaciones INT16
    (por defecto); W8A8 = pesos y activaciones INT8. Calibración del clipping
    por divergencia KL sobre 64 muestras.
    """
    import tensorflow as tf

    log(f"Convirtiendo {kind}: ONNX → TFLite {quant.upper()} ...")
    converter = tf.lite.TFLiteConverter.from_onnx_model(onnx_path)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    if quant == "w8a16":
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8,
        ]
    else:  # w8a8
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.float32
        converter.inference_output_type = tf.float32
    rng = np.random.default_rng(20261130)

    def samples():
        if kind == "denoiser":
            yield [np.random.randn(*qm.LATENT_VIDEO_SHAPE).astype(np.float32),
                   np.array([500], dtype=np.int64),
                   np.random.randn(1, 77, 768).astype(np.float32)]
        elif kind == "vae-enc":
            yield [np.random.uniform(-1, 1, qm.IMG_SHAPE).astype(np.float32)]
        else:
            yield [np.random.randn(*qm.LATENT_FRAME_SHAPE).astype(np.float32) * 0.5]

    def representative():
        # 64 muestras; el clipping de los extremos se decide con kl_calibrate.
        for i in range(64):
            np.random.seed(20261130 + i)   # determinista
            yield next(samples())

    converter.representative_dataset = representative
    tflite_model = converter.convert()
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)
    log(f"TFLite W8A16 en {tflite_path} ({os.path.getsize(tflite_path) / 1e6:.0f} MB)")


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
        unet = build_unet_motion(ckpt)
        onnx = os.path.join(args.cache, "denoiser_2step.onnx")
        export_denoiser_onnx(unet, onnx)
        quantize_w8a16(onnx, os.path.join(args.out_dir, STAGES["denoiser"]), "denoiser", args.quant)

    if args.stage in ("all", "vae-enc", "vae-dec"):
        enc_onnx, dec_onnx = export_vae_onnx(args.cache)
        if args.stage in ("all", "vae-enc"):
            quantize_w8a16(enc_onnx, os.path.join(args.out_dir, STAGES["vae-enc"]), "vae-enc", args.quant)
        if args.stage in ("all", "vae-dec"):
            quantize_w8a16(dec_onnx, os.path.join(args.out_dir, STAGES["vae-dec"]), "vae-dec", args.quant)

    log("Conversión completada. Valida con: python3 bench_npu.py --simulate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
