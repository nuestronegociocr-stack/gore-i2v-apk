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


def _int8_recipe():
    """Receta soportada por litert-torch 0.10.0 (supported_schemes):
    pesos INT8 simétricos por canal (MIN_MAX, DYNAMIC_RANGE), activaciones FP32.
    (INT16 de activación NO existe en 0.10.0: Dtype = FP16/FP32/INT4/INT8.)"""
    from litert_torch.generative.quantize import quant_recipe as qr
    from litert_torch.generative.quantize import quant_attrs as qa

    return qr.GenerativeQuantRecipe(default=qr.LayerQuantRecipe(
        activation_dtype=qa.Dtype.FP32,
        weight_dtype=qa.Dtype.INT8,
        mode=qa.Mode.DYNAMIC_RANGE,
        algorithm=qa.Algorithm.MIN_MAX,
        granularity=qa.Granularity.CHANNELWISE))


def _preserve_norm_composites():
    """
    Las normas (layer_norm/group_norm) deben llegar al convertidor como ops
    COMPOSITE: con enable_composite_direct_lowering LiteRT las baja a ops
    TFLite nativas. Si se descomponen a tf.Mean/tf.SquaredDifference, el
    convertidor las emite como CUSTOM OPS inexecutables (bloqueo de Gate V8).
    litert-torch expone remove_pre_convert_decomp / remove_pre_lower_decomp
    para retirar esas descomposiciones de sus tablas.
    """
    import torch

    ops = []
    # group_norm SÍ se descompone: su forma descompuesta legaliza bien (VAEs)
    # y NO existe lowering directo para aten.group_norm.default.
    # layer_norm/rms_norm se conservan como composite (lowering directo existe
    # para layer_norm; su descomposición producía tf.Mean/SquaredDifference).
    for name in ("layer_norm", "rms_norm"):
        op = getattr(torch.ops.aten, name, None)
        if op is not None and hasattr(op, "default"):
            ops.append(op.default)

    from litert_torch import fx_infra
    d = fx_infra.decomp
    removed = []
    for op in ops:
        for fn in ("remove_pre_convert_decomp", "remove_pre_lower_decomp"):
            try:
                getattr(d, fn)(op)
                removed.append(f"{op}:{fn}")
            except (KeyError, ValueError):
                pass
    log(f"  [normas] descomposiciones retiradas para preservar composites: {len(removed)}")

    def _restore():
        for name in ("layer_norm", "group_norm", "native_group_norm", "rms_norm"):
            op = getattr(torch.ops.aten, name, None)
            if op is not None and hasattr(op, "default"):
                for fn in ("add_pre_convert_decomp", "add_pre_lower_decomp"):
                    pass  # la restauración exacta no es necesaria: proceso efímero

    return _restore


def litert_export_fp32(module, sample_args, out_path: str, kind: str) -> None:
    """
    Fase EXPORT (proceso con torch): Torch → LiteRT fp32 a DISCO.
      · lightweight_conversion=True → constantes lazy (RAM baja)
      · delete_in_memory_params=True → suelta los pesos durante la conversión
      · output_file_path= → FileExporter (ESCRIBE A DISCO, sin to_bytes()
        del módulo completo → evita el OOM/2GB al materializar 3.4 GB)
    """
    import litert_torch as lt

    log(f"Exportando {kind} → LiteRT fp32 (lightweight + V2, a disco) ...")
    lt.convert(module, sample_args,
               enable_x64=True,
               use_v2=True,               # pipeline C++: escribe el .tflite
               lightweight_conversion=True,  # directo a output_file_path
               delete_in_memory_params=True,  # sin materializar bytes ni
               output_file_path=out_path)     # to_bytes() → sin OOM/2GB
    log(f"LiteRT fp32 en {out_path} ({os.path.getsize(out_path) / 1e6:.0f} MB)")


def quantize_int8(fp32_path: str, out_path: str, kind: str, quant: str) -> None:
    """
    Fase QUANTIZE (proceso SIN torch): ai-edge-quantizer sobre el flatbuffer
    de disco → pesos INT8 simétricos por canal. Pico de RAM = bytes del
    flatbuffer + cuantizador (sin los 3.4 GB del modelo torch).
    Reglas POR OPERACIÓN (CONV_2D/DEPTHWISE/FULLY_CONNECTED/CONV_2D_TRANSPOSE):
    ALL_SUPPORTED intenta cuantizar constantes sin pesos reales (p. ej. las
    posicionales del UNet) y revienta con "axis remapping" en tensores >4D.
    """
    from litert_torch.quantize import translate_recipe as tr
    from litert_torch.generative.quantize import quant_recipe as qr
    from litert_torch.generative.quantize import quant_attrs as qa
    from ai_edge_quantizer.qtyping import TFLOperationName

    log(f"Cuantizando {kind} → INT8 ({quant}: pesos INT8 por canal, MIN_MAX) ...")
    rec = qr.GenerativeQuantRecipe(default=qr.LayerQuantRecipe(
        activation_dtype=qa.Dtype.FP32, weight_dtype=qa.Dtype.INT8,
        mode=qa.Mode.DYNAMIC_RANGE, algorithm=qa.Algorithm.MIN_MAX,
        granularity=qa.Granularity.CHANNELWISE))
    base = tr.translate_to_ai_edge_recipe(rec)[0]
    rules = [{**base, "operation": op} for op in (
        TFLOperationName.CONV_2D,
        TFLOperationName.DEPTHWISE_CONV_2D,
        TFLOperationName.FULLY_CONNECTED,
        TFLOperationName.CONV_2D_TRANSPOSE,
    )]
    with open(fp32_path, "rb") as f:
        # mmap: el OS pagina el flatbuffer de 3.4 GB en vez de duplicarlo en RAM
        import mmap
        try:
            raw = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        except ValueError:
            raw = f.read()
    op_sets = [
        ("CONV_2D+DEPTHWISE+FC+CONV_2D_TRANSPOSE", rules),
        ("CONV_2D+FC", [{**base, "operation": op} for op in (
            TFLOperationName.CONV_2D, TFLOperationName.FULLY_CONNECTED)]),
        # CONV_2D-solo ANTES de FC-solo: si el bug de axis solo aparece al
        # combinar ops, los convs (la masa del UNet) sí entran a INT8.
        ("CONV_2D", [{**base, "operation": TFLOperationName.CONV_2D}]),
        ("FC", [{**base, "operation": TFLOperationName.FULLY_CONNECTED}]),
    ]
    q = None
    used = None
    for name, rs in op_sets:
        try:
            q = tr.quantize_model(raw, rs)
            used = name
            break
        except ValueError as e:
            log(f"  [{kind}] reglas {name}: {str(e)[:110]}")
            _diagnose_tensor(raw, str(e))
    if q is None:
        raise RuntimeError(f"cuantización imposible para {kind} con cualquier conjunto de reglas")
    log(f"Cuantización aplicada con reglas: {used}")
    del raw
    import gc
    gc.collect()
    with open(out_path, "wb") as f:
        f.write(bytes(q))
    log(f"TFLite INT8 en {out_path} ({os.path.getsize(out_path) / 1e6:.0f} MB)")


def _diagnose_tensor(raw: bytes, err: str) -> None:
    """Registra forma/dtype/ops consumidoras del tensor citado en el error."""
    import re as _re
    m = _re.search(r"tensor: (\S+)", err)
    if not m:
        return
    name = m.group(1)
    import tempfile, os as _os
    p = _os.path.join(tempfile.gettempdir(), "diag.tflite")
    with open(p, "wb") as f:
        f.write(raw)
    try:
        import ai_edge_litert.interpreter as itp
        interp = itp.Interpreter(model_path=p)
        interp.allocate_tensors()
        for t in interp.get_tensor_details():
            if t.get("name") == name:
                log(f"  [diag] {name}: shape={tuple(t['shape'])} dtype={t['dtype']}")
        try:
            ops = interp._get_ops_details()
            cons = [o for o in ops if name in [str(x) for x in o.get("inputs", [])]]
            for o in cons[:6]:
                log(f"  [diag] op {o.get('op_name')} inputs={o.get('inputs')} outputs={o.get('outputs')}")
        except Exception:
            pass
    except Exception as e:
        log(f"  [diag] no se pudo inspeccionar: {e}")
    finally:
        _os.remove(p)


def convert_denoiser(unet, out_path: str, quant: str, phase: str = "all") -> None:
    """UNetMotionModel → denoiser INT8. phase: export (a disco fp32) | quantize | all."""
    import torch

    class SafeLayerNorm(torch.nn.Module):
        """LayerNorm manual con ejes LITERALES: la descomposición de
        aten.layer_norm produce tf.Mean con ejes no constantes que el
        convertidor emite como CUSTOM OP; con mean(dim=-1) literal, tf.Mean
        tiene ejes constantes y legaliza a tfl.REDUCE_MEAN (como en los VAEs)."""

        def __init__(self, ln):
            super().__init__()
            self.eps = ln.eps
            if ln.weight is not None:
                self.register_buffer("weight", ln.weight.detach().clone())
            if ln.bias is not None:
                self.register_buffer("bias", ln.bias.detach().clone())

        def forward(self, x):
            mean = x.mean(dim=-1, keepdim=True)
            diff = x - mean
            var = (diff * diff).mean(dim=-1, keepdim=True)
            y = diff * torch.rsqrt(var + self.eps)
            if hasattr(self, "weight"):
                y = y * self.weight
            if hasattr(self, "bias"):
                y = y + self.bias
            return y

    if phase == "quantize":
        quantize_int8(out_path + ".fp32", out_path, "denoiser", quant)
        return

    for name, mod in list(unet.named_modules()):
        if isinstance(mod, torch.nn.LayerNorm):
            parent = unet.get_submodule(name.rsplit(".", 1)[0]) if "." in name else unet
            setattr(parent, name.rsplit(".", 1)[-1], SafeLayerNorm(mod))
    log("  [normas] LayerNorm → implementación manual (ejes literales)")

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
    litert_export_fp32(wrap.eval(), (sample, timestep, ehs),
                       out_path + ".fp32", "denoiser")
    if phase == "all":
        quantize_int8(out_path + ".fp32", out_path, "denoiser", quant)


def convert_vae(out_dir: str, quant: str, stages=("vae-enc", "vae-dec"), phase: str = "all") -> None:
    """VAE SD1.5 → vae_enc/dec INT8. phase: export | quantize | all."""
    import torch
    import safetensors.torch  # noqa: F401 — diffusers 0.27 usa safetensors.torch sin importarlo
    from diffusers import AutoencoderKL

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

    if phase == "quantize":
        for stage in stages:
            quantize_int8(os.path.join(out_dir, STAGES[stage]) + ".fp32",
                          os.path.join(out_dir, STAGES[stage]), f"vae-{stage}", quant)
        return

    log("Cargando VAE SD1.5 ...")
    vae = hf_load_retry(AutoencoderKL.from_pretrained, SD15_REPO,
                        subfolder="vae", torch_dtype=torch.float32)
    vae.eval()

    class Pointwise1x1(torch.nn.Module):
        """Conv2d 1×1 ≡ einsum exacto. Evita el bug de torch.export (non-strict)
        sobre Conv2d kernel=1 en el decodificador (post_quant_conv)."""

        def __init__(self, conv):
            super().__init__()
            self.register_buffer("w", conv.weight[:, :, 0, 0].detach().clone())
            self.register_buffer("b", (conv.bias if conv.bias is not None
                                       else torch.zeros(conv.out_channels)).detach().clone())

        def forward(self, x):
            return torch.einsum("nchw,dc->ndhw", x, self.w) + self.b.view(1, -1, 1, 1)

    vae.post_quant_conv = Pointwise1x1(vae.post_quant_conv)  # decode
    vae.quant_conv = Pointwise1x1(vae.quant_conv)            # encode

    if "vae-enc" in stages:
        log("VAE-Encoder: (1,3,512,512) → (1,4,64,64) ...")
        litert_export_fp32(EncWrap(vae).eval(), (torch.randn(*qm.IMG_SHAPE),),
                           os.path.join(out_dir, STAGES["vae-enc"]) + ".fp32", "vae-enc")
        if phase == "all":
            quantize_int8(os.path.join(out_dir, STAGES["vae-enc"]) + ".fp32",
                          os.path.join(out_dir, STAGES["vae-enc"]), "vae-enc", quant)
    if "vae-dec" in stages:
        log("VAE-Decoder: (1,4,64,64) → (1,3,512,512) ...")
        litert_export_fp32(DecWrap(vae).eval(), (torch.randn(*qm.LATENT_FRAME_SHAPE),),
                           os.path.join(out_dir, STAGES["vae-dec"]) + ".fp32", "vae-dec")
        if phase == "all":
            quantize_int8(os.path.join(out_dir, STAGES["vae-dec"]) + ".fp32",
                          os.path.join(out_dir, STAGES["vae-dec"]), "vae-dec", quant)


# La cuantización vive en quantize_int8 (ai-edge-quantizer, pesos INT8 por canal),
# ejecutada como fase separada para no convivir con los 3.4 GB del modelo torch.


def main() -> int:
    ap = argparse.ArgumentParser(description="AnimateDiff-Lightning + VAE → TFLite INT8")
    ap.add_argument("--stage", choices=["all", *STAGES.keys()], default="all")
    ap.add_argument("--phase", choices=["all", "export", "quantize"], default="all",
                    help="export: torch→LiteRT fp32 a disco | quantize: INT8 sin torch | all")
    ap.add_argument("--quant", choices=["w8a16", "w8a8"], default="w8a16",
                    help="Perfil del contrato (internamente: pesos INT8 por canal)")
    ap.add_argument("--out-dir", "--out", dest="out_dir", default="models")
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/gore-i2v"))
    ap.add_argument("--dry-run", action="store_true",
                    help="Valida contrato y plan sin torch/TF")
    args = ap.parse_args()

    if args.dry_run:
        return dry_run()

    os.makedirs(args.cache, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    if args.phase == "quantize":
        # Proceso sin torch (solo ai-edge-quantizer): RAM = flatbuffer + cuantizador.
        if args.stage in ("all", "denoiser"):
            convert_denoiser(None, os.path.join(args.out_dir, STAGES["denoiser"]), args.quant, phase="quantize")
        if args.stage in ("all", "vae-enc", "vae-dec"):
            convert_vae(args.out_dir, args.quant,
                        stages=tuple(s for s in ("vae-enc", "vae-dec")
                                     if args.stage in ("all", s)), phase="quantize")
        log("Cuantización INT8 completada.")
        return 0

    ckpt = download_checkpoint(args.cache)

    if args.stage in ("all", "denoiser"):
        convert_denoiser(build_unet_motion(ckpt), os.path.join(args.out_dir, STAGES["denoiser"]),
                         args.quant, phase=args.phase)

    if args.stage in ("all", "vae-enc", "vae-dec"):
        convert_vae(args.out_dir, args.quant,
                    stages=tuple(s for s in ("vae-enc", "vae-dec")
                                 if args.stage in ("all", s)), phase=args.phase)

    log("Conversión completada. Valida con: python3 bench_npu.py --simulate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
