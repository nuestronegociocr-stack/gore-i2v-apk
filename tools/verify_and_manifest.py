#!/usr/bin/env python3
"""
verify_and_manifest.py — Gate V8 de CI: verifica cada .tflite contra el
contrato tensorial con LiteRT real (formas exactas + salidas finitas tras
inferencia) y genera models_manifest.json en el esquema que consume
ModelManager.kt: {name, url, sha256, bytes, kind}.

Firmas admitidas (el conversor real exporta el denoiser UNet con timestep y
encoder_hidden_states; el smoke model es de 1 entrada — ambas son válidas y
la firma real se registra en el manifiesto como "io"):

  vae_encoder.tflite   f32[1,3,512,512]                      → f32[1,4,64,64]
  denoiser_2step       f32[1,4,16,64,64]                     → f32[1,4,16,64,64]
    (extendida)        + i64[1] + f32[1,77,768]              → f32[1,4,16,64,64]
  vae_decoder.tflite   f32[1,4,64,64]                        → f32[1,3,512,512]

Uso:
  python3 tools/verify_and_manifest.py --models-dir models_out \
      --repo OWNER/REPO --tag models-latest [--quant w8a16]

Sale con código != 0 ante cualquier incumplimiento: sin verificación, no hay
publicación (el workflow se detiene antes del Release).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

# El contrato del denoiser se DERIVA de quant_math (fuente única de verdad):
# si cambia NUM_FRAMES/LATENT_VIDEO_SHAPE, este verificador cambia solo.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quant_math as qm  # noqa: E402

_LV = tuple(qm.LATENT_VIDEO_SHAPE)  # (1, 4, F, 64, 64) — F = NUM_FRAMES

CONTRACT = {
    "vae_encoder.tflite": ([tuple(qm.IMG_SHAPE)], tuple(qm.LATENT_FRAME_SHAPE)),
    "denoiser_2step.tflite": ([_LV], _LV),
    "vae_decoder.tflite": ([tuple(qm.LATENT_FRAME_SHAPE)], tuple(qm.FRAME_SHAPE)),
}
# Firma extendida del conversor real (UNetMotionModel ONNX: sample, timestep, ehs)
DENOISER_EXT_INPUTS = [_LV, (1,), (1, 77, 768)]
DENOISER_EXT_OUTPUT = _LV

EXPECTED = ["vae_encoder.tflite", "denoiser_2step.tflite", "vae_decoder.tflite"]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_one(path: str):
    """Ejecuta LiteRT real: formas exactas + inferencia con salidas finitas."""
    from ai_edge_litert.interpreter import Interpreter

    name = os.path.basename(path)
    interp = Interpreter(model_path=path)
    interp.allocate_tensors()
    in_details = interp.get_input_details()
    out_details = interp.get_output_details()
    in_shapes = [tuple(int(d) for d in det["shape"]) for det in in_details]
    out_shapes = [tuple(int(d) for d in det["shape"]) for det in out_details]

    base_in, base_out = CONTRACT[name]
    ok_base = in_shapes == [tuple(s) for s in base_in] and out_shapes == [base_out]
    ok_ext = (
        name == "denoiser_2step.tflite"
        and in_shapes == [tuple(s) for s in DENOISER_EXT_INPUTS]
        and out_shapes == [DENOISER_EXT_OUTPUT]
    )
    if not (ok_base or ok_ext):
        raise AssertionError(
            f"{name}: formas fuera de contrato — in={in_shapes} out={out_shapes}"
        )

    # Inferencia real: entradas pequeñas → salidas DEBEN ser finitas.
    rng = np.random.default_rng(20261130)
    for det in in_details:
        dtype = np.dtype(det["dtype"])
        shape = tuple(int(d) for d in det["shape"])
        if np.issubdtype(dtype, np.integer):
            data = np.full(shape, 500, dtype=dtype)  # timestep medio
        else:
            data = (rng.standard_normal(shape) * 0.1).astype(dtype)
        interp.set_tensor(det["index"], data)
    interp.invoke()
    for det in out_details:
        out = interp.get_tensor(det["index"])
        if not np.all(np.isfinite(out)):
            raise AssertionError(f"{name}: salidas no finitas (NaN/Inf)")
    return in_shapes, out_shapes


def main() -> int:
    ap = argparse.ArgumentParser(description="Verifica .tflite (gate V8) y genera manifiesto")
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--repo", required=True, help="OWNER/REPO de GitHub")
    ap.add_argument("--tag", default="models-latest")
    ap.add_argument("--quant", default="w8a16", choices=["w8a16", "w8a8"])
    ap.add_argument("--manifest-out", default=None,
                    help="Ruta del manifiesto (default: <models-dir>/models_manifest.json)")
    args = ap.parse_args()

    missing = [n for n in EXPECTED if not os.path.exists(os.path.join(args.models_dir, n))]
    if missing:
        print(f"[verify] FALTAN modelos del contrato: {missing}", file=sys.stderr)
        return 2

    entries = []
    for name in EXPECTED:
        path = os.path.join(args.models_dir, name)
        in_shapes, out_shapes = verify_one(path)
        url = f"https://github.com/{args.repo}/releases/download/{args.tag}/{name}"
        size = os.path.getsize(path)
        entry = {
            "name": name,
            "url": url,
            "sha256": sha256_file(path),
            "bytes": size,
            "kind": "model",
            "io": {"inputs": [list(s) for s in in_shapes],
                   "outputs": [list(s) for s in out_shapes]},
        }
        # Si el workflow lo va a trocear (split -b 1900m -d, límite de assets
        # de GitHub = 2 GB), el manifiesto DEBE llevar las URLs de los parts:
        # la app descarga part00+part01 y reensambla. Sin este campo la URL
        # del archivo entero devuelve 404 y la descarga falla al instante.
        split_size = 1900 * 1024 * 1024  # 1900 MiB, igual que en convert-models.yml
        if size > 1_900_000_000:
            n_parts = (size + split_size - 1) // split_size
            entry["parts"] = [f"{url}.part{i:02d}" for i in range(n_parts)]
        entries.append(entry)
        print(f"[verify] V8 PASS: {name} in={in_shapes} out={out_shapes} "
              f"sha256={entry['sha256'][:16]}…")

    manifest = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "app": "Gore I2V",
        "target_soc": "mt6899",
        "quant": args.quant,
        "license": "creativeml-openrail-m (derivados de AnimateDiff-Lightning + SD1.5)",
        "files": entries,
    }
    out = args.manifest_out or os.path.join(args.models_dir, "models_manifest.json")
    with open(out, "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"[verify] manifiesto en {out} ({len(entries)} entradas)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
