#!/usr/bin/env python3
"""
build_smoke_models.py — Genera los 3 subgrafos TFLite del contrato exacto de
Gore I2V (pesos de VALIDACIÓN deterministas) y verifica cada uno ejecutándolo
con el intérprete LiteRT. Sirve para:
  - validar el pipeline completo de la app hoy (JNI → TensorPool → MediaCodec),
  - probar el botón de descarga con checksums reales,
  - dejar listo el mecanismo de sustitución por los pesos destilados finales
    (Fase 2: convert_to_tflite.py) sin tocar la app.

Contrato (tools/quant_math.py):
  vae_encoder.tflite : (1,3,512,512) → (1,4,64,64)
  denoiser_2step.tflite : (1,4,16,64,64) → (1,4,16,64,64)
  vae_decoder.tflite : (1,4,64,64) → (1,3,512,512)

Uso:  python3 tools/build_smoke_models.py --out models/
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import flatbuffers
import tflite

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quant_math as qm  # noqa: E402

FLOAT32 = tflite.TensorType.FLOAT32
INT32 = tflite.TensorType.INT32


def _vec_i32(builder, arr) -> int:
    return builder.CreateNumpyVector(np.asarray(arr, dtype=np.int32))


def _vec_offsets(builder, offs) -> int:
    builder.StartVector(4, len(offs), 4)  # UOffsetT = 4 bytes, align 4
    for o in reversed(offs):
        builder.PrependUOffsetTRelative(o)
    return builder.EndVector(len(offs))


def _string(builder, s: str) -> int:
    return builder.CreateString(s)


def _buffer(builder, data: bytes) -> int:
    vec = builder.CreateNumpyVector(np.frombuffer(data, dtype=np.uint8))
    tflite.BufferStart(builder)
    tflite.BufferAddData(builder, vec)
    return tflite.BufferEnd(builder)


def _tensor(builder, shape, name, buf_idx, ttype=FLOAT32) -> int:
    nm = _string(builder, name)
    shp = _vec_i32(builder, shape)
    tflite.TensorStart(builder)
    tflite.TensorAddShape(builder, shp)
    tflite.TensorAddType(builder, ttype)
    tflite.TensorAddBuffer(builder, buf_idx)
    tflite.TensorAddName(builder, nm)
    return tflite.TensorEnd(builder)


def _opcode(builder, builtin) -> int:
    tflite.OperatorCodeStart(builder)
    tflite.OperatorCodeAddDeprecatedBuiltinCode(builder, builtin)
    tflite.OperatorCodeAddVersion(builder, 1)
    tflite.OperatorCodeAddBuiltinCode(builder, builtin)
    return tflite.OperatorCodeEnd(builder)


def _conv_op(builder, inp, filt, bias, out, stride) -> int:
    tflite.Conv2DOptionsStart(builder)
    tflite.Conv2DOptionsAddPadding(builder, tflite.Padding.SAME)
    tflite.Conv2DOptionsAddStrideW(builder, stride)
    tflite.Conv2DOptionsAddStrideH(builder, stride)
    tflite.Conv2DOptionsAddFusedActivationFunction(
        builder, tflite.ActivationFunctionType.NONE)
    opts = tflite.Conv2DOptionsEnd(builder)
    ins = _vec_i32(builder, [inp, filt, bias])   # índices de tensor, no offsets
    outs = _vec_i32(builder, [out])
    tflite.OperatorStart(builder)
    tflite.OperatorAddOpcodeIndex(builder, 0)  # CONV_2D
    tflite.OperatorAddInputs(builder, ins)
    tflite.OperatorAddOutputs(builder, outs)
    tflite.OperatorAddBuiltinOptionsType(builder, tflite.BuiltinOptions.Conv2DOptions)
    tflite.OperatorAddBuiltinOptions(builder, opts)
    return tflite.OperatorEnd(builder)


def _reshape_op(builder, inp, shape_t, out) -> int:
    tflite.ReshapeOptionsStart(builder)
    opts = tflite.ReshapeOptionsEnd(builder)
    ins = _vec_i32(builder, [inp, shape_t])
    outs = _vec_i32(builder, [out])
    tflite.OperatorStart(builder)
    tflite.OperatorAddOpcodeIndex(builder, 1)  # RESHAPE
    tflite.OperatorAddInputs(builder, ins)
    tflite.OperatorAddOutputs(builder, outs)
    tflite.OperatorAddBuiltinOptionsType(builder, tflite.BuiltinOptions.ReshapeOptions)
    tflite.OperatorAddBuiltinOptions(builder, opts)
    return tflite.OperatorEnd(builder)


def _finalize(builder, tensors, ops, in_ids, out_ids, bufs, desc) -> bytes:
    sub_ins = _vec_i32(builder, in_ids)      # índices de tensores de entrada
    sub_outs = _vec_i32(builder, out_ids)    # índices de tensores de salida
    sub_tensors = _vec_offsets(builder, tensors)
    sub_ops = _vec_offsets(builder, ops)
    tflite.SubGraphStart(builder)
    tflite.SubGraphAddTensors(builder, sub_tensors)
    tflite.SubGraphAddInputs(builder, sub_ins)
    tflite.SubGraphAddOutputs(builder, sub_outs)
    tflite.SubGraphAddOperators(builder, sub_ops)
    sub = tflite.SubGraphEnd(builder)
    subs = _vec_offsets(builder, [sub])
    opcodes = _vec_offsets(builder, [
        _opcode(builder, tflite.BuiltinOperator.CONV_2D),
        _opcode(builder, tflite.BuiltinOperator.RESHAPE),
    ])
    buf_vec = _vec_offsets(builder, bufs)
    desc_s = _string(builder, desc)
    tflite.ModelStart(builder)
    tflite.ModelAddVersion(builder, 3)
    tflite.ModelAddOperatorCodes(builder, opcodes)
    tflite.ModelAddSubgraphs(builder, subs)
    tflite.ModelAddDescription(builder, desc_s)
    tflite.ModelAddBuffers(builder, buf_vec)
    model = tflite.ModelEnd(builder)
    builder.Finish(model, file_identifier=b"TFL3")
    return bytes(builder.Output())


def build_encoder(rng) -> bytes:
    """(1,3,512,512) → RESHAPE (1,512,512,3) → CONV k8 s8 →4 → RESHAPE (1,4,64,64)"""
    b = flatbuffers.Builder(1 << 16)
    w = (rng.standard_normal((4, 8, 8, 3)) * 0.05).astype(np.float32)
    bias = np.zeros(4, np.float32)
    bufs = [_buffer(b, b""), _buffer(b, w.tobytes()), _buffer(b, bias.tobytes()),
            _buffer(b, np.array([1, 512, 512, 3], np.int32).tobytes()),
            _buffer(b, np.array([1, 4, 64, 64], np.int32).tobytes())]
    t_in = _tensor(b, [1, 3, 512, 512], "image_nchw", 0)
    t_filt = _tensor(b, [4, 8, 8, 3], "w", 1)
    t_bias = _tensor(b, [4], "b", 2)
    t_s1 = _tensor(b, [4], "shape_nhwc", 3, INT32)
    t_mid = _tensor(b, [1, 512, 512, 3], "nhwc", 0)
    t_conv = _tensor(b, [1, 64, 64, 4], "conv_out", 0)
    t_s2 = _tensor(b, [4], "shape_nchw", 4, INT32)
    t_out = _tensor(b, [1, 4, 64, 64], "latent", 0)
    ops = [_reshape_op(b, 0, 3, 4),          # in(0)+shape(3) → nhwc(4)
           _conv_op(b, 4, 1, 2, 5, stride=8),  # nhwc(4),w(1),b(2) → conv(5)
           _reshape_op(b, 5, 6, 7)]          # conv(5)+shape(6) → latent(7)
    return _finalize(b, [t_in, t_filt, t_bias, t_s1, t_mid, t_conv, t_s2, t_out],
                     ops, [0], [7], bufs,
                     "Gore I2V vae_encoder — pesos de validacion (contrato exacto)")


def build_denoiser(rng) -> bytes:
    """(1,4,16,64,64) → RESHAPE (16,64,64,4) → 2×CONV 3x3 (identidad central) → out"""
    b = flatbuffers.Builder(1 << 16)
    w1 = (rng.standard_normal((4, 3, 3, 4)) * 0.02).astype(np.float32)
    w1[0, 1, 1, 0] += 1.0  # tap central: preserva la señal
    w2 = (rng.standard_normal((4, 3, 3, 4)) * 0.02).astype(np.float32)
    w2[0, 1, 1, 0] += 1.0
    z4, z16 = np.zeros(4, np.float32), np.zeros(16, np.int32)
    bufs = [_buffer(b, b""), _buffer(b, w1.tobytes()), _buffer(b, z4.tobytes()),
            _buffer(b, w2.tobytes()), _buffer(b, z4.tobytes()),
            _buffer(b, np.array([16, 64, 64, 4], np.int32).tobytes()),
            _buffer(b, np.array([1, 4, 16, 64, 64], np.int32).tobytes())]
    t_in = _tensor(b, [1, 4, 16, 64, 64], "latent_video", 0)
    t_f1 = _tensor(b, [4, 3, 3, 4], "w1", 1)
    t_b1 = _tensor(b, [4], "b1", 2)
    t_f2 = _tensor(b, [4, 3, 3, 4], "w2", 3)
    t_b2 = _tensor(b, [4], "b2", 4)
    t_s1 = _tensor(b, [4], "shape_b", 5, INT32)      # 4 dims: (16,64,64,4)
    t_mid = _tensor(b, [16, 64, 64, 4], "video_bhwc", 0)
    t_c1 = _tensor(b, [16, 64, 64, 4], "conv1", 0)
    t_c2 = _tensor(b, [16, 64, 64, 4], "conv2", 0)
    t_s2 = _tensor(b, [5], "shape_out", 6, INT32)    # 5 dims: (1,4,16,64,64)
    t_out = _tensor(b, [1, 4, 16, 64, 64], "denoised", 0)
    ops = [_reshape_op(b, 0, 5, 6),          # in(0)+shape(5) → bhwc(6)
           _conv_op(b, 6, 1, 2, 7, stride=1),  # conv1: w1(1),b1(2) → c1(7)
           _conv_op(b, 7, 3, 4, 8, stride=1),  # conv2: w2(3),b2(4) → c2(8)
           _reshape_op(b, 8, 9, 10)]         # c2(8)+shape(9) → out(10)
    return _finalize(b, [t_in, t_f1, t_b1, t_f2, t_b2, t_s1, t_mid, t_c1, t_c2,
                         t_s2, t_out],
                     ops, [0], [10], bufs,
                     "Gore I2V denoiser_2step — pesos de validacion (contrato exacto)")


def build_decoder(rng) -> bytes:
    """(1,4,64,64) → RESHAPE (1,64,64,4) → CONV 1x1 4→192 → RESHAPE (1,3,512,512)"""
    b = flatbuffers.Builder(1 << 16)
    w = (rng.standard_normal((192, 1, 1, 4)) * 0.05).astype(np.float32)
    bias = np.zeros(192, np.float32)
    bufs = [_buffer(b, b""), _buffer(b, w.tobytes()), _buffer(b, bias.tobytes()),
            _buffer(b, np.array([1, 64, 64, 4], np.int32).tobytes()),
            _buffer(b, np.array([1, 3, 512, 512], np.int32).tobytes())]
    t_in = _tensor(b, [1, 4, 64, 64], "latent", 0)
    t_filt = _tensor(b, [192, 1, 1, 4], "w", 1)
    t_bias = _tensor(b, [192], "b", 2)
    t_s1 = _tensor(b, [4], "shape_bhwc", 3, INT32)
    t_mid = _tensor(b, [1, 64, 64, 4], "bhwc", 0)
    t_conv = _tensor(b, [1, 64, 64, 192], "expanded", 0)
    t_s2 = _tensor(b, [4], "shape_img", 4, INT32)
    t_out = _tensor(b, [1, 3, 512, 512], "image_nchw", 0)
    ops = [_reshape_op(b, 0, 3, 4),          # in(0)+shape(3) → bhwc(4)
           _conv_op(b, 4, 1, 2, 5, stride=1),  # bhwc(4),w(1),b(2) → expanded(5)
           _reshape_op(b, 5, 6, 7)]          # expanded(5)+shape(6) → img(7)
    return _finalize(b, [t_in, t_filt, t_bias, t_s1, t_mid, t_conv, t_s2, t_out],
                     ops, [0], [7], bufs,
                     "Gore I2V vae_decoder — pesos de validacion (contrato exacto)")


def verify(path: str, in_shape, out_shape, rng) -> None:
    from ai_edge_litert.interpreter import Interpreter
    interp = Interpreter(model_path=path)
    interp.allocate_tensors()
    det = interp.get_input_details()[0]
    assert list(det["shape"]) == list(in_shape), f"{path}: input {det['shape']}"
    x = rng.standard_normal(in_shape).astype(np.float32)
    interp.set_tensor(det["index"], x)
    interp.invoke()
    out = interp.get_output_details()[0]
    y = interp.get_tensor(out["index"])
    assert list(y.shape) == list(out_shape), f"{path}: output {y.shape}"
    assert np.isfinite(y).all(), f"{path}: salida no finita"
    print(f"  ✓ {os.path.basename(path)}: {in_shape} → {y.shape} ejecutado OK")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(20261130)

    qm.validate_tensor_contract()
    specs = [
        ("vae_encoder.tflite", build_encoder, qm.IMG_SHAPE, qm.LATENT_FRAME_SHAPE),
        ("denoiser_2step.tflite", build_denoiser, qm.LATENT_VIDEO_SHAPE, qm.LATENT_VIDEO_SHAPE),
        ("vae_decoder.tflite", build_decoder, qm.LATENT_FRAME_SHAPE, qm.FRAME_SHAPE),
    ]
    manifest = []
    for name, fn, in_s, out_s in specs:
        data = fn(rng)
        path = os.path.join(args.out, name)
        with open(path, "wb") as f:
            f.write(data)
        verify(path, in_s, out_s, np.random.default_rng(7))
        sha = hashlib.sha256(data).hexdigest()
        manifest.append({"name": name, "sha256": sha, "bytes": len(data),
                         "kind": "model"})
        print(f"  ✓ {name}: {len(data):,} B  sha256={sha[:16]}…")

    frag = os.path.join(args.out, "manifest_fragment.json")
    with open(frag, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Fragmento de manifiesto en {frag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
