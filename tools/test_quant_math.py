#!/usr/bin/env python3
"""
test_quant_math.py — Pruebas unitarias deterministas del núcleo matemático.
Ejecutar:  python3 tools/test_quant_math.py
"""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quant_math as qm  # noqa: E402


class TestTensorContract(unittest.TestCase):
    def test_contract(self):
        qm.validate_tensor_contract()  # no debe lanzar

    def test_elems(self):
        self.assertEqual(qm.IMG_ELEMS, 196_608)          # 3×256×256
        self.assertEqual(qm.LATENT_FRAME_ELEMS, 4_096)   # 4×32×32
        self.assertEqual(qm.LATENT_VIDEO_ELEMS, 32_768)  # 8 frames × 4×32×32

    def test_latent_video_is_frames(self):
        self.assertEqual(qm.LATENT_VIDEO_ELEMS,
                         qm.LATENT_FRAME_ELEMS * qm.NUM_FRAMES)


class TestOpsCounters(unittest.TestCase):
    def test_single_conv(self):
        # 1 CONV 3x3 64→64 @64x64 = 150,994,944 MACs = 0.302 GOPs
        self.assertEqual(qm.conv2d_ops(64, 64, 64, 3), 150_994_944 * 2)

    def test_bench_stack_matches_blueprint(self):
        # 4 CONVs apiladas = 1.208 GOPs (referencia medida del blueprint)
        self.assertAlmostEqual(qm.BENCH_GOPS, 1.207959552, places=6)

    def test_pipeline_gops(self):
        r = qm.pipeline_gops()
        self.assertGreater(r["gops"], 5.0)  # 256²×8f: ~9.5 GOPs estimados
        self.assertLess(r["gops"], 90.0)
        self.assertAlmostEqual(r["gops"], 2 * r["gmacs"], places=6)


class TestQuantization(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)

    def test_int8_per_channel_beats_per_tensor(self):
        # Pesos por canal con desbalance de escala (caso real de convs).
        w = self.rng.standard_normal((64, 32))
        w[0] *= 100.0  # canal outlier
        xq_t, _ = qm.symmetric_quantize(w, 8, per_channel=False)
        xq_c, _ = qm.symmetric_quantize(w, 8, per_channel=True)
        self.assertGreater(qm.sqnr_db(w, xq_c), qm.sqnr_db(w, xq_t) + 10.0)

    def test_int16_beats_int8(self):
        x = self.rng.standard_normal((256, 256))
        xq8, _ = qm.symmetric_quantize(x, 8)
        xq16, _ = qm.symmetric_quantize(x, 16)
        self.assertGreater(qm.sqnr_db(x, xq16), qm.sqnr_db(x, xq8) + 30.0)

    def test_sqnr_gaussian_int8_range(self):
        # Simetría uniforme sobre gaussiana: ~38–45 dB (cola limitada por amax).
        x = self.rng.standard_normal((512, 512))
        xq, _ = qm.symmetric_quantize(x, 8)
        s = qm.sqnr_db(x, xq)
        self.assertGreater(s, 30.0)
        self.assertLess(s, 50.0)


class TestKLCalibration(unittest.TestCase):
    def test_kl_objective_improves_on_heavy_tail(self):
        # Cola pesada: 0.05% de valores a 100σ (outliers de atención).
        rng = np.random.default_rng(7)
        x = rng.standard_normal(200_000)
        idx = rng.choice(x.size, size=100, replace=False)
        x[idx] *= 100.0
        res = qm.kl_calibrate(x)
        # El objetivo KL debe ser menor (mejor) que con amax, y el clip menor.
        self.assertLess(res["kl"], res["kl_amax"])
        self.assertLess(res["clip"], float(np.abs(x).max()) * 0.9)

    def test_gaussian_no_harm(self):
        # Sin outliers el clip queda cerca de amax (no destruye la distribución).
        rng = np.random.default_rng(3)
        x = rng.standard_normal(50_000)
        res = qm.kl_calibrate(x)
        self.assertLessEqual(res["clip"], float(np.abs(x).max()))
        self.assertGreater(res["clip"], float(np.abs(x).max()) * 0.5)


class TestThermalBudget(unittest.TestCase):
    def test_default_budget(self):
        # 2.0 s / 2.11 ms ≈ 947 llamadas
        self.assertEqual(qm.dispatch_budget(2.0, 2.11), 947)

    def test_two_denoise_calls_fit(self):
        # El pipeline real usa 2 llamadas de denoiser + 1 enc + 16 dec = 19.
        self.assertLessEqual(19, qm.dispatch_budget())


class TestNv12(unittest.TestCase):
    def test_sizes(self):
        px = np.zeros((8, 8, 3), dtype=np.uint8)
        out = qm.rgba_to_nv12(px)
        self.assertEqual(out.size, 8 * 8 * 3 // 2)
        self.assertEqual(out.dtype, np.uint8)

    def test_gray_gives_neutral_chroma(self):
        px = np.full((4, 4, 3), 128, dtype=np.uint8)
        out = qm.rgba_to_nv12(px)
        y_plane, uv = out[:16], out[16:]
        # BT.601 limitado: gris 128 → Y≈126, UV≈128 (neutro).
        self.assertTrue(np.all(np.abs(y_plane.astype(int) - 126) <= 2))
        self.assertTrue(np.all(np.abs(uv.astype(int) - 128) <= 2))

    def test_deterministic(self):
        rng = np.random.default_rng(11)
        px = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
        a = qm.rgba_to_nv12(px)
        b = qm.rgba_to_nv12(px)
        self.assertTrue(np.array_equal(a, b))


if __name__ == "__main__":
    unittest.main(verbosity=2)
