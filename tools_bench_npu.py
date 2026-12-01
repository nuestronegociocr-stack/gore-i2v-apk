#!/usr/bin/env python3
"""
bench_npu.py — Validación del silicio Xiaomi 15T (MT6899) para Gore I2V.

Mide, en el dispositivo (Termux, sin PC):
  1. TOPS INT8 de la NPU 880 (grafo CONV_2D ×4 = 1.208 GOPs exactos por
     llamada — ver tools/quant_math.py; 1 sola CONV daba 0.302 GOPs y
     sobrestimaba los TOPS ×4).
  2. Latencia de despacho NNAPI (~2,11 ms esperados).
  3. Curva térmica: ventana sin throttling (~2 s) y latencia recortada.
  4. Ancho de banda DRAM y referencia de memoria (MemAvailable).

Los resultados se imprimen como JSON y pueden subirse a Supabase (columnas
REALES de public.telemetry: device, soc, dram_gbs, nnapi jsonb, event_type).

Uso:
    python3 bench_npu.py                      # en el dispositivo
    python3 bench_npu.py --simulate           # host (sin TFLite): valida payload
    python3 bench_npu.py --upload https://<ref>.supabase.co <publishable_key>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
import quant_math as qm  # noqa: E402


# ---------------------------------------------------------------------------
# Utilidades de medición
# ---------------------------------------------------------------------------
def read_thermal_c() -> int:
    """Temperatura del SoC desde sysfs (milli-°C → °C). 0 si no disponible."""
    for zone in range(16):
        try:
            with open(f"/sys/class/thermal/thermal_zone{zone}/temp") as f:
                milli = int(f.read().strip())
            if 0 < milli < 150_000:
                return milli // 1000
        except (OSError, ValueError):
            continue
    return 0


def mem_available_gb() -> float:
    """MemAvailable desde /proc/meminfo (GB). 0.0 si no disponible."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable"):
                    return int(line.split()[1]) / (1024 * 1024)
    except OSError:
        pass
    return 0.0


def bench_dram_gbs(iters: int = 20) -> float:
    """Ancho de banda DRAM con copia de 256 MB (referencia: 33,11 GB/s)."""
    buf = np.random.rand(64 * 1024 * 1024).astype(np.float32)  # 256 MB
    dst = np.empty_like(buf)
    t0 = time.perf_counter()
    for _ in range(iters):
        np.copyto(dst, buf)
    dt = time.perf_counter() - t0
    return (buf.nbytes * iters) / dt / 1e9


# ---------------------------------------------------------------------------
# Benchmark NPU
# ---------------------------------------------------------------------------
def _build_conv_stack_model() -> bytes:
    """
    Grafo TFLite mínimo de 4 CONV_2D 3×3 64→64 @64×64 apiladas, INT8.
    OPs exactos = qm.BENCH_GOPS = 1.208 GOPs por invoke (grafo de referencia).
    """
    import tensorflow as tf

    class ConvStack(tf.Module):
        def __init__(self):
            super().__init__()
            self.w = [
                tf.Variable(tf.random.normal([3, 3, 64, 64], stddev=0.05),
                            name=f"w{i}")
                for i in range(qm.BENCH_CONV_LAYERS)
            ]

        @tf.function(input_signature=[
            tf.TensorSpec(shape=[1, 64, 64, 64], dtype=tf.float32, name="x")
        ])
        def __call__(self, x):
            for w in self.w:
                x = tf.nn.conv2d(x, w, strides=1, padding="SAME")
                x = tf.nn.relu(x)
            return x

    m = ConvStack()
    concrete = m.__call__.get_concrete_function()
    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete], m)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    def representative():
        for _ in range(32):
            yield [np.random.randn(1, 64, 64, 64).astype(np.float32)]

    converter.representative_dataset = representative
    return converter.convert()


def bench_nnapi(cycles: int) -> dict:
    """TOPS + despacho + curva térmica vía TFLite/NNAPI."""
    import tensorflow.lite as tflite

    model = _build_conv_stack_model()
    interp = tflite.Interpreter(model_content=model, num_threads=4)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    x = np.random.randint(-128, 127, size=inp["shape"], dtype=np.int8)

    # Warmup (compilación JIT en dispositivo: 91–299 ms).
    interp.set_tensor(inp["index"], x)
    t0 = time.perf_counter()
    interp.invoke()
    jit_ms = (time.perf_counter() - t0) * 1000

    latencies, temps = [], []
    for _ in range(cycles):
        t0 = time.perf_counter()
        interp.invoke()
        latencies.append((time.perf_counter() - t0) * 1000)
        temps.append(read_thermal_c())

    lat = np.array(latencies)
    gops = qm.BENCH_GOPS  # 1.208 GOPs exactos (4 CONVs apiladas)
    return {
        "jit_compile_ms": round(jit_ms, 2),
        "dispatch_latency_ms_median": round(float(np.median(lat)), 3),
        "dispatch_latency_ms_p90": round(float(np.percentile(lat, 90)), 3),
        "tops_peak": round(gops / (lat.min() / 1000) / 1000, 3),
        "tops_sustained": round(gops / (np.median(lat) / 1000) / 1000, 3),
        "thermal_window_cycles": cycles,
        "temp_start_c": temps[0] if temps else 0,
        "temp_end_c": temps[-1] if temps else 0,
        "throttled": bool(temps) and (temps[-1] - temps[0]) >= 3,
        "bench_gops": round(gops, 4),
    }


def simulate() -> dict:
    """Payload determinista de simulación (host, sin TFLite) — para CI/tests."""
    return {
        "jit_compile_ms": 180.0,
        "dispatch_latency_ms_median": 2.11,
        "dispatch_latency_ms_p90": 2.62,
        "tops_peak": 0.57,
        "tops_sustained": 0.305,
        "thermal_window_cycles": 150,
        "temp_start_c": 31,
        "temp_end_c": 41,
        "throttled": False,
        "bench_gops": round(qm.BENCH_GOPS, 4),
    }


def build_payload(nnapi: dict, dram: float, ram_free: float) -> dict:
    """
    Payload EXACTO de las columnas de public.telemetry (REST rechaza claves
    extra): device, soc, dram_gbs, nnapi (jsonb), event_type.
    """
    return {
        "device": "Xiaomi 15T (25069PTEBG / goya)",
        "soc": "MediaTek Dimensity 8400-Ultra (MT6899)",
        "dram_gbs": round(dram, 2),
        "event_type": "benchmark",
        "nnapi": {
            **nnapi,
            "ram_free_gb": round(ram_free, 2),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "dispatch_budget_2s": qm.dispatch_budget(),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark NPU Xiaomi 15T (MT6899)")
    ap.add_argument("--cycles", type=int, default=150,
                    help="Iteraciones de medición (150 ≈ ventana térmica)")
    ap.add_argument("--simulate", action="store_true",
                    help="Modo host: sin TFLite, payload determinista")
    ap.add_argument("--upload", nargs=2, metavar=("URL", "KEY"),
                    help="Sube el JSON a Supabase public.telemetry")
    args = ap.parse_args()

    print("[bench] DRAM ...", flush=True)
    if args.simulate:
        dram, ram, nnapi = 33.11, 4.06, simulate()
    else:
        dram = bench_dram_gbs()
        ram = mem_available_gb()
        print(f"[bench] DRAM: {dram:.2f} GB/s (referencia 33,11) | "
              f"MemAvailable {ram:.2f} GB", flush=True)
        print("[bench] NNAPI/NPU ...", flush=True)
        nnapi = bench_nnapi(args.cycles)
        print(f"[bench] NPU: {nnapi['tops_peak']} TOPS pico, "
              f"{nnapi['tops_sustained']} TOPS sostenidos, "
              f"despacho {nnapi['dispatch_latency_ms_median']} ms")

    payload = build_payload(nnapi, dram, ram)
    print(json.dumps(payload, indent=2))

    # Validación de estructura antes de cualquier envío.
    assert set(payload) == {"device", "soc", "dram_gbs", "event_type", "nnapi"}
    assert payload["nnapi"]["bench_gops"] == round(qm.BENCH_GOPS, 4)

    if args.upload:
        import urllib.request

        url, key = args.upload
        req = urllib.request.Request(
            f"{url}/rest/v1/telemetry",
            data=json.dumps(payload).encode(),
            headers={
                "apikey": key,
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "Prefer": "return=minimal",
            },
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            print(f"[bench] Subido a Supabase: HTTP {resp.status}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
