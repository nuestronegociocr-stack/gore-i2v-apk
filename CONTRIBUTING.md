# Contributing to Gore I2V

Thanks for helping make on-device video generation better. This project treats
engineering as science: **every claim needs a measurement, every change needs a gate**.

## How to contribute

1. **Fork + branch** from `main`.
2. **Keep the contracts**: tensor shapes in `docs/BLUEPRINT_REPRODUCIBILIDAD.md` §1.1 are
   normative. If you change a model signature, update the contract, the JNI layer and
   `tools/verify_and_manifest.py` in the same PR.
3. **Run the gates locally** before pushing (CI runs them too):
   ```bash
   python3 tools/test_quant_math.py            # 16/16 math tests
   python3 tools_convert_to_tflite.py --dry-run
   python3 tools/verify_and_manifest.py --models-dir models --repo you/repo
   ```
4. **Measure it**: performance claims need benchmark numbers (`tools_bench_npu.py`) with the
   device/SoC stated.

## Especially welcome

- 📱 Device validation on other MT68xx / Dimensity / Snapdragon SoCs (NNAPI + fallback paths).
- 🧪 Calibration datasets better than synthetic noise for W8A16 KL calibration.
- ⚡ Latency wins on the CPU↔NPU transfer path (the measured bottleneck: 0.59 GB/s INT8).
- 🌍 Translations of the docs.

## Code style

- Kotlin: idiomatic, coroutines for I/O, no hidden main-thread work.
- C++17: RAII, no raw `new/delete` outside owners, every buffer sized from the tensor contract.
- Python tools: deterministic (fixed seeds), `py_compile` clean, type hints where they clarify.

## Reporting bugs

Use the bug template and include: device, SoC, Android version, app version, and the
telemetry event id (if enabled) — it makes reproducing 10× faster.
