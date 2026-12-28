# Contributing to `ngspice-accel`

Thank you for your interest in improving `ngspice-accel`!

## Scope

- This repository focuses on **native macOS / Apple Silicon acceleration** for `ngspice-47` using `Accelerate.framework` FP64 sparse solvers and ARM64 NEON SIMD8 kernels — with **zero CUDA** and **zero external solver dependencies**.
- Shared pure-C patches (`patches/`) are derived from [`kentaroy47/ngspice-cuda`](https://github.com/kentaroy47/ngspice-cuda). Keep macOS-specific changes isolated to `src/accelerate_klu_hook.h`, `src/b4v5_neon_shim.h`, and `scripts/build_ngspice_macos.sh` when possible.

## Local Build & Verification

```bash
# Build CLI + shared library
BUILD_SHARED=1 ./scripts/build_ngspice_macos.sh

# Pure-stdlib benchmark & parity suite (no numpy required)
python3 ./bench/bench_vs_local.py

# ARM64 NEON BSIM4v5 + ASAP7 OSDI suite (run setup once first)
bash bench/asap7_osdi/setup_asap7_osdi.sh
python3 ./bench/bench_asap7_bsim4v5_macos.py
```

## Guidelines

1. **Pure stdlib in benchmark/verification scripts**: Default macOS `python3` environments may lack a working `numpy` install; avoid introducing required Python dependencies.
2. **Verify accuracy alongside speed**: Report waveform `RMS` / `max|dV|` (or `max_rel` for `.ac`/`.noise`/`.sp`) against stock KLU (`NGSPICE_ACCEL=0` or Homebrew `ngspice`).
3. **Do not commit generated artifacts or proprietary PDKs**: Keep `.dat`, `.raw`, `.log`, `.osdi`, `.dylib`, `build/`, `install_macos/`, and `asap7_env/` out of git.
4. **Pull requests**: Include your macOS version, Apple Silicon chip, exact build flags, and before/after benchmark numbers.
