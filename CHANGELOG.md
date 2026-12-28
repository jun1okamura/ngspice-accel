# Changelog

All notable changes to `ngspice-accel` are documented in this file.

## [0.1.0] — 2026-12-28 (Initial Public Release)

First public release of **`ngspice-accel`**: native Apple Silicon (`Accelerate.framework` FP64) sparse direct LU acceleration and ARM64 NEON SIMD8 `BSIM4v5` evaluation for `ngspice-47`, with **zero CUDA** and **zero external solver dependencies**.

### Added
- **Apple Accelerate FP64 Backend (`src/accelerate_klu_hook.h`)**:
  - Drop-in replacement for `ngspice-47`'s KLU hook using IEEE-754 FP64 `SparseFactorizationLU` (`macOS 15.5+`) and parallel `MT-METIS` ordering (`macOS 26.0+`).
  - Automatic pivot-mode latch (`LU-Unpivoted → SPP → TPP`).
  - Complex FP64 solver for `.ac`, `.noise`, `.sp`, and `.sp+NOISE` with column-by-column `DenseVector_Complex_Double` workaround for the macOS 27.2.1 `SparseGetTranspose()` multi-RHS adjoint bug (`max_rel = 7.49e-9`).
  - Tier `L2-W` exact/KCL-gated partial-row Sherman-Morrison-Woodbury and Tier `L2-K` matrix-free stale-LU Right-GMRES (CGS2, auto-gated at `R_est ≥ 5.5`).
- **ARM64 NEON `BSIM4v5` 8-Lane SoA Engine (`src/b4v5_neon_shim.h`, `src/b4v5_simd8.cpp`)**:
  - Exact IEEE-754 ARM64 NEON (`float64x2_t × 4`) implementation of all 24 AVX-512F intrinsics used by `src/b4v5_simd8.cpp`.
  - Verified with `NGSPICE_BSIM4_SIMD8_VERIFY=1` across 2,048 / 2,048 MOSFETs (`mismatches = 0`, `max_abs = 3.053e-16`).
- **macOS Build Script & Python API**:
  - `scripts/build_ngspice_macos.sh` builds both CLI (`install_macos/bin/ngspice`) and shared library (`BUILD_SHARED=1`, `install_macos/lib/libngspice.dylib`).
  - Zero-parse in-process Python API (`pyngspice-accel` package, module name `pyngspice_cuda` for upstream compatibility) supporting `tran()`, `dc()`, `sp()`, and zero-reparse sweeps.
- **Reused Upstream `ngspice-cuda` v1.4.0 Pure-C Optimizations**:
  - `patches/ngspice-47-cuda-cudss.patch` and `patches/upstream_prs/` (RCR condensation including freq-bounded RF RCR, flat OpenMP `OSDIload`/`trunc`, Arena `CKTsetup`, `O(1)` `KLUbindLookup`, coupled RLCK Tier-1 support).
- **ASAP7 7nm FinFET OSDI Support on macOS arm64**:
  - `bench/asap7_osdi/setup_asap7_osdi.sh` adapted for macOS arm64 `OpenVAF-Reloaded v24.0.3mob` with `shasum -a 256` fallback.
  - Pure-stdlib benchmark suites: `bench/bench_vs_local.py` and `bench/bench_asap7_bsim4v5_macos.py` (using `rusage all`).

### Measured Benchmarks (Apple M5 Max, 18-core / 64 GB, macOS 27.2.1 vs Homebrew `ngspice-47` KLU)
- **`bench_vs_local.py` (PDK-free CMOS + 3D RC-PEX)**:
  - `medium` `.tran` (`N=14,119`): `59.21 s` → **`3.84 s` (`15.4×`, `cons`) / `3.67 s` (`16.1×`, `mod`)**
  - `medium` `.dc` (`51-pt`): `7.52 s` → **`0.60 s` (`12.6×`, `max|dV|=4.07e-10 V`)**
  - `medium` `.ac` (`F=201`): `18.17 s` → **`2.24 s` (`8.10×`)**
  - Dense 3D 4-port `.sp` (`N=13.8k`, `F=100`): `7.92 s` → **`1.15 s` (`6.87×`, `max_rel=0.00`)**
  - `large` `.ac` (`N=35.6k`, `F=41`): `41.72 s` → **`2.16 s` (`19.3×`)**
  - `large` `.tran` (`N=35,575`, `lu=7.00M`): **`524.17 s` → `9.35 s` (`56.1×`, `cons`, `RMS 14.7 µV`) / `8.86 s` (`59.2×`, `mod`, `RMS 5.82 mV`)**
- **ASAP7 7nm FinFET (`BSIM-CMG 107.0` OSDI) RC+CC PEX**:
  - `small` (`N=6,691`): `30.49 s` → **`1.84 s` (`16.5×`, `cons`) / `1.37 s` (`22.3×`, `mod`)**
  - `medium` (`N=14,179`): `107.45 s` → **`3.17 s` (`33.9×`, `cons`) / `2.37 s` (`45.3×`, `mod`)**
  - `large` (`N=35,867`, `lu_KLU=14.37M`): **`2,241.79 s` → `9.53 s` (`235.2×`, `cons`, `RMS 3.68 µV`) / `7.80 s` (`287.4×`, `mod`, `RMS 1.26 mV`)**
  - `xlarge` (`N=60,435`, `lu_KLU=26.47M`): **`5,455.50 s` → `18.78 s` (`290.5×`, `cons`, `RMS 5.19 µV`) / `15.26 s` (`357.4×`, `mod`, `RMS 0.87 mV`)**
  - TT / FF / SS corner sweep verified on `medium` and `xlarge` (`12/12` runs `latches=0`, `singular=0`, StrongARM `PASS`, `FF < TT < SS` trip delay).

### Documentation & Legal
- Updated `LICENSE` to preserve upstream `ngspice-cuda contributors`, add `ngspice-accel contributors`, and replace CUDA/cuDSS third-party notices with Apple Accelerate, Homebrew, and optional ASAP7/OpenVAF references.
- Fixed stale `NGSPICE_ACCEL_GMRES_RTOL` default comment (`1e-10` → `1e-8`) in `src/accelerate_klu_hook.h`.
- Added badges, `pip install` & ASAP7 reproduction commands, and a Known Limitations section to `README.md`.
