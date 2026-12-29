# ngspice-accel

[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)
[![Platform: macOS Apple Silicon](https://img.shields.io/badge/Platform-macOS%20Apple%20Silicon-black.svg)](#requirements)
[![Solver: Apple Accelerate FP64](https://img.shields.io/badge/Solver-Apple%20Accelerate%20FP64-0A84FF.svg)](#why-apple-accelerate-instead-of-metal-gpu)

**Native Apple Silicon (`Accelerate` FP64) Accelerator for Large Post-Layout RC-PEX in `ngspice-47`**

Inspired by [`kentaroy47/ngspice-cuda`](https://github.com/kentaroy47/ngspice-cuda), **`ngspice-accel`** brings IEEE-754 **FP64** sparse direct LU acceleration, `.ac`/`.noise`/`.sp` complex solving, in-memory passive RCR condensation, and fast OpenMP frontend/device evaluation to **macOS on Apple Silicon** — with **zero CUDA, zero Metal GPU emulation, and zero external solver dependencies**.

---

## Why Apple Accelerate Instead of Metal GPU?

- Apple Silicon GPUs (M1–M5 Max) have **no native hardware FP64 execution units**, and Metal / MPS / Metal 4 do not ship a sparse direct LU solver (`PAQ = LU` with pivoting and nested dissection).
- Post-layout RC-PEX matrices routinely exhibit extreme conditioning (`κ ≥ 10⁸`, zero-diagonal ideal `VSRC` stamps, sub-mΩ stubs), where naive FP32 LU + FP64 iterative refinement stalls (empirically requiring 8+ IR iterations even with `1 mΩ` stubs on M5 Max, making it slower than native FP64).
- **Apple's built-in `Accelerate` Sparse Solvers** provide multi-threaded IEEE-754 **FP64** `SparseFactorizationLU` (`macOS 15.5+`) and parallel **`MT-METIS`** nested dissection (`macOS 26.0+`) over Unified Memory — delivering massive speedups with zero PCIe transfer overhead and zero extra libraries to install.

---

## Measured Benchmarks (Apple M5 Max, macOS 27.2.1)

![ngspice-accel transient runtime comparison on Apple M5 Max](docs/benchmark_speedup.svg)

Compared apples-to-apples against **Homebrew `/opt/homebrew/bin/ngspice`** (`ngspice-47`, KLU enabled, no OpenMP) on the exact same machine using `bench/bench_vs_local.py`:

| Benchmark | Analysis / Size | Homebrew `ngspice` (KLU) | **`ngspice-accel`** | **Speedup** | Parity / Notes |
|---|---|---:|---:|---:|---|
| **`schematic` `.tran`** | `N=839` *(pre-layout)* | `0.664 s` tran *(wall `0.692 s`)* | **`0.512 s`** tran *(auto KLU+OMP)* | **`1.30×`** tran | Auto-stays on KLU below `MIN_N=3000` |
| **`medium` `.tran` (`cons`)** | `N=14,119`, `lu=1.62M` | `59.21 s` tran *(wall `61.09 s`)* | **`3.84 s`** tran *(wall **`4.15 s`**)* | **`15.4×`** tran | `out_last RMS = 0.57 mV` |
| **`medium` `.tran` (`mod`)** | `N=14,119`, `lu=1.62M` | `59.21 s` tran *(wall `61.09 s`)* | **`3.67 s`** tran *(wall **`4.02 s`**)* | **`16.1×`** tran | `out_last RMS = 4.95 mV` |
| **`medium` `.dc`** | `N=14,119`, 51-pt `Vclk` | `7.52 s` wall | **`0.60 s`** wall | **`12.6×`** wall | `max\|dV\| = 4.07e-10 V` |
| **`medium` `.ac`** | `N=14,119`, `F=201` (`10 Hz–1 GHz`) | `18.17 s` wall | **`2.24 s`** wall | **`8.10×`** wall | Complex FP64 (`LU-SPP`, `MT-METIS`) |
| **Dense 3D 4-port `.sp`** | `N=13.8k`, `F=100`, `nrhs=4` | `7.92 s` wall | **`1.15 s`** wall | **`6.87×`** wall | **`max_rel = 0.00e+00`** |
| **`large` `.ac`** | `N=35.6k`, `F=41` (`10 Hz–100 kHz`) | `41.72 s` wall | **`2.16 s`** wall | **`19.3×`** wall | 3D coupled RC-PEX |
| **`large` `.tran` (`cons`)** | `N=35,575`, `lu=7.00M` | **`524.17 s`** tran *(wall `542.42 s`)* | **`9.35 s`** tran *(wall **`10.23 s`**)* | **`56.1×`** tran *(wall `53.0×`)* | `L2-K` `66.3%`, `out_last RMS = 14.7 µV` |
| **`large` `.tran` (`mod`)** | `N=35,575`, `lu=7.00M` | **`524.17 s`** tran *(wall `542.42 s`)* | **`8.86 s`** tran *(wall **`10.05 s`**)* | **`59.2×`** tran *(wall `54.0×`)* | `L2-K` `72.5%`, `out_last RMS = 5.82 mV` |

Additional exact complex parity checks (`conservative`, RCR OFF, vs. same-binary KLU):
- **`.noise`** (`N=6.0k`, active CMOS LNA + PEX, `F=126`, adjoint `A^T`): `max_rel = 2.333e-8`
- **4-port `.sp`** (`N=6.0k`, `F=100`, `nrhs=4`): `max_rel = 8.548e-9`
- **2-port Active LNA `.sp+NOISE`** (`N=6.0k`, `F=80`, `nrhs=2`, adjoint `A^T`): `max_rel = 7.488e-9`

### ASAP7 7nm FinFET (`BSIM-CMG 107.0` OSDI) RC+CC PEX (Apple M5 Max)

Using native macOS arm64 `OpenVAF-Reloaded v24.0.3mob` (`bsimcmg107.osdi`, compiled in `1.11 s`) via `bench/asap7_osdi/setup_asap7_osdi.sh` and `bench/bench_asap7_bsim4v5_macos.py`:

| Preset | `N` / `lu_nnz` | Homebrew `ngspice` (KLU) | **`ngspice-accel` (`cons`)** | **`ngspice-accel` (`mod`)** | StrongARM |
|---|---:|---:|---:|---:|---|
| **`schematic`** | `209` / `1.3k` | `0.08 s` | **`0.07 s`** (`1.2×`, `RMS 4.1 µV`) | **`0.05 s`** (`1.7×`) | `PASS` |
| **`small`** | `6,691` / `0.96M` | `30.49 s` | **`1.84 s`** (**`16.5×`**, `RMS 18.9 µV`) | **`1.37 s`** (**`22.3×`**) | `PASS` |
| **`medium`** | `14,179` / `2.45M` | `107.45 s` | **`3.17 s`** (**`33.9×`**, `RMS 3.5 µV`) | **`2.37 s`** (**`45.3×`**) | `PASS` |
| **`large`** | `35,867` / `14.37M` | **`2,241.79 s`** *(wall `2,242.31 s`)* | **`9.53 s`** (**`235.2×`**, `RMS 3.68 µV`) | **`7.80 s`** (**`287.4×`**, `RMS 1.26 mV`) | `PASS` |
| **`xlarge`** | `60,435` / `26.47M`* | **`5,455.50 s`** *(wall `5,456.29 s`)* | **`18.78 s`** (**`290.5×`**, `RMS 5.19 µV`) | **`15.26 s`** (**`357.4×`**, `RMS 0.87 mV`) | `PASS` |

*\*`xlarge` `lu_nnz = 26.47M` is the measured Homebrew KLU fill-in (`fill-in = 26.02M`, `fac = 5,420.04 s` / `99.4%` of tran; `942` iters, `178` acc / `65` rej — exact same trajectory as `conservative`, `RSS = 916 MB`; upstream cuDSS reports `lu_nnz = 11.65M` due to different ordering/pivoting). `ngspice-accel`: `N=60,435` (`60,145` after `moderate` RCR, `289` nodes eliminated), `nnz=451k`, `LU-Unpivoted` + `MT-METIS`, `L2-K` `58.5%` (`cons`) / `69.0%` (`mod`), `latches=0`, `singular=0`, peak RSS `558 MB` (`cons`) / `565 MB` (`mod`), StrongARM `0.7000/0.0000 V`. For reference, upstream `ngspice-cuda` on RTX PRO 6000 reports `conservative 8.44 s` / `moderate 4.35 s` (`M5 Max` is `2.23×` / `3.51×` of discrete Blackwell GPU tran time with zero CUDA).*

ASAP7 TT / FF / SS corner sweep (`ngspice-accel`, `latches=0`, `singular=0` on all 12 runs):

| Preset / Corner | `cons` tran (wall) | `mod` tran (wall) | `L2-K` (`cons` / `mod`) | StrongARM trip (`cons` / `mod`) | `cons-mod` `dp` RMS | StrongARM |
|---|---:|---:|---:|---:|---:|---|
| **`medium` / TT** | `2.92 s` (`3.07 s`) | `2.35 s` (`2.53 s`) | — | `68.9` / `64.3 ps` | `1.18 mV` | `PASS` |
| **`medium` / FF** | `3.19 s` (`3.33 s`) | `2.69 s` (`2.86 s`) | — | `58.9` / `57.5 ps` | `1.25 mV` | `PASS` |
| **`medium` / SS** | `2.69 s` (`2.83 s`) | `2.39 s` (`2.57 s`) | — | `83.6` / `78.5 ps` | `1.38 mV` | `PASS` |
| **`xlarge` / TT** | `18.78 s` (`19.34 s`) | `15.26 s` (`16.34 s`) | `58.5%` / `69.0%` | `64.6` / `67.3 ps` | `0.87 mV` | `PASS` |
| **`xlarge` / FF** | `21.35 s` (`21.96 s`) | `17.90 s` (`19.02 s`) | `58.2%` / `68.6%` | `57.2` / `59.3 ps` | `0.88 mV` | `PASS` |
| **`xlarge` / SS** | `17.01 s` (`17.67 s`) | `13.86 s` (`15.02 s`) | `58.0%` / `68.8%` | `76.3` / `80.9 ps` | `0.90 mV` | `PASS` |

*(At `N=14,179` (`medium`), `L2-K` remains idle below its `R_est ≥ 5.5` auto-threshold; at `N=60,435` (`xlarge`, `R_est ≈ 10.3×`), `L2-K` skips 58%–69% of LU refactors across all corners. Trip delay is measured from the `0.30 ns` clock edge to `|V(outp) - V(outn)| ≥ 0.35 V`.)*

### ARM64 NEON `BSIM4v5` 8-Lane SoA Engine (`src/b4v5_neon_shim.h`)

- Exact IEEE-754 ARM64 NEON (`float64x2_t × 4 = 8 lanes`) implementation of all 24 AVX-512F intrinsics used by `src/b4v5_simd8.cpp`, keeping the BSIM4.5 physics verbatim.
- Verified with `NGSPICE_BSIM4_SIMD8_VERIFY=1` across **2,048 / 2,048 MOSFETs**: `mismatches = 0`, `max_abs = 3.053e-16`.
- **2,048-MOS SKY130-style `BSIM4v5` RC+CC PEX**: Homebrew KLU `37.12 s` → **`ngspice-accel` `2.19 s` (`16.9×` wall, `RMS = 4.68 µV` vs. Homebrew, `1.32 nV` vs. scalar)**.
- **8,192-MOS `BSIM4v5` (`rbodymod=1`, load-bound)**: `NEON8` load **`1.27×` (1T) / `1.20×` (8T)** faster than scalar OMP (`0.40 → 0.32 s`), and **`2.10×` tran / `3.0×` load** vs. Homebrew KLU (`0.93 → 0.31 s`).
- *(No proprietary foundry/real-chip PEX netlists are bundled; `bench/bench_asap7_bsim4v5_macos.py` provides the reproducible SKY130-style `BSIM4v5` RC+CC PEX benchmark.)*

### External Benchmarks: `BeGAN` PDN & `OpenYield` 6T SRAM

Full report: [`docs/began_openyield_benchmarks.md`](docs/began_openyield_benchmarks.md) (external datasets under `~/Local_build/bench-deps/`, not vendored).

- **`BeGAN-benchmarks` (OpenROAD / OpeNPDN DC IR-drop, `9.7k` → `280k` nodes)**:
  - On **`sky130_jpeg_irreg` (`N=280,388`, `lu_nnz=5.45M`)**, numeric `fac` drops **`91.1 ms → 31.7 ms` (`2.87×`, 2 calls)** and analysis time drops **`0.703 s → 0.372 s` (`1.89×`)** with **`max|dV| = 0.000e+00 V`**, `latches=0`, `singular=0`, and RSS `836–943 MB` (single-point `.op` wall time is 92%–97% netlist parsing).
- **`OpenYield` (6T SRAM macro + distributed RC, `uic`)** — `NGSPICE_ACCEL_MIN_FILL=6.0` + parallel gather `BSIM4LoadRhsMat` (`NGSPICE_B4_PAR_STAMP=1`) + `num_threads=8`:

| Array | `N` (`nnz`) | `fill_est` | Homebrew KLU | Pre-gate ACC | `MIN_FILL` (`par=0`) | **`ngspice-accel` (`par=1`)** | Speedup (vs Home / Pre-gate) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`16×16`** | `17,933` (`125.7k`) | **`2.84×`** | `13.75 s` | `17.41 s` | `7.81 s` (`load 2.64 s`) | **`6.87 s`** (`load 1.93 s`, `RMS 2.25e-11 V`) | **`2.00×` / `2.54×`** |
| **`32×32`** | `49,462` (`350.5k`) | **`2.85×`** | `40.15 s` | `42.68 s` | `29.00 s` (`load 9.80 s`) | **`25.33 s`** (`load 5.90 s`, `RMS 2.24e-12 V`) | **`1.59×` / `1.69×`** |

*(Ultra-sparse 6T SRAM arrays have only `5%–17%` KLU fill-in and a single `99.4%` irreducible BTF block; `MIN_FILL=6.0` keeps `KLU` while parallel gather-by-destination `BSIM4LoadRhsMat` cuts `Matrix load` by **`1.66×` (`9.80 → 5.90 s`)** on `32×32` with zero atomics and deterministic ordering. RC-PEX/PDN meshes stay well above `6.0×`: `BeGAN` `7.43×`, `ASAP7 small` `14.77×`, `CMOS medium` `17.00×`.)*

---

## Requirements

- macOS **15.5+** (`SparseFactorizationLU`); **macOS 26.0+** recommended for parallel `SparseOrderMTMetis`
- Apple Silicon Mac + Xcode Command Line Tools (`clang`, `make`)
- Homebrew packages:
  ```bash
  brew install bison flex libomp suite-sparse
  ```

---

## Quick Start

```bash
# Build CLI binary (install_macos/bin/ngspice)
./scripts/build_ngspice_macos.sh

# Build BOTH CLI and shared library (install_macos/lib/libngspice.dylib)
BUILD_SHARED=1 ./scripts/build_ngspice_macos.sh

# Run with Accelerate FP64 (default, auto-enabled for N >= 3000)
OMP_NUM_THREADS=8 ./install_macos/bin/ngspice -b your_pex_deck.cir

# Conservative exact mode
OMP_NUM_THREADS=8 NGSPICE_CUDSS_PRESET=conservative ./install_macos/bin/ngspice -b your_pex_deck.cir

# Compare against stock KLU using the exact same binary
OMP_NUM_THREADS=8 NGSPICE_ACCEL=0 ./install_macos/bin/ngspice -b your_pex_deck.cir

# Reproduce the benchmark suite vs. local Homebrew ngspice (pure stdlib, no numpy needed)
python3 ./bench/bench_vs_local.py

# Reproduce ASAP7 7nm FinFET OSDI setup + xlarge run (macOS arm64 OpenVAF-Reloaded)
bash bench/asap7_osdi/setup_asap7_osdi.sh
python3 bench/asap7_osdi/gen_asap7_pex_bench.py --preset xlarge \
  --asap7-dir bench/asap7_osdi/asap7_env --corner tt --out vs_local_out/asap7_xlarge.cir
OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE ./install_macos/bin/ngspice -b vs_local_out/asap7_xlarge.cir
```

> **Note on benchmark scripts:** `bench/run_bench.sh` and `bench/asap7_osdi/run_asap7_bench.sh` are preserved verbatim from upstream `ngspice-cuda` (using `NGSPICE_CUDSS=0/1` naming and requiring `numpy` for `GPU_ONLY=1` checks). On macOS, prefer the pure-stdlib runners `bench/bench_vs_local.py` and `bench/bench_asap7_bsim4v5_macos.py` (or pass `NGSPICE_CUDSS_PRESET` / `NGSPICE_ACCEL` directly as shown above).

### Zero-Parse Python API (`pyngspice-accel` / `pyngspice_cuda`)

Install the package metadata in editable mode (zero required Python dependencies; `numpy` is optional):

```bash
python3 -m pip install --no-build-isolation -e .
```

The distribution name is `pyngspice-accel` (see [pyproject.toml](pyproject.toml)); for drop-in compatibility with upstream `ngspice-cuda`, the importable module name remains `pyngspice_cuda`.

```python
import pyngspice_cuda as pg

with pg.NgspiceCudaSession(preset="moderate", use_gpu=True, omp_threads=8) as sim:
    sim.source("your_pex_deck.cir")   # Auto-loads install_macos/lib/libngspice.dylib
    sim.tran("0.1n", "2.0n")
    v_out = sim.vector("v(out_15)")
    sim.set_temp(85.0)                # Zero-reparse corner sweep
    sim.tran("0.1n", "2.0n")
```

---

## Key Environment Variables

| Variable | Default | Description |
|---|---:|---|
| `NGSPICE_ACCEL` | `1` | `1` = Apple Accelerate FP64 LU, `0` = stock CPU KLU |
| `NGSPICE_ACCEL_MIN_N` | `3000` | Minimum matrix dimension `N` routed to Accelerate |
| `NGSPICE_B4_PAR_STAMP` | `1` | Parallel gather-by-destination `BSIM4LoadRhsMat` stamp scatter (`n_inst >= 128`, `0` = sequential) |
| `NGSPICE_ACCEL_MIN_FILL` | `6.0` | Auto-fallback to KLU when `sym.factorSize_Double/8/nnz < min_fill` (`0` = force Accelerate) |
| `NGSPICE_ACCEL_PIVOT` | `unpiv` | `unpiv` (auto-latches `Unpiv → SPP → TPP`), `spp`, or `tpp` |
| `NGSPICE_ACCEL_ORDER` | `mtmetis` | `mtmetis` (macOS 26+), `metis`, `amd`, or `default` |
| `NGSPICE_ACCEL_WOODBURY` | `1` | Exact cached partial-row Sherman-Morrison-Woodbury (`L2-W`) |
| `NGSPICE_ACCEL_GMRES` | `1` | Exact matrix-free stale-LU Right-GMRES (`L2-K`, auto `R_est ≥ 5.5`) |
| `NGSPICE_ACCEL_GMRES_RTOL` | `1e-8` | Relative residual target for `L2-K` |
| `NGSPICE_ACCEL_AC` | `1` | Accelerate complex FP64 solver for `.ac` / `.noise` / `.sp` |
| `NGSPICE_ACCEL_VERBOSE` | `1` | Print solver init/summary counters (`0` = quiet) |
| `NGSPICE_CUDSS_PRESET` | `moderate` | `conservative` (exact stepping, RCR off) or `moderate` (default) |

---

## Engineering Notes

- **Zero CUDA code**: All CUDA kernels (`*.cu`) and `cuDSS` code from `ngspice-cuda` are intentionally excluded. `src/accelerate_klu_hook.h` implements the hook interface cleanly on top of Apple's `Accelerate.framework` (`otool -L` links only `Accelerate`, `libomp`, `libc++`, and `libSystem`), and `src/b4v5_simd8.cpp` runs natively on Apple Silicon via `src/b4v5_neon_shim.h`.
- **Apple Accelerate `SparseGetTranspose()` workaround**: On macOS 27.2.1, calling `SparseSolve(SparseGetTranspose(fac_complex), DenseMatrix_Complex_Double, ...)` with `nrhs > 1` corrupts adjoint solves (breaking `.sp+NOISE` `NF`). `accelerate_klu_hook.h` works around this with a column-by-column `DenseVector_Complex_Double` loop, restoring exact machine-precision agreement with KLU (`max_rel = 7.49e-9`).
- **Why `jfloor = 0.0` by default**: KCL-residual-gated Chord-Woodbury is implemented (opt-in via `NGSPICE_ACCEL_CHORD_JFLOOR=1e-6`), but under `ngspice`'s stock NR loop, exact `jfloor = 0.0` + `L2-K` delivered strictly fewer iterations and faster wall time on both `medium` and `large`.

---

## Known Limitations

- **Verified platform**: All published timings were measured on **Apple M5 Max (18-core / 64 GB)** running **macOS 27.2.1** against Homebrew `/opt/homebrew/bin/ngspice` (`ngspice-47`, single-threaded KLU, OpenMP disabled). Minimum API requirements are macOS 15.5+ (`SparseFactorizationLU`) and macOS 26.0+ (`SparseOrderMTMetis`), which are untested on older macOS releases or M1–M4 hardware.
- **`Circuit total non-zeroes = 0`**: Apple `Accelerate` does not expose internal LU fill-in counts, so `ngspice` `rusage` reports `0` for `lu_nnz` when `NGSPICE_ACCEL=1`.
- **Harmless `rusage` warning**: Running `rusage all` prints `if_getstat: Internal Error: can't get a name for analysis parameter 53` from `ngspice-47`; simulation results and timings are unaffected.
- **Large comparison variance**: The `357.4×` speedup on ASAP7 `xlarge` reflects full real-run measurements (`5,455.50 s` vs `15.26 s`); part of the gap stems from stock KLU fill-in growing to `26.47M` during pivot refactors (vs `11.65M` reported by upstream cuDSS under a different ordering/pivoting scheme).
- **Upstream scripts**: `bench/asap7_osdi/run_asap7_bench.sh` expects `numpy` for its `GPU_ONLY=1` check; use `bench/bench_asap7_bsim4v5_macos.py` if your default `python3` lacks `numpy`.

---

## Repository Structure

```text
ngspice-accel/
├── src/
│   ├── accelerate_klu_hook.h        # Apple Accelerate FP64 real + Complex_Double + L2-W + L2-K backend
│   ├── b4v5_neon_shim.h             # Exact ARM64 NEON (float64x2_t x 4) shim for BSIM4v5 SIMD8
│   └── b4v5_simd8.cpp               # 8-lane SoA BSIM4v5 engine (ARM64 NEON + AVX-512F)
├── scripts/build_ngspice_macos.sh   # macOS ARM64 CLI & libngspice.dylib builder
├── patches/
│   ├── ngspice-47-cuda-cudss.patch  # Upstream ngspice-47 patch (pure-C opts + KLU hooks reused)
│   └── upstream_prs/                # 5 standalone pure-C patches for ngspice pre-master-48
├── python/pyngspice_cuda.py         # Zero-parse in-process Python API (auto-detects libngspice.dylib)
├── bench/
│   ├── bench_vs_local.py            # Pure-stdlib comparison vs. local Homebrew ngspice
│   ├── bench_asap7_bsim4v5_macos.py # ARM64 NEON BSIM4v5 + ASAP7 7nm OSDI benchmark suite
│   ├── gen_pex_bench.py             # PDK-free CMOS + 3D RC-PEX deck generator
│   ├── run_bench.sh                 # Benchmark runner
│   ├── verify_waveforms.py          # Uniform-grid waveform parity checker
│   ├── rcr_reduce.py                # Standalone passive RCR reducer
│   └── asap7_osdi/                  # ASAP7 7nm FinFET OSDI suite (macOS arm64 OpenVAF supported)
├── docs/
│   ├── benchmark_speedup.svg        # Log-scale transient benchmark chart (Apple M5 Max)
│   └── began_openyield_benchmarks.md # BeGAN PDN, OpenYield 6T SRAM & thread-tuning report
├── .github/ISSUE_TEMPLATE/
│   └── bug_report.yml               # Structured bug report template
├── pyproject.toml
├── CHANGELOG.md
├── CONTRIBUTING.md
├── LICENSE                          # BSD 3-Clause
└── README.md
```

---

## Credits & License

- **BSD 3-Clause License** — see [LICENSE](LICENSE).
- Inspired by and reusing the pure-C optimization patches, KLU hook interface, Python wrapper, and synthetic benchmarks from **[`kentaroy47/ngspice-cuda`](https://github.com/kentaroy47/ngspice-cuda)** (BSD-3-Clause).
- Built on **[`ngspice-47`](https://ngspice.sourceforge.io/)**, **[SuiteSparse KLU](https://github.com/DrTimothyAldenDavis/SuiteSparse)**, and **Apple Accelerate**.

---

## 日本語概要

`ngspice-accel` は、[`kentaroy47/ngspice-cuda`](https://github.com/kentaroy47/ngspice-cuda) に着想を得た **macOS / Apple Silicon 専用** の `ngspice-47` 高速化パッケージです。**CUDA / Metal GPU エミュレーションを一切使わず**、macOS 標準の **Apple `Accelerate`（IEEE-754 FP64 `SparseFactorizationLU` + `MT-METIS`）** と純 C 最適化（RCR 縮約・OpenMP・Arena `CKTsetup`・`L2-W`/`L2-K`・**`MIN_FILL=6.0` 低フィルイン時 `KLU` 自動フォールバック**）を組み合わせています。Apple M5 Max 実測で Homebrew `ngspice-47`（KLU）比 **`.tran` 最大 `357.4×`（ASAP7 `xlarge` `290.5〜357.4×`・`large` `56.1〜59.2×`・`medium` `15.4〜16.1×`）・`.dc` `12.6×`・`.ac` `19.3×`・3D 4-port `.sp` `6.87×`（誤差 `0.00`）**、さらに **BeGAN PDN `N=280.4k`** で `fac 2.87×`（`0.000 V`）・**OpenYield 6T SRAM** で **`16×16` `2.00×`（`6.87 s`, ゲート前比 `2.54×`）・`32×32` `1.59×`（`25.33 s`, `BSIM4LoadRhsMat` gather 並列化で `load 9.80 → 5.90 s`）** を達成しています。
