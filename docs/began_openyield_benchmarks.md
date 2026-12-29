# External Benchmarks: `BeGAN` PDN & `OpenYield` 6T SRAM

Measured on **Apple M5 Max (18-core / 64 GB), macOS 27.2.1 (`arm64`)** against Homebrew `ngspice-47` (KLU). External datasets stay under `~/Local_build/bench-deps/` (not vendored):

- `UMN-EDA/BeGAN-benchmarks` (BSD-3-Clause) — OpenROAD / OpeNPDN DC IR-drop grids (`9.7k`–`280k` nodes).
- `ShenShan123/OpenYield` (Apache-2.0) — Full-transistor 6T SRAM macros with distributed RC (`PTM 45nm BSIM4 level=54 version=4.8`).

## 1. `BeGAN-benchmarks` (Single-Point DC `.op`)

| Preset | `N` | `KLU lu_nnz` | Homebrew KLU wall (`fac` / `slv`) | `ngspice-accel cons` wall (`sym` / `fac` / `slv`) | Parity vs Xyce KLU |
|---|---:|---:|---:|---:|---:|
| `ng45_dyn_reg` | `9,707` | `75,048` | `0.353 s` (`0.3` / `0.3 ms`) | `0.372 s` (`18.6` / `1.8` / `1.4 ms`) | `0.000e+00 V` |
| `asap7_aes_reg` | `33,354` | `351,294` | `1.130 s` (`2.4` / `1.0 ms`) | `1.180 s` (`41.1` / `5.9` / `3.8 ms`) | `1.0e-9 V` |
| `sky130_dyn_reg` | `58,080` | `550,822` | `2.311 s` (`2.6` / `1.6 ms`) | `2.384 s` (`63.6` / `10.0` / `6.2 ms`) | `0.000e+00 V` |
| `sky130_aes_irreg` | `116,995` | `1,850,666` | `5.599 s` (`20.1` / `5.3 ms`) | `4.935 s` (`112.4` / `16.0` / `8.8 ms`) | `0.000e+00 V` |
| `ng45_bp_reg` | `198,828` | `2,641,794` | `10.339 s` (`45.0` / `8.6 ms`) | `10.388 s` (`147.9` / `23.3` / `12.7 ms`) | `0.000e+00 V` |
| `sky130_jpeg_reg` | `257,891` | `3,026,554` | `13.081 s` (`27.0` / `9.8 ms`) | `15.886 s` (`200.9` / `23.2` / `13.9 ms`) | `0.000e+00 V` |
| `sky130_jpeg_irreg` | `280,388` | `5,445,020` | `15.955 s` (`91.1` / `15.3 ms`) | `18.048 s` (`220.9` / `31.7` / `15.4 ms`) | `0.000e+00 V` |

- At `N=280k`, numeric `fac` drops **`91.1 ms → 31.7 ms` (`2.87×`, 2 calls)** and analysis time drops **`0.703 s → 0.372 s` (`1.89×`)** with `0.000e+00 V` error, `latches=0`, `singular=0`, and peak RSS `836–943 MB`.
- Single-point `.op` wall time is 92%–97% netlist parsing.

## 2. `OpenYield` (6T SRAM Macro + Distributed RC, `uic`)

| Array | `N` (`nnz`) | `KLU fill-in` | Homebrew KLU (`load` / `fac+slv`) | `ngspice-accel cons` (`load` / `fac+slv`, `R_est`) | RSS (KLU / ACC) |
|---|---:|---:|---:|---:|---:|
| `16x16` | `17,934` (`125.7k`) | `6,370` (**`5.1%`**) | `13.75 s` (`7.84 s` / **`3.75 s`**) | `17.41 s` (**`3.41 s`** / `11.55 s`, `2.30×`) | `355 / 390 MB` |
| `32x32` | `49,463` (`350.5k`) | `59,502` (**`17.0%`**) | `40.15 s` (`20.86 s` / **`12.49 s`**) | `42.68 s` (**`10.62 s`** / `25.25 s`, `2.09×`) | `960 / 1,007 MB` |

## 3. Fill-Ratio Auto-Fallback Gate (`NGSPICE_ACCEL_MIN_FILL = 6.0`) — Verified

Measured `fill_est = sym.factorSize_Double / 8 / nnz` cleanly separates ultra-sparse SRAM arrays from RC-PEX/PDN meshes:

| Circuit | `N` | `fill_est` | Action | Before (ACC) | Homebrew KLU | **After (auto)** | Speedup vs Home / Before |
|---|---:|---:|---|---:|---:|---:|---|
| `OpenYield 16x16` | `17,933` | **`2.84×`** | Fallback → KLU | `17.41 s` | `13.75 s` | **`10.44 s`** | **`1.32×` / `1.67×`** |
| `OpenYield 32x32` | `49,462` | **`2.85×`** | Fallback → KLU | `42.68 s` | `40.15 s` | **`32.45 s`** | **`1.24×` / `1.32×`** |
| `BeGAN sky130_jpeg_irreg` | `280,387` | **`7.43×`** | Accelerate | `18.05 s` | `15.96 s` | `20.70 s` (`fac 20.5 ms`) | Active (`4.4×` fac) |
| `ASAP7 small` | `6,690` | **`14.80×`** | Accelerate | `1.84 s` | `30.49 s` | **`1.88 s`** | **`16.2×`** |
| `CMOS medium` | `14,118` | **`17.43×`** | Accelerate | `4.15 s` | `61.81 s` | **`4.64 s`** | **`13.3×`** |

Set `NGSPICE_ACCEL_MIN_FILL=0` to disable the gate and force Accelerate.

## 4. Single-Run Thread Tuning & Rejected Experiments (`OpenYield`)

### `num_threads` Sweep (`OpenYield 32x32`, `MIN_FILL=6.0` → `KLU`, controlled)

| `num_threads` | Total | `load` | `fac` | `slv` | iters |
|---:|---:|---:|---:|---:|---:|
| 1 | `42.23 s` | `23.88 s` | `10.07 s` | `2.48 s` | `5,194` |
| 4 | `28.72 s` | `10.27 s` | `10.06 s` | `2.47 s` | `5,194` |
| **8** | **`26.01 s`** | **`8.50 s`** | **`9.52 s`** | **`2.38 s`** | **`5,194`** |
| 12 | `28.51 s` | `9.50 s` | `10.14 s` | `2.47 s` | `5,194` |
| 18 | `29.88 s` | `9.98 s` | `10.53 s` | `2.50 s` | `5,194` |

`num_threads=8` is the M5 Max sweet spot (`load` **2.81×**, Total **1.62×** vs `1T`).

### Rejected Optimizations (Controlled A/B Tests)
- **`option bypass=1` (kept OFF)**:
  - `OpenYield 16x16` (`8T`): `8.57 s → 8.37 s` (`-2.4%`, iters `5,127 → 5,375`).
  - `OpenYield 32x32` (`8T`): `29.46 s → 31.44 s` (**`+6.7%` slower**, iters `5,194 → 5,543`).
  - `CMOS medium` (`64` MOS): `4.64 s → 6.21 s` (`RMS = 3.25e-4 V`).
  - Extra Newton iterations outweigh the skipped BSIM4 evaluations on both small and large circuits.
- **Stale-LU Right-GMRES `L2-K` (`m=2`, `rtol=1e-8`) on `OpenYield 16x16`**:
  - Linear hit rate was **87.5%** (`13,419 / 15,344`, avg `1.62` solves), but perturbed Newton convergence inflated total iterations `5,127 → 15,346` (`3×`), raising wall time from `8.57 s → 33.02 s`.
  - Confirms the existing `R_est >= 5.5×` auto-gate is well calibrated.
- **BTF block-parallel `klu_refactor` (infeasible)**:
  - `OpenYield 32x32` (`moderate` RCR) reports `n=44,534, nz=328,060, nblocks=87, maxblock=44,262, nzoff=95,126, lnz=unz=197,378, sym=1.000`.
  - **99.4%** of rows belong to a single irreducible block, leaving no parallelism across BTF blocks.

## 5. Parallel Gather-by-Destination `BSIM4LoadRhsMat` (`NGSPICE_B4_PAR_STAMP`)

Profiling `OpenYield 32x32` (`num_threads=8`, unloaded) revealed that sequential stamping inside `BSIM4LoadRhsMat` took **`4.716 s`** (**`46.8%` of `Matrix load`**) — **`1.47×` slower** than all 8,742 parallel `BSIM4LoadOMP` evaluations combined (`3.198 s`).

Implemented a zero-atomic, destination-pointer-sorted gather cache per BSIM4 model (`n_inst >= 128`, `NGSPICE_B4_PAR_STAMP`, default `1`; `0` disables). Matrix and RHS scatters share a single `#pragma omp parallel` region with deterministic summation order and automatic invalidation on matrix/topology change (excluding `CKTrhs`, which swaps pointers each iteration).

### Controlled A/B Results (`OpenYield`, `num_threads=8`)

| Array | `par_stamp=0` (`load`) | **`par_stamp=1` (`load`)** | Total / `load` Speedup | vs Homebrew KLU / Pre-gate | `max_RMS` |
|---|---:|---:|---:|---:|---:|
| **`16x16`** | `7.81 s` (`2.64 s`) | **`6.87 s`** (**`1.93 s`**) | **`1.14×` / `1.37×`** | **`2.00×` / `2.54×`** | **`2.25e-11 V`** |
| **`32x32`** | `29.00 s` (`9.80 s`) | **`25.33 s`** (**`5.90 s`**) | **`1.15×` / `1.66×`** | **`1.59×` / `1.69×`** | **`2.24e-12 V`** |

Non-regression PASS: `CMOS medium` (`64` MOS, `4.16 s`, `latches=0`), `ASAP7 small` (`1.62 s`, `latches=0`).
