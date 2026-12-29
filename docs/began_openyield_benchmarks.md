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
