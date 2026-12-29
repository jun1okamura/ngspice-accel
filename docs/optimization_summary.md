# Optimization Summary & Lessons Learned (`BeGAN` / `OpenYield`)

Date: 2026-12-29  
Hardware: Apple M5 Max (18C / 64 GB), macOS 27.2.1 (`arm64`)

## 1. What Worked (Verified & Merged)

| Commit | Change | Result (`OpenYield`, vs Homebrew KLU / pre-gate) | Parity |
|---|---|---|---|
| `8685516` | `NGSPICE_ACCEL_MIN_FILL=6.0` auto-fallback to KLU | `16x16`: `17.41 → 10.44 s`; `32x32`: `42.68 → 32.45 s`; `BeGAN`/`ASAP7`/`CMOS` stay on Accelerate | exact |
| `5ad2cc9` | Parallel gather-by-destination `BSIM4LoadRhsMat` (`NGSPICE_B4_PAR_STAMP=1`, `n_inst >= 128`) | `16x16`: `7.81 → 6.87 s` (`load 2.64 → 1.93 s`, **`2.00×` / `2.54×`↑**); `32x32`: `29.00 → 25.33 s` (`load 9.80 → 5.90 s`, **`1.59×` / `1.69×`↑**) | `2.2e-12–2.3e-11 V` |

### Key Profiling Findings (`OpenYield 32x32`, `num_threads=8`)
- **`num_threads` sweep**: `1T 42.23 s` → `4T 28.72 s` → **`8T 26.01 s` (sweet spot)** → `12T 28.51 s` → `18T 29.88 s`.
- **Sequential stamping was bigger than physics eval**: Unloaded profiling showed `BSIM4LoadRhsMat` (`4.716 s`, `46.8%` of `load`) was **`1.47×` slower** than all 8,742 parallel `BSIM4LoadOMP` evaluations combined (`3.198 s`).
- **Cache-key pitfall caught**: Including `CKTrhs` in the gather cache validity check caused full `qsort` rebuilds on every Newton iteration because `ngspice` swaps `CKTrhs` pointers. Removing `CKTrhs` from the key (reading `ckt->CKTrhs` dynamically) unlocked the full `1.66×` `load` speedup.
- **Patch reproducibility**: Saved at [`patches/ngspice-47-bsim4-par-stamp.patch`](../patches/ngspice-47-bsim4-par-stamp.patch) and hooked into `scripts/build_ngspice_macos.sh` (`patch -R -p1 --dry-run` verified clean).
- **Non-regression**: `CMOS medium` (`64` MOS, `4.16 s`, `latches=0`), `ASAP7 small` (`1.62 s`, `latches=0`).

## 2. What Did Not Work / Was Rejected

- **`option bypass=1`**: Controlled A/B at `num_threads=8` hurt `OpenYield 32x32` (`29.46 → 31.44 s`, **`+6.7%`**, Newton iters `5,194 → 5,543`) and `CMOS medium` (`4.64 → 6.21 s`, `RMS 3.25e-4 V`). Kept OFF.
- **Stale-LU Right-GMRES `L2-K` (`m=2`, `rtol=1e-8`) on `OpenYield 16x16`**: Linear hit rate was **87.5%** (`13,419 / 15,344`), but perturbed Newton convergence inflated total iterations `5,127 → 15,346` (`3×`), raising wall time `8.57 → 33.02 s`. Existing `R_est >= 5.5×` auto-gate kept intact.
- **BTF block-parallel `klu_refactor` (infeasible)**: `OpenYield 32x32` (`moderate` RCR) reports `n=44,534, nblocks=87, maxblock=44,262` (**99.4%** in a single irreducible block; `lnz=unz=197,378`, `sym=1.000`).
- **Porting ARM64 NEON SIMD8 from `BSIM4v5` to `BSIM4.8` (low ROI)**: Because `BSIM4LoadOMP` is only `3.20 s` on `OpenYield 32x32`, a `1.20×` gain saves only `~0.5–0.6 s` compared to high porting effort.

## 3. Recommended Next Steps (Open)

1. **Fast netlist parser** for large PDN decks (`BeGAN sky130_jpeg_irreg`: `524k` lines, `15.83–17.92 s` total vs `0.37–0.70 s` analysis — `96%–98%` parse time).
2. **Multi-process / Zero-Parse Monte Carlo** (`pyngspice_cuda` + 10–18 parallel workers) for `OpenYield` throughput (`10×–15×` vs single-run tweaks).
3. **Optional fusion** of `BSIM4LoadOMP` and `BSIM4LoadRhsMat` into one OpenMP parallel region (eliminates 1 fork-join/barrier per model per iteration).
