#!/usr/bin/env python3
"""Pure-stdlib verification & benchmark for:
  1. ARM64 NEON BSIM4v5 8-lane SoA engine (NGSPICE_BSIM4_SIMD8=0 vs 1 + VERIFY=1)
     on a SKY130-scale BSIM4v5 + RC+CC PEX array (2,048 MOS, ~36k eqs)
  2. ASAP7 7nm FinFET (BSIM-CMG 107.0 OSDI) RC+CC PEX benchmark
     comparing local Homebrew ngspice-47 (KLU) vs ngspice-accel (Accelerate FP64).
"""
import math
import os
import random
import re
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LOCAL_NG = "/opt/homebrew/bin/ngspice"
ACCEL_NG = str(REPO / "install_macos" / "bin" / "ngspice")
ASAP7_DIR = REPO / "bench" / "asap7_osdi" / "asap7_env"
WORK = REPO / "vs_local_out"
WORK.mkdir(parents=True, exist_ok=True)


def run_ng(bin_path, deck, env_extra=None, timeout=600):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "8"
    env["OMP_WAIT_POLICY"] = "PASSIVE"
    if env_extra:
        env.update(env_extra)
    t0 = time.monotonic()
    p = subprocess.run([bin_path, "-b", str(deck)], cwd=str(WORK), env=env,
                       capture_output=True, text=True, timeout=timeout)
    wall = time.monotonic() - t0
    txt = (p.stdout + "\n" + p.stderr).replace("\r", "\n")
    if p.returncode != 0:
        raise RuntimeError(f"Failed ({bin_path} {deck}): rc={p.returncode}\n{txt[-1500:]}")
    def get(pat):
        m = re.findall(pat, txt)
        return float(m[-1]) if m else 0.0
    return dict(
        wall=wall, txt=txt,
        eq=int(get(r"Circuit Equations\s*=\s*([0-9.eE+-]+)")),
        nz=int(get(r"Circuit original non-zeroes\s*=\s*([0-9.eE+-]+)")),
        lu=int(get(r"Circuit total non-zeroes\s*=\s*([0-9.eE+-]+)")),
        iters=int(get(r"Transient iterations\s*=\s*([0-9.eE+-]+)")),
        tran=get(r"Transient analysis time\s*=\s*([0-9.eE+-]+)"),
        load=get(r"Transient load time\s*=\s*([0-9.eE+-]+)"),
        fac=get(r"Transient factor time\s*=\s*([0-9.eE+-]+)"),
        slv=get(r"Transient solve time\s*=\s*([0-9.eE+-]+)"),
    )


def gen_bsim4v5_pex(n_chains=64, stages=16, mesh_x=64, mesh_y=54, rails=4, out_path=None):
    """SKY130-style BSIM4v5 (version=4.5, rbodyMod=1) large-active + 3D R+C+CC PEX benchmark."""
    rng = random.Random(123)
    n_mos = n_chains * stages * 2
    lines = [
        f"* SKY130-style BSIM4v5 NEON Benchmark ({n_mos} MOS, {mesh_x}x{mesh_y}x{rails} R+C+CC mesh)",
        ".option klu rshunt=1e12",
        ".model nch45 nmos level=54 version=4.5 vth0=0.42 toxe=3.2e-9 u0=0.045",
        "+ cgso=2.0e-10 cgdo=2.0e-10 rsh=2.0 rbodymod=1 rbpb=50 rbpd=50 rbps=50 rbdb=50 rbsb=50",
        ".model pch45 pmos level=54 version=4.5 vth0=-0.44 toxe=3.2e-9 u0=0.015",
        "+ cgso=2.0e-10 cgdo=2.0e-10 rsh=3.0 rbodymod=1 rbpb=60 rbpd=60 rbps=60 rbdb=60 rbsb=60",
        "Vdd vdd_src 0 DC 1.8",
        "Vss vss_src 0 DC 0",
        "Vclk clk_src 0 PULSE(0 1.8 0.2n 80p 80p 1.0n 2.5n)",
    ]
    r = c = 0
    for l in range(rails):
        src = "vdd_src" if (l % 2 == 0) else "vss_src"
        for y in range(mesh_y):
            for x in range(mesh_x):
                u = f"g{l}_{x}_{y}"
                if (x == 0 or x == mesh_x - 1) and (y % 4 == 0):
                    lines.append(f"R{r} {src} {u} 0.05"); r += 1
                if x + 1 < mesh_x:
                    lines.append(f"R{r} {u} g{l}_{x+1}_{y} {rng.uniform(0.2, 8.0):.3g}"); r += 1
                if y + 1 < mesh_y:
                    lines.append(f"R{r} {u} g{l}_{x}_{y+1} {rng.uniform(0.5, 12.0):.3g}"); r += 1
                lines.append(f"C{c} {u} 0 {rng.uniform(0.5, 4.0):.3g}f"); c += 1
                if l + 1 < rails:
                    lines.append(f"C{c} {u} g{l+1}_{x}_{y} {rng.uniform(0.3, 3.0):.3g}f"); c += 1
    m = 0
    for ch in range(n_chains):
        prev = "clk_src"
        for st in range(stages):
            nxt = f"c{ch}_n{st}"
            vx = (ch * 3 + st) % mesh_x
            vy = (ch * 5 + st * 2) % mesh_y
            vd = f"g0_{vx}_{vy}"
            vs = f"g1_{vx}_{vy}"
            wn = rng.uniform(1.0, 3.0)
            lines.append(f"M{m} {nxt} {prev} {vs} {vs} nch45 w={wn:.2f}u l=0.18u"); m += 1
            lines.append(f"M{m} {nxt} {prev} {vd} {vd} pch45 w={2*wn:.2f}u l=0.18u"); m += 1
            lines.append(f"C{c} {nxt} 0 {rng.uniform(1.0, 3.0):.3g}f"); c += 1
            prev = nxt
    lines += [
        ".control",
        "set noaskquit",
        "tran 0.05n 1.2n",
        "wrdata b4v5_out.dat v(clk_src) v(c0_n0) v(c0_n15)",
        "rusage time space",
        "quit",
        ".endc",
        ".end",
    ]
    Path(out_path).write_text("\n".join(lines) + "\n")
    return m, r, c


def load_wr(path):
    rows = [[float(x) for x in l.split()] for l in open(path) if l.strip() and not l.startswith("#")]
    return [r[0] for r in rows], [[r[2 * k + 1] for r in rows] for k in range(len(rows[0]) // 2)]


def wf_rms(p1, p2, col=2, dt=0.02e-9):
    def interp(ts, ys, td):
        out, j, n = [], 0, len(ts)
        for t in td:
            while j + 1 < n and ts[j + 1] < t: j += 1
            if j + 1 >= n: out.append(ys[-1])
            elif t <= ts[0]: out.append(ys[0])
            else:
                d = ts[j + 1] - ts[j]
                out.append(ys[j] + ((t - ts[j]) / d if d > 0 else 0.0) * (ys[j + 1] - ys[j]))
        return out
    t1, c1 = load_wr(p1)
    t2, c2 = load_wr(p2)
    te = min(t1[-1], t2[-1])
    g = [k * dt for k in range(int(te / dt) + 1)]
    y1, y2 = interp(t1, c1[col], g), interp(t2, c2[col], g)
    ds = [abs(a - b) for a, b in zip(y1, y2)]
    return max(ds), math.sqrt(sum(d * d for d in ds) / len(ds))


def test_neon_bsim4v5():
    print("=== [1] ARM64 NEON BSIM4v5 8-Lane SoA Verification & Benchmark ===")
    d_b4 = WORK / "b4v5_pex.cir"
    n_mos, n_r, n_c = gen_bsim4v5_pex(n_chains=64, stages=16, mesh_x=64, mesh_y=54, rails=4, out_path=d_b4)
    print(f"Generated BSIM4v5 RC+CC PEX: MOS={n_mos:,}, R={n_r:,}, C={n_c:,}")

    # 1a. Exact VERIFY=1 check (scalar vs NEON SIMD8 on first 3 tran iters)
    rv = run_ng(ACCEL_NG, d_b4, {
        "NGSPICE_ACCEL": "1", "NGSPICE_CUDSS_PRESET": "conservative",
        "NGSPICE_BSIM4_SIMD8": "1", "NGSPICE_BSIM4_SIMD8_VERIFY": "1",
        "NGSPICE_ACCEL_VERBOSE": "0",
    })
    vlines = [l for l in rv["txt"].splitlines() if "SIMD8" in l or "simd8" in l or "mismatch" in l.lower()]
    print("  NEON VERIFY=1 log:")
    for l in vlines[:10]:
        print("   ", l)

    # 1b. Compare load time: NEON=0 (scalar OMP) vs NEON=1 (8-lane NEON OMP)
    r_sc = run_ng(ACCEL_NG, d_b4, {
        "NGSPICE_ACCEL": "1", "NGSPICE_CUDSS_PRESET": "conservative",
        "NGSPICE_BSIM4_SIMD8": "0", "NGSPICE_ACCEL_VERBOSE": "0",
    })
    (WORK / "b4v5_out.dat").replace(WORK / "b4v5_scalar.dat")
    r_ne = run_ng(ACCEL_NG, d_b4, {
        "NGSPICE_ACCEL": "1", "NGSPICE_CUDSS_PRESET": "conservative",
        "NGSPICE_BSIM4_SIMD8": "1", "NGSPICE_ACCEL_VERBOSE": "0",
    })
    (WORK / "b4v5_out.dat").replace(WORK / "b4v5_neon.dat")
    r_loc = run_ng(LOCAL_NG, d_b4, timeout=300)
    (WORK / "b4v5_out.dat").replace(WORK / "b4v5_loc.dat")

    mx_sn, rms_sn = wf_rms(WORK / "b4v5_scalar.dat", WORK / "b4v5_neon.dat")
    mx_ln, rms_ln = wf_rms(WORK / "b4v5_loc.dat", WORK / "b4v5_neon.dat")
    print(f"  N={r_ne['eq']:,}, lu_KLU={r_loc['lu']:,}")
    print(f"  Homebrew KLU (no OMP)  : wall={r_loc['wall']:.2f}s | tran={r_loc['tran']:.2f}s (load={r_loc['load']:.2f}s, fac={r_loc['fac']:.2f}s)")
    print(f"  Accelerate (NEON=0)    : wall={r_sc['wall']:.2f}s | tran={r_sc['tran']:.2f}s (load={r_sc['load']:.2f}s, fac={r_sc['fac']:.2f}s)")
    print(f"  Accelerate (NEON=1)    : wall={r_ne['wall']:.2f}s | tran={r_ne['tran']:.2f}s (load={r_ne['load']:.2f}s, fac={r_ne['fac']:.2f}s)")
    print(f"  NEON vs Scalar load    : {r_sc['load']/max(r_ne['load'],1e-6):.2f}x | max|dV|={mx_sn:.2e} V, RMS={rms_sn:.2e} V")
    print(f"  NEON vs Homebrew wall  : {r_loc['wall']/max(r_ne['wall'],1e-6):.2f}x | max|dV|={mx_ln:.2e} V, RMS={rms_ln:.2e} V")


def test_asap7_osdi():
    print("\n=== [2] ASAP7 7nm FinFET (BSIM-CMG 107.0 OSDI) RC+CC PEX Benchmark ===")
    for preset in ("schematic", "small", "medium", "large"):
        deck = WORK / f"asap7_{preset}.cir"
        subprocess.run([
            "python3", str(REPO / "bench" / "asap7_osdi" / "gen_asap7_pex_bench.py"),
            "--preset", preset, "--asap7-dir", str(ASAP7_DIR), "--corner", "tt", "--out", str(deck)
        ], check=True, stdout=subprocess.DEVNULL)

        r_ac = run_ng(ACCEL_NG, deck, {
            "NGSPICE_ACCEL": "1", "NGSPICE_CUDSS_PRESET": "conservative",
            "NGSPICE_ACCEL_VERBOSE": "0",
        })
        (WORK / "asap7_pex_out.dat").replace(WORK / f"asap7_{preset}_cons.dat")

        r_am = run_ng(ACCEL_NG, deck, {
            "NGSPICE_ACCEL": "1", "NGSPICE_CUDSS_PRESET": "moderate",
            "NGSPICE_ACCEL_VERBOSE": "0",
        })
        (WORK / "asap7_pex_out.dat").replace(WORK / f"asap7_{preset}_mod.dat")

        # Check StrongARM latch output [0.55..0.90ns]
        t, cols = load_wr(WORK / f"asap7_{preset}_mod.dat")
        idx_ev = [i for i, tv in enumerate(t) if 0.55e-9 <= tv <= 0.90e-9]
        dp = sorted(cols[1][i] for i in idx_ev)[len(idx_ev) // 2]
        dn = sorted(cols[2][i] for i in idx_ev)[len(idx_ev) // 2]
        ok = "PASS" if (dp > 0.60 and dn < 0.10) or (dn > 0.60 and dp < 0.10) else "CHECK"

        if preset in ("schematic", "small", "medium"):
            r_loc = run_ng(LOCAL_NG, deck, timeout=300)
            (WORK / "asap7_pex_out.dat").replace(WORK / f"asap7_{preset}_loc.dat")
            mx_c, rms_c = wf_rms(WORK / f"asap7_{preset}_loc.dat", WORK / f"asap7_{preset}_cons.dat", col=1)
            print(f"  [{preset:9s}] N={r_loc['eq']:,} lu_KLU={r_loc['lu']:,} | "
                  f"KLU={r_loc['tran']:.2f}s (wall {r_loc['wall']:.2f}s) | "
                  f"Accel cons={r_ac['tran']:.2f}s ({r_loc['tran']/r_ac['tran']:.1f}x, RMS={rms_c:.2e}V) | "
                  f"mod={r_am['tran']:.2f}s ({r_loc['tran']/r_am['tran']:.1f}x) | StrongARM {ok}")
        else:
            print(f"  [{preset:9s}] N={r_ac['eq']:,} | "
                  f"Accel cons={r_ac['tran']:.2f}s (wall {r_ac['wall']:.2f}s, load={r_ac['load']:.2f}s, fac={r_ac['fac']:.2f}s) | "
                  f"mod={r_am['tran']:.2f}s (wall {r_am['wall']:.2f}s) | StrongARM {ok}")


if __name__ == "__main__":
    test_neon_bsim4v5()
    test_asap7_osdi()
