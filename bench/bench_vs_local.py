#!/usr/bin/env python3
"""Pure-stdlib benchmark comparing local ngspice (Homebrew KLU) vs. ngspice-accel (Apple Accelerate FP64)."""
import argparse
import math
import os
import random
import re
import subprocess
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def run_ng(bin_path, deck, cwd, env_extra=None, timeout=600):
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "8")
    if env_extra:
        env.update(env_extra)
    t0 = time.monotonic()
    p = subprocess.run([str(bin_path), "-b", str(deck)], cwd=str(cwd), env=env,
                       capture_output=True, text=True, timeout=timeout)
    wall = time.monotonic() - t0
    txt = (p.stdout + "\n" + p.stderr).replace("\r", "\n")
    if p.returncode != 0:
        raise RuntimeError(f"Failed ({bin_path} {deck}): rc={p.returncode}\n{txt[-1200:]}")

    def get(pat):
        m = re.findall(pat, txt)
        return float(m[-1]) if m else 0.0

    return dict(
        wall=wall,
        eq=int(get(r"Circuit Equations\s*=\s*([0-9.eE+-]+)")),
        nz=int(get(r"Circuit original non-zeroes\s*=\s*([0-9.eE+-]+)")),
        lu=int(get(r"Circuit total non-zeroes\s*=\s*([0-9.eE+-]+)")),
        iters=int(get(r"Transient iterations\s*=\s*([0-9.eE+-]+)")),
        tran=get(r"Transient analysis time\s*=\s*([0-9.eE+-]+)"),
        load=get(r"Transient load time\s*=\s*([0-9.eE+-]+)"),
        fac=get(r"Transient factor time\s*=\s*([0-9.eE+-]+)"),
        slv=get(r"Transient solve time\s*=\s*([0-9.eE+-]+)"),
    )


def load_wr(path):
    rows = [[float(x) for x in l.split()] for l in open(path) if l.strip() and not l.startswith("#")]
    return [r[0] for r in rows], [[r[2 * k + 1] for r in rows] for k in range(len(rows[0]) // 2)]


def interp(ts, ys, td):
    out, j, n = [], 0, len(ts)
    for t in td:
        while j + 1 < n and ts[j + 1] < t:
            j += 1
        if j + 1 >= n:
            out.append(ys[-1])
        elif t <= ts[0]:
            out.append(ys[0])
        else:
            dt = ts[j + 1] - ts[j]
            out.append(ys[j] + ((t - ts[j]) / dt if dt > 0 else 0.0) * (ys[j + 1] - ys[j]))
    return out


def wf_diff(p_ref, p_tst, dt=0.02e-9):
    t1, c1 = load_wr(p_ref)
    t2, c2 = load_wr(p_tst)
    te = min(t1[-1], t2[-1])
    grid = [k * dt for k in range(int(te / dt) + 1)]
    res = []
    for k in range(min(len(c1), len(c2))):
        y1, y2 = interp(t1, c1[k], grid), interp(t2, c2[k], grid)
        ds = [abs(a - b) for a, b in zip(y1, y2)]
        res.append((max(ds), math.sqrt(sum(d * d for d in ds) / len(ds))))
    return res


def gen_deck(preset, out_path):
    subprocess.run(
        ["python3", str(REPO_ROOT / "bench" / "gen_pex_bench.py"),
         "--preset", preset, "--out", str(out_path)],
        check=True, stdout=subprocess.DEVNULL,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-ngspice", default="/opt/homebrew/bin/ngspice")
    ap.add_argument("--accel-ngspice", default=str(REPO_ROOT / "install_macos" / "bin" / "ngspice"))
    ap.add_argument("--work-dir", default=str(REPO_ROOT / "vs_local_out"))
    ap.add_argument("--skip-large", action="store_true")
    args = ap.parse_args()

    local_ng = Path(args.local_ngspice)
    accel_ng = Path(args.accel_ngspice)
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    acc_cons = {"NGSPICE_ACCEL": "1", "NGSPICE_CUDSS_PRESET": "conservative", "NGSPICE_ACCEL_VERBOSE": "0"}
    acc_mod  = {"NGSPICE_ACCEL": "1", "NGSPICE_CUDSS_PRESET": "moderate", "NGSPICE_ACCEL_VERBOSE": "0"}

    # 1. schematic (N=839, .tran)
    d_sch = work / "sch.cir"
    gen_deck("schematic", d_sch)
    r_sl = run_ng(local_ng, d_sch, work)
    r_sa = run_ng(accel_ng, d_sch, acc_mod)
    print(f"[1] schematic .tran (N={r_sl['eq']:,})")
    print(f"    local (KLU)   : wall={r_sl['wall']:.3f}s | tran={r_sl['tran']:.3f}s")
    print(f"    accel (auto)  : wall={r_sa['wall']:.3f}s | tran={r_sa['tran']:.3f}s ({r_sl['tran']/r_sa['tran']:.2f}x tran)")

    # 2. medium (N=14.1k, .tran)
    d_med = work / "med.cir"
    gen_deck("medium", d_med)
    r_ml = run_ng(local_ng, d_med, work)
    (work / "pex_bench_out.dat").replace(work / "med_loc.dat")
    r_mc = run_ng(accel_ng, d_med, acc_cons)
    (work / "pex_bench_out.dat").replace(work / "med_cons.dat")
    r_mm = run_ng(accel_ng, d_med, acc_mod)
    (work / "pex_bench_out.dat").replace(work / "med_mod.dat")
    dc = wf_diff(work / "med_loc.dat", work / "med_cons.dat")
    dm = wf_diff(work / "med_loc.dat", work / "med_mod.dat")
    print(f"\n[2] medium .tran (N={r_ml['eq']:,}, lu_KLU={r_ml['lu']:,})")
    print(f"    local (KLU)   : wall={r_ml['wall']:.2f}s | tran={r_ml['tran']:.2f}s")
    print(f"    accel (cons)  : wall={r_mc['wall']:.2f}s ({r_ml['wall']/r_mc['wall']:.2f}x) | tran={r_mc['tran']:.2f}s ({r_ml['tran']/r_mc['tran']:.2f}x) | out_last RMS={dc[3][1]:.2e} V")
    print(f"    accel (mod)   : wall={r_mm['wall']:.2f}s ({r_ml['wall']/r_mm['wall']:.2f}x) | tran={r_mm['tran']:.2f}s ({r_ml['tran']/r_mm['tran']:.2f}x) | out_last RMS={dm[3][1]:.2e} V")

    # 3. medium .ac (F=201) & .dc (51-pt)
    src = d_med.read_text()
    d_ac = work / "med_ac.cir"
    d_ac.write_text(
        src[:src.index(".control")].replace("Vclk clk_src 0 PULSE(0 1.8 0.8n 100p 100p 2.0n 5n)", "")
        + "\nVac_in clk_src 0 DC 0.9 AC 1\n.control\nset noaskquit\nac dec 25 10 1g\n"
        + "wrdata ac_out.dat vm(out_0) vm(out_15)\nquit\n.endc\n.end\n"
    )
    r_al = run_ng(local_ng, d_ac, work)
    r_ac = run_ng(accel_ng, d_ac, acc_cons)
    print(f"\n[3] medium .ac (N={r_ml['eq']:,}, F=201, 10 Hz - 1 GHz)")
    print(f"    local (KLU)   : wall={r_al['wall']:.2f}s | accel (cons): wall={r_ac['wall']:.2f}s ({r_al['wall']/r_ac['wall']:.2f}x)")

    d_dc = work / "med_dc.cir"
    d_dc.write_text(
        src[:src.index(".control")]
        + "\n.control\nset noaskquit\ndc Vclk 0 1.8 0.036\n"
        + "wrdata dc_out.dat v(out_0) v(out_15)\nquit\n.endc\n.end\n"
    )
    r_dl = run_ng(local_ng, d_dc, work)
    (work / "dc_out.dat").replace(work / "dc_loc.dat")
    r_dc = run_ng(accel_ng, d_dc, acc_cons)
    (work / "dc_out.dat").replace(work / "dc_cons.dat")
    dc1, dc2 = load_wr(work / "dc_loc.dat")[1], load_wr(work / "dc_cons.dat")[1]
    dc_max = max(abs(x - y) for k in (0, 1) for x, y in zip(dc1[k], dc2[k]))
    print(f"\n[4] medium .dc (N={r_ml['eq']:,}, 51-pt Vclk 0..1.8V)")
    print(f"    local (KLU)   : wall={r_dl['wall']:.2f}s | accel (cons): wall={r_dc['wall']:.2f}s ({r_dl['wall']/r_dc['wall']:.2f}x) | max|dV|={dc_max:.2e} V")

    # 5. Dense 3D 4-port .sp (N=13.8k, F=100, nrhs=4)
    lines = ["* Dense 3D 4-port RC-PEX .sp (N~13.8k)", ".option klu"]
    mx, my, rails = 64, 54, 4
    lines.append("V1 g0_0_0 0 dc 0 ac 1 portnum 1 z0 50")
    lines.append(f"V2 g0_{mx-1}_0 0 dc 0 ac 0 portnum 2 z0 50")
    lines.append(f"V3 g{rails-1}_0_{my-1} 0 dc 0 ac 0 portnum 3 z0 50")
    lines.append(f"V4 g{rails-1}_{mx-1}_{my-1} 0 dc 0 ac 0 portnum 4 z0 50")
    rng = random.Random(7)
    r = c = 0
    for l in range(rails):
        for y in range(my):
            for x in range(mx):
                u = f"g{l}_{x}_{y}"
                if x + 1 < mx:
                    lines.append(f"R{r} {u} g{l}_{x+1}_{y} {rng.uniform(0.2, 5.0):.3g}"); r += 1
                if y + 1 < my:
                    lines.append(f"R{r} {u} g{l}_{x}_{y+1} {rng.uniform(0.4, 8.0):.3g}"); r += 1
                lines.append(f"C{c} {u} 0 {rng.uniform(0.5, 4.0):.3g}f"); c += 1
                if l + 1 < rails:
                    lines.append(f"C{c} {u} g{l+1}_{x}_{y} {rng.uniform(0.3, 3.0):.3g}f"); c += 1
                    if x + 1 < mx and (x + y) % 2 == 0:
                        lines.append(f"C{c} {u} g{l+1}_{x+1}_{y} {rng.uniform(0.1, 1.5):.3g}f"); c += 1
                    if (x % 8 == 0) and (y % 8 == 0):
                        lines.append(f"R{r} {u} g{l+1}_{x}_{y} 0.5"); r += 1
    lines += [".control", "set noaskquit", "sp lin 100 100meg 20g",
              "wrdata sp4d_out.dat mag(S_1_1) mag(S_2_1) mag(S_3_1) mag(S_4_1)", "quit", ".endc", ".end"]
    d_sp = work / "sp4d.cir"
    d_sp.write_text("\n".join(lines) + "\n")
    r_spl = run_ng(local_ng, d_sp, work)
    (work / "sp4d_out.dat").replace(work / "sp4d_loc.dat")
    r_spa = run_ng(accel_ng, d_sp, acc_cons)
    (work / "sp4d_out.dat").replace(work / "sp4d_acc.dat")
    sp1, sp2 = load_wr(work / "sp4d_loc.dat")[1], load_wr(work / "sp4d_acc.dat")[1]
    sp_rel = max(abs(x - y) / max(abs(x), 1e-12) for k in range(4) for x, y in zip(sp1[k], sp2[k]))
    print(f"\n[5] Dense 3D 4-port .sp (N=13.8k, F=100, nrhs=4)")
    print(f"    local (KLU)   : wall={r_spl['wall']:.2f}s | accel (cons): wall={r_spa['wall']:.2f}s ({r_spl['wall']/r_spa['wall']:.2f}x) | max_rel={sp_rel:.2e}")

    if args.skip_large:
        return

    # 6. large (N=35.6k)
    d_lrg = work / "large.cir"
    gen_deck("large", d_lrg)
    lsrc = d_lrg.read_text()
    d_lrg_ac = work / "large_ac.cir"
    d_lrg_ac.write_text(
        lsrc[:lsrc.index(".control")].replace("Vclk clk_src 0 PULSE(0 1.8 0.8n 100p 100p 2.0n 5n)", "")
        + "\nVac_in clk_src 0 DC 0.9 AC 1\n.control\nset noaskquit\nac dec 10 10 100k\nquit\n.endc\n.end\n"
    )
    r_lal = run_ng(local_ng, d_lrg_ac, work)
    r_laa = run_ng(accel_ng, d_lrg_ac, acc_cons)
    print(f"\n[6a] large .ac (N=35.6k, F=41, 10 Hz - 100 kHz)")
    print(f"     local (KLU)  : wall={r_lal['wall']:.2f}s | accel (cons): wall={r_laa['wall']:.2f}s ({r_lal['wall']/r_laa['wall']:.2f}x)")

    d_lrg_s = work / "large_short.cir"
    d_lrg_s.write_text(re.sub(r"tran\s+[0-9.a-zA-Z]+\s+[0-9.a-zA-Z]+", "tran 0.05n 0.25n", lsrc))
    r_lls = run_ng(local_ng, d_lrg_s, work)
    r_lac = run_ng(accel_ng, d_lrg, acc_cons)
    r_lam = run_ng(accel_ng, d_lrg, acc_mod)
    ms_it_loc = (r_lls["tran"] * 1000.0) / max(r_lls["iters"], 1)
    est_loc = (ms_it_loc * r_lac["iters"]) / 1000.0
    print(f"\n[6b] large .tran (N={r_lls['eq']:,}, lu_KLU={r_lls['lu']:,})")
    print(f"     local (KLU)  : 0.25n={r_lls['tran']:.2f}s ({r_lls['iters']} it, {ms_it_loc:.1f} ms/it) -> est. full 1.8n={est_loc:.1f}s")
    print(f"     accel (cons) : full 1.8n wall={r_lac['wall']:.2f}s | tran={r_lac['tran']:.2f}s (est. {est_loc/r_lac['tran']:.1f}x)")
    print(f"     accel (mod)  : full 1.8n wall={r_lam['wall']:.2f}s | tran={r_lam['tran']:.2f}s (est. {est_loc/r_lam['tran']:.1f}x)")


if __name__ == "__main__":
    main()
