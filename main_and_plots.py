from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from params import Params, EV_TO_HA, FS_TO_AUT, AUT_TO_PS, CMINV_TO_HA
from hamiltonian import PESTable, build_H_and_sysforce, compute_resonant_omega_c
from dynamics import (langevin_setup, langevin_force,
                      propagate_mapping_fbts,
                      compute_outputs, init_ensemble)


# ============================================================
# Plotting
# ============================================================
def make_plots(times, s_D, s_A, s_Rs, s_rp, s_wsum, norm, p, outdir: Path):
    ANG = 0.52917721090   # Bohr to Angstrom

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), dpi=300)

    # ── panel 1: donor/acceptor populations ─────────────────
    ax = axes[0, 0]
    ax.plot(times, s_D / norm, color="#1f77b4", lw=1.8,
            label=r"$|D,\,n{=}0\rangle$ (Donor + 0 photons)")
    ax.plot(times, s_A / norm, color="#d62728", lw=1.8,
            label=r"$|A,\,n{=}1\rangle$  Acceptor + 1 photon")
    ax.set_xlabel("Time (ps)", fontsize=11)
    ax.set_ylabel("Population", fontsize=11)
    ax.set_title("Diabatic populations", fontsize=11)
    ax.set_xlim(0, times[-1]); ax.set_ylim(-0.1, 1.1)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    # ── panel 2: <r_p>(t) — the bond length observable ──────
    ax = axes[0, 1]
    rp_ang = s_rp * ANG
    ax.plot(times, rp_ang, color="#8c564b", lw=1.8,
            label=r"$\langle r_p \rangle(t)$")
    ax.axhline(p.r_p_D / 1.8897, color="#1f77b4", lw=0.9, ls="--",
               label=rf"$r_p^D = {p.r_p_D/1.8897:.2f}$ Å (donor)")
    ax.axhline(p.r_p_A / 1.8897, color="#d62728", lw=0.9, ls="--",
               label=rf"$r_p^A = {p.r_p_A/1.8897:.2f}$ Å (acceptor)")
    ax.set_xlabel("Time (ps)", fontsize=11)
    ax.set_ylabel(r"$\langle r_p \rangle$ (Å)", fontsize=11)
    ax.set_title("Proton position (bond length observable)", fontsize=11)
    ax.set_xlim(0, times[-1])
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    # ── panel 3: conservation check ─────────────────────────
    ax = axes[0, 2]
    total = s_D / norm + s_A / norm
    ax.plot(times, total, color="black", lw=1.5, label="D + A")
    ax.axhline(1.0, color="gray", lw=0.8, ls="--")
    ax.set_xlabel("Time (ps)", fontsize=11)
    ax.set_ylabel("Total population", fontsize=11)
    ax.set_title("Population conservation check", fontsize=11)
    ax.set_xlim(0, times[-1])
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    # ── panel 4: mean solvent coordinate ────────────────────
    ax = axes[1, 0]
    ax.plot(times, s_Rs / norm, color="#2ca02c", lw=1.8)
    ax.axhline(p.Rs0, color="red", lw=0.8, ls="--",
               label=r"$R_s^0$ (Franck-Condon)")
    ax.axhline(0.0, color="gray", lw=0.8, ls=":")
    ax.set_xlabel("Time (ps)", fontsize=11)
    ax.set_ylabel(r"$\langle R_s \rangle$ (Ha$^{1/2}$)", fontsize=11)
    ax.set_title("Mean solvent coordinate", fontsize=11)
    ax.set_xlim(0, times[-1])
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    # ── panel 5: rp vs population (phase portrait) ──────────
    ax = axes[1, 1]
    ax.scatter(s_D / norm, rp_ang, c=times, cmap="viridis",
               s=4, alpha=0.6)
    ax.axvline(0.5, color="gray", lw=0.6, ls=":")
    ax.axhline((p.r_p_D + p.r_p_A) / 2.0 / 1.8897,
               color="gray", lw=0.6, ls=":")
    ax.set_xlabel(r"$\rho_D$ (donor population)", fontsize=11)
    ax.set_ylabel(r"$\langle r_p \rangle$ (Å)", fontsize=11)
    ax.set_title(r"Phase portrait: $\rho_D$ vs $\langle r_p \rangle$"
                 "\n(color = time)", fontsize=10)
    ax.grid(True, alpha=0.3)

    # ── panel 6: polariton free energy surfaces ──────────────
    ax = axes[1, 2]
    Rs_scan  = torch.linspace(-0.15, 0.25, 500, dtype=torch.float64)
    scan_pes = PESTable(p, torch.float64, torch.device("cpu"),
                        Rs_min=-0.15, Rs_max=0.25, Ng=500)
    Ea_raw = scan_pes.Ea_grid.numpy()
    Eb_raw = scan_pes.Eb_grid.numpy()
    Rs_np  = Rs_scan.numpy()
    Ng_plot = len(Rs_np)
    pol_lo  = np.zeros(Ng_plot)
    pol_hi  = np.zeros(Ng_plot)
    for i in range(Ng_plot):
        h11   = Ea_raw[i] + 0.5 * p.omega_c
        h22   = Eb_raw[i] + 1.5 * p.omega_c
        avg   = 0.5 * (h11 + h22)
        diff  = 0.5 * (h11 - h22)
        split = math.sqrt(diff**2 + p.g_c**2)
        pol_lo[i] = (avg - split) / EV_TO_HA
        pol_hi[i] = (avg + split) / EV_TO_HA
    E0 = pol_lo.min()
    pol_lo -= E0;  pol_hi -= E0
    Ea_np = Ea_raw / EV_TO_HA - E0
    Eb_np = Eb_raw / EV_TO_HA - E0
    ax.plot(Rs_np, Ea_np, color="#1f77b4", lw=1.2, ls="--",
            alpha=0.6, label=r"$E_\alpha$ vibronic GS")
    ax.plot(Rs_np, Eb_np, color="#d62728", lw=1.2, ls="--",
            alpha=0.6, label=r"$E_\beta$ vibronic ES")
    ax.plot(Rs_np, pol_lo, color="#9467bd", lw=2.0,
            label=r"Lower polariton $|-\rangle$")
    ax.plot(Rs_np, pol_hi, color="#ff7f0e", lw=2.0,
            label=r"Upper polariton $|+\rangle$")
    ax.axvline(p.Rs0, color="gray", lw=0.8, ls=":", label="FC point")
    ax.set_xlabel(r"$R_s$ (Ha$^{1/2}$)", fontsize=11)
    ax.set_ylabel("Energy (eV)", fontsize=11)
    ax.set_title("Polariton free energy surfaces", fontsize=11)
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    fig.suptitle(
        rf"PI-PCET Polaritonic FBTS  |  $\Delta={p.Delta/EV_TO_HA:.2f}$ eV  "
        rf"$\hbar\omega_c={p.omega_c/EV_TO_HA:.2f}$ eV  "
        rf"$\hbar g_c={p.g_c/EV_TO_HA:.3f}$ eV  "
        rf"$T={p.T_K:.0f}$ K  N={p.ntrj}",
        fontsize=10)

    plt.tight_layout()
    outpath = outdir / "pipcet_fbts_populations.png"
    plt.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {outpath}")



# ============================================================
# Main simulation loop
# ============================================================
def run(p: Params, outdir=".", device="cpu", seed=1234):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    dtype = torch.float32 if p.use_float32 else torch.float64
    zeta, sigma = langevin_setup(p, p.dt_au)

    print(f"dtype={dtype}, device={device}")
    print(f"M={p.M} proton basis states, ntrj={p.ntrj}")
    print(f"M_s={p.M_s:.3e} a.u.  (expect ~4.5e8)")
    print(f"omega_s={p.omega_s/CMINV_TO_HA:.1f} cm-1  (expect ~50-100)")
    print(f"Rs0={p.Rs0:.6f} Ha^(1/2)  (expect ~0.03)")
    print(f"Delta={p.Delta/EV_TO_HA:.2f} eV, "
          f"omega_c={p.omega_c/EV_TO_HA:.2f} eV, "
          f"g_c={p.g_c/EV_TO_HA:.3f} eV")
    print(f"Langevin: zeta={zeta:.3e} a.u.  "
          f"sigma={sigma:.3e} a.u.  "
          f"(f0={p.f0}, tau_L={p.tau_L} ps)")

    pes = PESTable(p, dtype, device, Rs_min=-0.15, Rs_max=0.25, Ng=2000)

    qf, pf, qb, pb, Rs, Ps = init_ensemble(p, dtype, device, seed=seed)

    nprt     = p.mdstep // p.nstout + 1
    tunit_ps = p.dt_au * p.nstout * AUT_TO_PS
    dt       = p.dt_au
    dt_f     = float(dt)

    times   = np.zeros(nprt)
    s_D     = np.zeros(nprt)
    s_A     = np.zeros(nprt)
    s_Rs    = np.zeros(nprt)
    s_wsum  = np.zeros(nprt)
    s_rp    = np.zeros(nprt)
    s_D_Ds  = np.zeros(nprt)
    s_D_As  = np.zeros(nprt)
    s_A_Ds  = np.zeros(nprt)
    s_A_As  = np.zeros(nprt)

    out = compute_outputs(qf, pf, qb, pb, Rs, p, pes)
    s_D[0]=out["pop_D"];  s_A[0]=out["pop_A"]
    s_Rs[0]=out["Rs_avg"]; s_wsum[0]=out["Wsum"]
    s_rp[0]=out["rp_avg"]
    s_D_Ds[0]=out["pop_D_Dside"]; s_D_As[0]=out["pop_D_Aside"]
    s_A_Ds[0]=out["pop_A_Dside"]; s_A_As[0]=out["pop_A_Aside"]

    prt = 0
    sim_time_ps = p.mdstep * p.dt_au * AUT_TO_PS
    print(f"\nRunning {p.mdstep} steps ({sim_time_ps:.2f} ps), "
          f"{p.ntrj} trajectories ...")

    H, F_sys = build_H_and_sysforce(Rs, qf, pf, qb, pb, p, pes)

    bar = tqdm(
        range(1, p.mdstep + 1),
        desc="PI-PCET",
        dynamic_ncols=True,
        bar_format=("{l_bar}{bar}| {n_fmt}/{total_fmt} "
                    "[{elapsed}<{remaining}, {rate_fmt}]  {postfix}"),
    )

    for nmd in bar:

        # 1) half-kick with Langevin force (friction + noise draw 1)
        F_lang = langevin_force(Ps, zeta, sigma, p.M_s)
        Ps = Ps + (0.5 * dt) * (F_sys + F_lang)

        # 2) drift Rs
        Rs = Rs + dt * Ps / p.M_s

        # 3) FBTS mapping propagation
        qf, pf, qb, pb = propagate_mapping_fbts(qf, pf, qb, pb, H, dt_f)

        # 4) recompute H and forces at new Rs
        H, F_sys = build_H_and_sysforce(Rs, qf, pf, qb, pb, p, pes)

        # 5) second half-kick with fresh Langevin force (noise draw 2)
        F_lang = langevin_force(Ps, zeta, sigma, p.M_s)
        Ps = Ps + (0.5 * dt) * (F_sys + F_lang)

        if nmd % p.nstout == 0:
            prt += 1
            out = compute_outputs(qf, pf, qb, pb, Rs, p, pes)
            wsum = out["Wsum"]
            times[prt]  = prt * tunit_ps
            s_D[prt]    = out["pop_D"];   s_A[prt]   = out["pop_A"]
            s_Rs[prt]   = out["Rs_avg"];  s_wsum[prt]= wsum
            s_rp[prt]   = out["rp_avg"]
            s_D_Ds[prt] = out["pop_D_Dside"]; s_D_As[prt] = out["pop_D_Aside"]
            s_A_Ds[prt] = out["pop_A_Dside"]; s_A_As[prt] = out["pop_A_Aside"]

            bar.set_postfix({
                "t"    : f"{times[prt]:.2f}ps",
                "pop_D": f"{out['pop_D']:.3f}",
                "pop_A": f"{out['pop_A']:.3f}",
                "Wsum" : f"{wsum:.4f}",
                "rp"   : f"{out['rp_avg']*0.5292:.3f}A",
                "Rs"   : f"{out['Rs_avg']:.4f}",
            })

    print(f"\nDone.")

    norm = np.where(s_wsum > 0.0, s_wsum, 1.0)
    ANG  = 0.52917721090   # Bohr to Angstrom

    pd.DataFrame({
        "time_ps"   : times,
        "pop_donor" : s_D    / norm,
        "pop_accept": s_A    / norm,
        "Rs_avg"    : s_Rs   / norm,
        "rp_avg_au" : s_rp,               # <r_p>(t) in atomic units
        "rp_avg_ang": s_rp * ANG,         # <r_p>(t) in Angstrom — bond length
        "Wsum"      : s_wsum,
    }).to_csv(outdir / "pipcet_fbts_populations.csv", index=False)

    pd.DataFrame({
        "time_ps"       : times,
        "pop_D_Dside"   : s_D_Ds / norm,
        "pop_D_Aside"   : s_D_As / norm,
        "pop_A_Dside"   : s_A_Ds / norm,
        "pop_A_Aside"   : s_A_As / norm,
    }).to_csv(outdir / "pipcet_fbts_site_resolved.csv", index=False)

    print("  Wrote: pipcet_fbts_populations.csv, pipcet_fbts_site_resolved.csv")

    make_plots(times, s_D, s_A, s_Rs, s_rp, s_wsum, norm, p, outdir)

    return times, s_D / norm, s_A / norm, s_Rs / norm, s_rp * ANG


if __name__ == "__main__":
    import os, platform

    torch.set_num_threads(os.cpu_count() or 1)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 64)
    print("  PI-PCET FBTS — Polaritonic PI-PCET simulation")
    print("=" * 64)
    print(f"  Platform  : {platform.system()} {platform.machine()}")
    print(f"  Python    : {platform.python_version()}")
    print(f"  PyTorch   : {torch.__version__}")
    print(f"  Threads   : {torch.get_num_threads()}")
    if device == "cuda" and torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(torch.cuda.current_device())
        print(f"  Device    : GPU — {prop.name} "
              f"({prop.total_memory/1024**3:.1f} GB, "
              f"CUDA {prop.major}.{prop.minor})")
    else:
        try:
            cpu_name = [l for l in open("/proc/cpuinfo").readlines()
                        if "model name" in l][0].split(":")[1].strip()
        except Exception:
            cpu_name = platform.processor() or "CPU"
        print(f"  Device    : CPU — {cpu_name}")
    print("=" * 64)

    total_t0 = time.perf_counter()

    par = Params()

    # ── auto-compute resonant omega_c from eigenvector character ─
    print("\n  Computing resonant cavity frequency from vibronic gap ...")
    omega_c_res = compute_resonant_omega_c(par)
    print(f"  Resonant omega_c = {omega_c_res/EV_TO_HA:.4f} eV  "
          f"(gap between donor and acceptor vibronic states at Rs0)")
    par.omega_c = omega_c_res

    run(par, outdir=".", device=device, seed=1234)

    total_elapsed = time.perf_counter() - total_t0
    print(f"\n  Total wall time: {total_elapsed:.1f} s  "
          f"({total_elapsed/60:.2f} min)")
    print(f"  Device: {device.upper()}  |  Threads: {torch.get_num_threads()}")
    print("=" * 64)