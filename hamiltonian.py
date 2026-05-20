from __future__ import annotations

import math
import time

import torch

from params import Params, EV_TO_HA, CMINV_TO_HA, ANG_TO_BOHR

def _build_block(M, ho_levels, offdiag_vals, diag_shift, solvent_diag, extra_diag,
                 dtype, device):
    block = torch.zeros(M, M, dtype=dtype, device=device)
    idx   = torch.arange(M, device=device)
    block[idx, idx]             = ho_levels + diag_shift + solvent_diag + extra_diag
    block[idx[:-1], idx[:-1]+1] = offdiag_vals
    block[idx[:-1]+1, idx[:-1]] = offdiag_vals
    return block


# ============================================================
# Precomputed constant tensors for Hep
# ============================================================
class HepCache:
    def __init__(self, p: Params, dtype, device):
        M    = p.M
        hbar = 1.0
        ladder = math.sqrt(hbar / (2.0 * p.m_p * p.omega_p))
        m_idx  = torch.arange(M, dtype=dtype, device=device)

        self.ho_levels   = (m_idx + 0.5) * hbar * p.omega_p
        sqrt_mp1         = torch.sqrt(m_idx[:-1] + 1.0)
        self.offdiag_D   = torch.tensor(
            -p.m_p * p.omega_p**2 * p.r_p_D * ladder,
            dtype=dtype, device=device) * sqrt_mp1
        self.offdiag_A   = torch.tensor(
            -p.m_p * p.omega_p**2 * p.r_p_A * ladder,
            dtype=dtype, device=device) * sqrt_mp1
        self.diag_D      = torch.tensor(
            0.5 * p.m_p * p.omega_p**2 * p.r_p_D**2, dtype=dtype, device=device)
        self.diag_A      = torch.tensor(
            0.5 * p.m_p * p.omega_p**2 * p.r_p_A**2, dtype=dtype, device=device)
        self.Delta       = torch.tensor(p.Delta,   dtype=dtype, device=device)
        self.V_DA        = torch.tensor(p.V_DA,    dtype=dtype, device=device)
        self.half_Ms_ws2 = torch.tensor(
            0.5 * p.M_s * p.omega_s**2, dtype=dtype, device=device)
        self.Rs0         = torch.tensor(p.Rs0,     dtype=dtype, device=device)
        self.idx         = torch.arange(M,   dtype=torch.long, device=device)
        self.idx_s       = torch.arange(M-1, dtype=torch.long, device=device)
        self.M           = M


def build_rp_matrix(p: Params, dtype, device) -> torch.Tensor:
    M      = p.M
    # prefactor: sqrt(hbar / (m_p * omega_p)) * 1/sqrt(2)
    # in a.u. hbar = 1
    prefac = math.sqrt(1.0 / (p.m_p * p.omega_p)) / math.sqrt(2.0)

    m_idx  = torch.arange(M, dtype=dtype, device=device)
    offdiag = prefac * torch.sqrt(m_idx[1:])

    rp = torch.zeros(2*M, 2*M, dtype=dtype, device=device)

    idx_s = torch.arange(M-1, device=device)
    rp[idx_s,   idx_s+1] = offdiag
    rp[idx_s+1, idx_s]   = offdiag

    rp[M+idx_s,   M+idx_s+1] = offdiag
    rp[M+idx_s+1, M+idx_s]   = offdiag

    return rp


def build_Hep_batch(Rs: torch.Tensor, p: Params,
                    cache: "HepCache | None" = None) -> torch.Tensor:

    N      = Rs.shape[0]
    dtype  = Rs.dtype
    device = Rs.device

    if cache is None:
        cache = HepCache(p, dtype, device)

    M     = cache.M
    idx   = cache.idx
    idx_s = cache.idx_s

    solv_D = cache.half_Ms_ws2 * Rs * Rs
    solv_A = cache.half_Ms_ws2 * (Rs - cache.Rs0) ** 2

    H = torch.zeros(N, 2*M, 2*M, dtype=dtype, device=device)

    H[:, idx, idx]         = cache.ho_levels.unsqueeze(0) + cache.diag_D + solv_D.unsqueeze(1)
    H[:, idx_s, idx_s+1]   = cache.offdiag_D.unsqueeze(0).expand(N, -1)
    H[:, idx_s+1, idx_s]   = cache.offdiag_D.unsqueeze(0).expand(N, -1)

    H[:, M+idx, M+idx]     = cache.ho_levels.unsqueeze(0) + cache.diag_A + solv_A.unsqueeze(1) - cache.Delta
    H[:, M+idx_s, M+idx_s+1] = cache.offdiag_A.unsqueeze(0).expand(N, -1)
    H[:, M+idx_s+1, M+idx_s] = cache.offdiag_A.unsqueeze(0).expand(N, -1)

    H[:, idx,   M+idx] = cache.V_DA
    H[:, M+idx, idx]   = cache.V_DA

    return H


def vibronic_energies_by_character(Rs: torch.Tensor, p: Params):
    M      = p.M
    Rs_cpu = Rs.cpu().double()
    cpu_c  = HepCache(p, torch.float64, torch.device("cpu"))
    H      = build_Hep_batch(Rs_cpu, p, cpu_c)

    evals, evecs = torch.linalg.eigh(H)

    donor_char    = (evecs[:, 0:M, :] ** 2).sum(dim=1)
    acceptor_char = (evecs[:, M:,  :] ** 2).sum(dim=1)

    rp_mat = build_rp_matrix(p, torch.float64, torch.device("cpu"))

    N_batch  = Rs.shape[0]
    E_donor   = torch.zeros(N_batch, dtype=torch.float64)
    E_accept  = torch.zeros(N_batch, dtype=torch.float64)
    rp_donor  = torch.zeros(N_batch, dtype=torch.float64)
    rp_accept = torch.zeros(N_batch, dtype=torch.float64)

    for b in range(N_batch):
        d_char = donor_char[b]
        a_char = acceptor_char[b]
        ev     = evals[b]

        donor_mask = (d_char > 0.5).nonzero(as_tuple=True)[0]
        di = int(donor_mask[0].item()) if donor_mask.numel() > 0 \
             else int(d_char.argmax().item())
        E_donor[b] = ev[di]

        accept_mask = (a_char > 0.5).nonzero(as_tuple=True)[0]
        ai = int(accept_mask[0].item()) if accept_mask.numel() > 0 \
             else int(a_char.argmax().item())
        E_accept[b] = ev[ai]

        v_d = evecs[b, :, di]
        v_a = evecs[b, :, ai]
        rp_donor[b]  = v_d @ rp_mat @ v_d
        rp_accept[b] = v_a @ rp_mat @ v_a

    return (E_donor.to(Rs.device),   E_accept.to(Rs.device),
            rp_donor.to(Rs.device),  rp_accept.to(Rs.device))


def compute_resonant_omega_c(p: Params) -> float:
    Rs0_t          = torch.tensor([p.Rs0], dtype=torch.float64)
    E_D, E_A, _, _ = vibronic_energies_by_character(Rs0_t, p)
    return (E_D[0] - E_A[0]).item()

class PESTable:
    def __init__(self, p: Params, dtype, device,
                 Rs_min: float = -0.15,
                 Rs_max: float = 0.25,
                 Ng: int = 2000):

        print(f"  Precomputing PES (character-based) on {Ng}-point grid "
              f"[{Rs_min:.3f}, {Rs_max:.3f}] Ha^(1/2) ...")
        t0   = time.perf_counter()
        Rs_g = torch.linspace(Rs_min, Rs_max, Ng, dtype=torch.float64)

        chunk = 200
        ED_list, EA_list = [], []
        rp_D_list, rp_A_list = [], []
        for i in range(0, Ng, chunk):
            E_D, E_A, rp_D, rp_A = vibronic_energies_by_character(Rs_g[i:i+chunk], p)
            ED_list.append(E_D.cpu());    EA_list.append(E_A.cpu())
            rp_D_list.append(rp_D.cpu()); rp_A_list.append(rp_A.cpu())

        ED_g  = torch.cat(ED_list)
        EA_g  = torch.cat(EA_list)
        rp_D_g = torch.cat(rp_D_list)
        rp_A_g = torch.cat(rp_A_list)


        dR   = Rs_g[1] - Rs_g[0]
        dED  = torch.zeros_like(ED_g); dEA = torch.zeros_like(EA_g)
        dED[1:-1] = (ED_g[2:] - ED_g[:-2]) / (2.0 * dR)
        dEA[1:-1] = (EA_g[2:] - EA_g[:-2]) / (2.0 * dR)
        dED[0]  = (ED_g[1] - ED_g[0])  / dR; dED[-1] = (ED_g[-1]-ED_g[-2]) / dR
        dEA[0]  = (EA_g[1] - EA_g[0])  / dR; dEA[-1] = (EA_g[-1]-EA_g[-2]) / dR

        Rs0_idx          = int(torch.argmin(torch.abs(Rs_g - p.Rs0)).item())
        self.omega_c_res = float((ED_g[Rs0_idx] - EA_g[Rs0_idx]).item())

        self.Rs_grid   = Rs_g.to(dtype=dtype, device=device)
        self.Ea_grid   = ED_g.to(dtype=dtype, device=device)
        self.Eb_grid   = EA_g.to(dtype=dtype, device=device)
        self.dEa_grid  = dED.to(dtype=dtype, device=device)
        self.dEb_grid  = dEA.to(dtype=dtype, device=device)

        self.rp_D_grid = rp_D_g.to(dtype=dtype, device=device)
        self.rp_A_grid = rp_A_g.to(dtype=dtype, device=device)
        self.Rs_min    = float(Rs_g[0]); self.Rs_max = float(Rs_g[-1])
        self.dR        = float(dR);      self.Ng     = Ng

        elapsed = time.perf_counter() - t0
        ANG     = 1.0 / 1.8897259886   # Bohr to Angstrom
        print(f"  PES table done in {elapsed:.1f} s")
        print(f"  E_donor(Rs0)     = {ED_g[Rs0_idx]/EV_TO_HA:.4f} eV")
        print(f"  E_acceptor(Rs0)  = {EA_g[Rs0_idx]/EV_TO_HA:.4f} eV")
        print(f"  Resonant omega_c = {self.omega_c_res/EV_TO_HA:.4f} eV")
        print(f"  <r_p> donor  @ Rs0 = {rp_D_g[Rs0_idx]*ANG:.4f} Ang  "
              f"(expect ~{p.r_p_D/1.8897:.3f} Ang = r_p^D)")
        print(f"  <r_p> accept @ Rs0 = {rp_A_g[Rs0_idx]*ANG:.4f} Ang  "
              f"(expect ~{p.r_p_A/1.8897:.3f} Ang = r_p^A)")


@torch.jit.script
def _interp1d(Rs: torch.Tensor,
               Rs_min: float, dR: float, Ng: int,
               Y: torch.Tensor) -> torch.Tensor:
    idx_f = (Rs - Rs_min) / dR
    idx_f = torch.clamp(idx_f, 0.0, float(Ng - 2))
    i0    = idx_f.long()
    frac  = idx_f - i0.float()
    return Y[i0] * (1.0 - frac) + Y[i0 + 1] * frac


def build_H_and_sysforce(Rs: torch.Tensor,
                          qf: torch.Tensor,
                          pf: torch.Tensor,
                          qb: torch.Tensor,
                          pb: torch.Tensor,
                          p: Params,
                          pes: "PESTable"):

    Ea_c = _interp1d(Rs, pes.Rs_min, pes.dR, pes.Ng, pes.Ea_grid)
    Eb_c = _interp1d(Rs, pes.Rs_min, pes.dR, pes.Ng, pes.Eb_grid)
    dEa  = _interp1d(Rs, pes.Rs_min, pes.dR, pes.Ng, pes.dEa_grid)
    dEb  = _interp1d(Rs, pes.Rs_min, pes.dR, pes.Ng, pes.dEb_grid)

    hw2  = 0.5  * p.omega_c
    hw32 = 1.5  * p.omega_c
    hgc  = p.g_c

    N   = Rs.shape[0]
    H   = torch.zeros(N, 2, 2, dtype=Rs.dtype, device=Rs.device)
    H[:, 0, 0] = Ea_c + hw2
    H[:, 1, 1] = Eb_c + hw32
    H[:, 0, 1] = hgc
    H[:, 1, 0] = hgc

    n0    = 0.25 * (qf[:, 0]**2 + pf[:, 0]**2 + qb[:, 0]**2 + pb[:, 0]**2)
    n1    = 0.25 * (qf[:, 1]**2 + pf[:, 1]**2 + qb[:, 1]**2 + pb[:, 1]**2)
    F_sys = -(dEa * n0 + dEb * n1)

    return H, F_sys