from __future__ import annotations

import math

import torch

from params import Params, KB_HA, AUT_TO_PS

def langevin_setup(p: Params, dt: float) -> tuple[float, float]:
    zeta  = p.f0 * p.tau_L / AUT_TO_PS
    sigma = 0.0 if p.T_K == 0.0 else math.sqrt(2.0 * KB_HA * p.T_K * zeta / dt)
    return zeta, sigma


def langevin_force(Ps: torch.Tensor,
                   zeta: float, sigma: float,
                   M_s: float) -> torch.Tensor:
    F = -(zeta / M_s) * Ps
    if sigma > 0.0:
        F = F + sigma * torch.randn_like(Ps)
    return F


# ============================================================
# FBTS mapping propagation (exact symplectic rotation)
# ============================================================
@torch.jit.script
def propagate_mapping_fbts(qf: torch.Tensor,
                            pf: torch.Tensor,
                            qb: torch.Tensor,
                            pb: torch.Tensor,
                            H: torch.Tensor,
                            dt: float) -> tuple[torch.Tensor,
                                                torch.Tensor,
                                                torch.Tensor,
                                                torch.Tensor]:
    e, U  = torch.linalg.eigh(H)
    Ut    = U.transpose(1, 2)
    ang   = e * dt
    c     = torch.cos(ang)
    s     = torch.sin(ang)

    qf_t   = torch.bmm(Ut, qf.unsqueeze(2)).squeeze(2)
    pf_t   = torch.bmm(Ut, pf.unsqueeze(2)).squeeze(2)
    qf_new = torch.bmm(U, (c*qf_t + s*pf_t).unsqueeze(2)).squeeze(2)
    pf_new = torch.bmm(U, (-s*qf_t + c*pf_t).unsqueeze(2)).squeeze(2)

    qb_t   = torch.bmm(Ut, qb.unsqueeze(2)).squeeze(2)
    pb_t   = torch.bmm(Ut, pb.unsqueeze(2)).squeeze(2)
    qb_new = torch.bmm(U, (c*qb_t + s*pb_t).unsqueeze(2)).squeeze(2)
    pb_new = torch.bmm(U, (-s*qb_t + c*pb_t).unsqueeze(2)).squeeze(2)

    return qf_new, pf_new, qb_new, pb_new


# ============================================================
# FBTS Observables
# ============================================================
@torch.no_grad()
def compute_outputs(qf, pf, qb, pb, Rs, p, pes=None):
    N = float(qf.shape[0])

    contrib_D = (pf[:,0]*qb[:,0] - qf[:,0]*pb[:,0]) / (2.0*N)
    contrib_A = (pf[:,1]*qb[:,1] - qf[:,1]*pb[:,1]) / (2.0*N)

    rho_D  = contrib_D.sum().item()
    rho_A  = contrib_A.sum().item()
    Wsum   = rho_D + rho_A
    Rs_avg = Rs.mean().item()

    if pes is not None:
        idx_f   = torch.clamp((Rs-pes.Rs_min)/pes.dR, 0.0, float(pes.Ng-2))
        i0      = idx_f.long()
        frac    = idx_f - i0.to(Rs.dtype)
        rp_D_Rs = pes.rp_D_grid[i0]*(1.0-frac) + pes.rp_D_grid[i0+1]*frac
        rp_A_Rs = pes.rp_A_grid[i0]*(1.0-frac) + pes.rp_A_grid[i0+1]*frac
        rp_avg  = (contrib_D*rp_D_Rs + contrib_A*rp_A_Rs).sum().item()
    else:
        rp_avg = float("nan")

    Rs_mid      = p.Rs0 / 2.0
    is_A        = (Rs > Rs_mid).to(Rs.dtype)
    is_D        = 1.0 - is_A
    pop_D_Dside = (contrib_D * is_D).sum().item()
    pop_D_Aside = (contrib_D * is_A).sum().item()
    pop_A_Dside = (contrib_A * is_D).sum().item()
    pop_A_Aside = (contrib_A * is_A).sum().item()

    return dict(
        pop_D=rho_D,             pop_A=rho_A,
        Wsum=Wsum,               Rs_avg=Rs_avg,
        rp_avg=rp_avg,
        pop_D_Dside=pop_D_Dside, pop_D_Aside=pop_D_Aside,
        pop_A_Dside=pop_A_Dside, pop_A_Aside=pop_A_Aside,
    )


# ============================================================
# Initialisation — no bath modes needed with Langevin
# ============================================================
def init_ensemble(p: Params, dtype, device, seed=1234):
    torch.manual_seed(seed)
    N = p.ntrj

    qf = torch.zeros((N, 2), dtype=dtype, device=device)
    pf = torch.zeros((N, 2), dtype=dtype, device=device)
    qb = torch.zeros((N, 2), dtype=dtype, device=device)
    pb = torch.zeros((N, 2), dtype=dtype, device=device)
    qf[:, p.init] = 1.0;  pf[:, p.init] = +1.0
    qb[:, p.init] = 1.0;  pb[:, p.init] = -1.0

    if p.T_K == 0.0:
        Rs = torch.full((N,), float(p.Rs0), dtype=dtype, device=device)
        Ps = torch.zeros(N,               dtype=dtype, device=device)
    else:
        beta   = 1.0 / (KB_HA * p.T_K)
        tanh_x = math.tanh(p.omega_s * beta / 2.0)
        sig_Rs = 1.0 / math.sqrt(2.0 * p.M_s * p.omega_s * tanh_x)
        sig_Ps = math.sqrt(p.M_s * p.omega_s * tanh_x / 2.0)
        Rs = torch.normal(mean=float(p.Rs0), std=float(sig_Rs),
                          size=(N,), dtype=dtype, device=device)
        Ps = torch.normal(mean=0.0,          std=float(sig_Ps),
                          size=(N,), dtype=dtype, device=device)

    return qf, pf, qb, pb, Rs, Ps