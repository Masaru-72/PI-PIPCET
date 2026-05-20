from __future__ import annotations

import math
from dataclasses import dataclass, field

# ============================================================
# Unit conversions
# ============================================================
EV_TO_HA    = 1.0 / 27.211386245988
CMINV_TO_HA = 1.0 / 219474.6313705
FS_TO_AUT   = 41.3413745758
AMU_TO_ME   = 1822.888486209
AUT_TO_PS   = 2.4188843265857e-5
KB_HA       = 3.1668114e-6
ANG_TO_BOHR = 1.8897259886


# ============================================================
# Parameters
# ============================================================
@dataclass
class Params:
    ntrj   : int   = 500
    dt_au  : float = 0.5 * FS_TO_AUT
    mdstep : int   = int(10.0 / (0.5 * FS_TO_AUT * AUT_TO_PS))
    nstout : int   = 5

    M      : int   = 40
    omega_p: float = 3000.0 * CMINV_TO_HA
    m_p    : float = 1.0073 * AMU_TO_ME
    r_p_D  : float = 0.0
    r_p_A  : float = 0.5 * ANG_TO_BOHR

    V_DA   : float = 0.03 * EV_TO_HA
    Delta  : float = 1.0  * EV_TO_HA

    f0     : float = 55.7
    lam    : float = 0.65 * EV_TO_HA
    tau_L  : float = 0.225
    M_s    : float = 0.265 / (AUT_TO_PS ** 2)

    # cavity OFF
    omega_c: float = 0.0
    g_c    : float = 0.0

    init   : int = 0

    N_bath : int = 100
    xi     : float = 24.0
    w_b    : float = 600.0 * CMINV_TO_HA
    m_bath : float = 1.0

    T_K    : float = 300.0
    dR_num : float = 1e-4
    use_float32: bool = False

    Rs0    : float = field(init=False)
    omega_s: float = field(init=False)

    def __post_init__(self):
        self.Rs0     = math.sqrt(2.0 * self.lam / self.f0)
        self.omega_s = math.sqrt(self.f0 / self.M_s)