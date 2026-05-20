# PI-PIPCET
# PI-PCET FBTS Simulation

A PyTorch-based simulation framework for studying **polaritonic proton-coupled electron transfer (PI-PCET)** dynamics using the **Forward–Backward Trajectory Solution (FBTS)** method.  
The code propagates coupled electronic, protonic, photonic, and solvent-coordinate dynamics, while tracking donor/acceptor populations, proton-position observables, solvent motion, and polaritonic free-energy surfaces.

---

## Overview

This project models a two-state proton-coupled electron transfer system under optional cavity coupling. The vibronic donor and acceptor states are constructed from a proton basis, reduced into an effective two-level polaritonic Hamiltonian, and propagated using semiclassical FBTS dynamics with Langevin solvent motion.
---

## Key Features

- FBTS mapping-variable propagation with exact symplectic rotation
- Character-based donor and acceptor vibronic-state identification
- Precomputed potential-energy surface table for efficient trajectory propagation
- Langevin solvent dynamics with friction and thermal noise
- Proton-position observable tracking through `<r_p>(t)`
- Population conservation diagnostics
- Site-resolved donor/acceptor population outputs
- Automatic CSV and high-resolution PNG output generation
- CPU and CUDA GPU support through PyTorch

---

## Project Structure

```text
.
├── main_and_plots.py   # Main simulation driver and plotting routines
├── params.py           # Physical constants and simulation parameters
├── hamiltonian.py      # Vibronic Hamiltonian, PES table, and system force
├── dynamics.py         # FBTS propagation, Langevin dynamics, and observables
├── __init__.py         # Package exports
└── README.md
```

> If your uploaded files still have names such as `main_and_plots(10).py`, rename them before pushing to GitHub:
>
> ```bash
> mv "main_and_plots(10).py" main_and_plots.py
> mv "params(9).py" params.py
> mv "hamiltonian(8).py" hamiltonian.py
> mv "dynamics(8).py" dynamics.py
> mv "__init__(7).py" __init__.py
> ```

---

## Installation

Create a clean Python environment:

```bash
conda create -n pipcet-fbts python=3.10
conda activate pipcet-fbts
```

Install the required packages:

```bash
pip install numpy pandas matplotlib tqdm torch
```

For GPU acceleration, install the PyTorch build that matches your CUDA version from the official PyTorch installation page.

---

## How to Run

Run the main script:

```bash
python main_and_plots.py
```

The code automatically detects whether CUDA is available:

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
```

Simulation outputs are written to the working directory.

---

## Output Files

After a successful run, the following files are generated:

```text
pipcet_fbts_populations.csv
pipcet_fbts_site_resolved.csv
pipcet_fbts_populations.png
```

### `pipcet_fbts_populations.csv`

Contains the main time-dependent observables:

| Column | Meaning |
|---|---|
| `time_ps` | Time in picoseconds |
| `pop_donor` | Donor-state population |
| `pop_accept` | Acceptor-state population |
| `Rs_avg` | Average solvent coordinate |
| `rp_avg_au` | Average proton position in atomic units |
| `rp_avg_ang` | Average proton position in Å |
| `Wsum` | FBTS population normalization check |

### `pipcet_fbts_site_resolved.csv`

Contains donor/acceptor populations separated by solvent-coordinate region:

| Column | Meaning |
|---|---|
| `pop_D_Dside` | Donor population on donor side |
| `pop_D_Aside` | Donor population on acceptor side |
| `pop_A_Dside` | Acceptor population on donor side |
| `pop_A_Aside` | Acceptor population on acceptor side |

### `pipcet_fbts_populations.png`

A six-panel summary figure showing:

1. Donor and acceptor populations  
2. Proton-position observable  
3. Population conservation  
4. Mean solvent coordinate  
5. Phase portrait of donor population vs proton position  
6. Vibronic and polaritonic free-energy surfaces  

---

## Main Parameters

Important parameters are defined in `params.py`.

| Parameter | Description |
|---|---|
| `ntrj` | Number of trajectories |
| `dt_au` | Time step in atomic units |
| `mdstep` | Number of molecular-dynamics steps |
| `M` | Number of proton basis states |
| `omega_p` | Proton vibrational frequency |
| `V_DA` | Donor-acceptor electronic coupling |
| `Delta` | Donor-acceptor energy bias |
| `T_K` | Temperature in Kelvin |
| `omega_c` | Cavity frequency |
| `g_c` | Light-matter coupling strength |
| `Rs0` | Franck-Condon solvent coordinate |
| `omega_s` | Solvent-mode frequency |

The default simulation uses:

```python
ntrj = 500
M = 40
T_K = 300.0
omega_c = 0.0
g_c = 0.0
```

---

## Method Summary

The simulation follows these main steps:

1. Build the vibronic donor-acceptor Hamiltonian in a proton basis.
2. Identify donor-like and acceptor-like vibronic states by eigenvector character.
3. Precompute energy surfaces and their gradients on a solvent-coordinate grid.
4. Initialize FBTS mapping variables and solvent coordinates.
5. Propagate the solvent coordinate using a Langevin velocity-Verlet scheme.
6. Propagate FBTS mapping variables using exact Hamiltonian rotation.
7. Compute populations, proton observables, and conservation diagnostics.
8. Save CSV data and generate publication-ready plots.

---

## Notes on Cavity-Free Simulations

To run the system without cavity effects, keep:

```python
omega_c = 0.0
g_c = 0.0
```

This removes the polaritonic coupling and gives the reference PI-PCET dynamics without light-matter interaction.

If you want to study the resonant cavity case, set `g_c` to a nonzero value and allow `omega_c` to be computed from the vibronic donor-acceptor gap in `main_and_plots.py`.

---

## Citation

If this code is used in a thesis, report, or publication, cite it as:

```text
PI-PCET FBTS Simulation Code: A PyTorch implementation of semiclassical
Forward–Backward Trajectory Solution dynamics for polaritonic proton-coupled
electron transfer.
```

---

## License

Add a license before publishing this repository.  
For academic open-source projects, the MIT License is a simple and permissive choice.

---

## Author

Developed for research on semiclassical simulations of proton-coupled electron transfer and polaritonic chemistry.
