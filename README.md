# negf-scf

A Python package for **self-consistent quantum transport simulations** using the Non-Equilibrium Green's Function (NEGF) formalism coupled to a 1D Poisson equation.

The package implements the full **NEGF-Poisson SCF loop**:
charges from the quantum calculation update the electrostatic potential,
which feeds back into the Hamiltonian — iterated until self-consistency.
An optional **C++ extension** (Eigen + OpenMP) accelerates the energy integration inner loop.

---

## Features

- **NEGF core**: retarded Green's function G^r, lesser G^<, Fisher-Lee transmission T(E)
- **Wide-Band Limit (WBL)** contacts: energy-independent self-energy Σ = −iγ/2
- **1D Poisson solver**: finite-difference with variable permittivity and Dirichlet BCs
- **SCF loop**: linear mixing, convergence monitoring, configurable tolerance
- **Hybrid backend**: transparent Python / C++ dispatch via `SCFRunnerHybrid`
- **Modular design**: models, solvers, and runners are decoupled for easy extension

---

## Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/negf-scf.git
cd negf-scf

# Install in editable mode
pip install -e .
```

**Dependencies:** numpy, scipy (optional for future sparse solvers)

**Optional C++ acceleration** (see `cpp_extension/README.md`):
```bash
pip install pybind11
sudo apt install libeigen3-dev  # Linux
cd cpp_extension && python setup.py build_ext --inplace
```

---

## Quick Start

### Basic SCF calculation

```python
import numpy as np
from negf_scf import Chain1D, SCFRunner1D

# 1. Build device: 50-site 1D tight-binding chain (bandwidth = 4t = 4 eV)
device = Chain1D(N=50, t=1.0, eps0=0.0)

# 2. Energy grid covering the full band
E = np.linspace(-3.0, 3.0, 1201)

# 3. Transport parameters: 1 V bias at 300 K
runner = SCFRunner1D(device, N=50, E_grid=E,
                     muL=0.5, muR=-0.5, T=300.0,
                     gammaL=0.5, gammaR=0.5)

# 4. Run SCF loop
result = runner.run(maxit=200, alpha=0.3, tol=1e-5,
                    phi_left=0.5, phi_right=-0.5)

print(f"Converged: {result['converged']} in {result['iters']} iterations")
print(f"Current:   {result['I_est']:.4f}  (arb. units ∝ 2e/h)")
```

### Using the C++ backend

```python
from negf_scf import SCFRunnerHybrid

runner = SCFRunnerHybrid(device, N=50, E_grid=E,
                          muL=0.5, muR=-0.5, T=300.0,
                          gammaL=0.5, gammaR=0.5,
                          use_cpp=True)   # falls back silently if not compiled
result = runner.run(verbose=True)
```

### Using solvers directly

```python
import numpy as np
from negf_scf import self_energy_wbl, gamma_from_sigma, retarded_green, transmission

N  = 10
H  = ...  # your Hamiltonian

SigmaL = self_energy_wbl(gamma=0.5, N=N, contact='left')
SigmaR = self_energy_wbl(gamma=0.5, N=N, contact='right')
GammaL = gamma_from_sigma(SigmaL)
GammaR = gamma_from_sigma(SigmaR)

E  = 0.0
Gr = retarded_green(E, H, SigmaL, SigmaR)
T  = transmission(Gr, GammaL, GammaR)
print(f"T(E=0) = {T:.4f}")
```

---

## Repository Structure

```
negf-scf/
├── negf_scf/
│   ├── __init__.py          # package entry point, public API
│   ├── utils.py             # Fermi-Dirac, linear mixing, convergence metric
│   ├── scf.py               # SCFRunner1D — pure Python SCF loop
│   ├── scf_hybrid.py        # SCFRunnerHybrid — Python/C++ dispatch
│   ├── models/
│   │   ├── __init__.py
│   │   └── chain1d.py       # 1D tight-binding chain Hamiltonian
│   └── solvers/
│       ├── __init__.py
│       ├── greens.py         # G^r, G^<, T(E) — NEGF core
│       ├── wbl.py            # Wide-Band Limit self-energy
│       └── poisson1d.py      # 1D Poisson FD solver
├── scripts/
│   ├── run_scf.py            # basic demo (pure Python)
│   └── run_scf_hybrid.py     # advanced demo with C++ backend + timing
├── tests/
│   └── smoke_test.py         # pytest smoke test
├── cpp_extension/
│   ├── negf_solver.cpp       # pybind11 + Eigen + OpenMP implementation
│   ├── setup.py              # build script
│   ├── CMakeLists.txt        # CMake alternative
│   └── README.md             # build instructions
├── requirements.txt
├── setup.py
└── README.md
```

---

## Theory Background

### NEGF Transport Theory

For a device coupled to left (L) and right (R) reservoirs at chemical potentials μ_L and μ_R:

**Self-energies** (Wide-Band Limit):
```
Σ_{L/R} = −iγ_{L/R}/2 · |boundary⟩⟨boundary|
```

**Broadening matrices**:
```
Γ_{L/R} = i(Σ_{L/R} − Σ†_{L/R})
```

**Retarded Green's function**:
```
G^r(E) = [(E + iη)I − H − Σ_L − Σ_R]^{-1}
```

**Lesser Green's function** (electron density matrix):
```
G^<(E) = G^r [Γ_L f_L(E) + Γ_R f_R(E)] (G^r)†
```

**Local electron density**:
```
n_i = −(1/π) ∫ Im G^<_{ii}(E) dE
```

**Transmission** (Fisher-Lee formula):
```
T(E) = Tr[Γ_L G^r Γ_R (G^r)†]
```

**Current** (Landauer formula):
```
I = (2e/h) ∫ T(E) [f_L(E) − f_R(E)] dE
```

### NEGF-Poisson SCF Loop

```
φ_init (linear ramp)
    ↓
H(φ) = H₀ + diag(φ)      ← Hamiltonian with potential
    ↓
NEGF → n_i                 ← charge density
    ↓
ρ = −(n_i − n₀)           ← charge excess
    ↓
∇(ε∇φ) = −ρ   → φ_new    ← Poisson equation
    ↓
φ ← α φ_new + (1−α) φ     ← linear mixing
    ↓
‖Δφ‖/‖φ‖ < tol?  → done  ← convergence check
```

---

## Running the Scripts

```bash
# Basic run (pure Python, ~1–5 min for N=50, nE=1201)
python scripts/run_scf.py

# Hybrid run with progress output and physical analysis
python scripts/run_scf_hybrid.py

# Tests
pytest tests/smoke_test.py -v
```

---

## References

1. S. Datta, *Electronic Transport in Mesoscopic Systems*, Cambridge (1995)
2. S. Datta, *Quantum Transport: Atom to Transistor*, Cambridge (2005)
3. R. Lake & S. Datta, *Self-consistent Green's-function method for transport*, PRB **45**, 6670 (1992)
4. M. Brandbyge et al., *Density-functional method for nonequilibrium transport*, PRB **65**, 165401 (2002)
5. Y. Meir & N. S. Wingreen, *Landauer formula for the current through an interacting electron region*, PRL **68**, 2512 (1992)

---

## License

MIT License
