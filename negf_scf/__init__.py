"""
negf_scf — NEGF-Poisson Self-Consistent Transport Solver
=========================================================

A Python package for quantum transport simulations using the Non-Equilibrium
Green's Function (NEGF) formalism coupled to a 1D Poisson equation, enabling
self-consistent calculation of the electrostatic potential in a biased device.

Core workflow
-------------
1. Build a device Hamiltonian (e.g. Chain1D)
2. Attach WBL leads (self_energy_wbl)
3. Compute G^r, G^<, T(E) via NEGF functions
4. Integrate to get charge density n_i
5. Solve Poisson for updated potential φ
6. Repeat 1–5 until convergence  →  use SCFRunner1D or SCFRunnerHybrid

Quick start
-----------
    import numpy as np
    from negf_scf import Chain1D, SCFRunner1D

    device = Chain1D(N=50, t=1.0)
    E      = np.linspace(-3, 3, 1201)

    runner = SCFRunner1D(device, N=50, E_grid=E,
                         muL=0.5, muR=-0.5, T=300,
                         gammaL=0.5, gammaR=0.5)
    result = runner.run(maxit=200, alpha=0.3, tol=1e-5,
                        phi_left=0.5, phi_right=-0.5)

    print(f"Converged: {result['converged']} in {result['iters']} iterations")
    print(f"Current:   {result['I_est']:.4f}  (arb. units)")
"""

# ── Device models ─────────────────────────────────────────────────────────────
from .models.chain1d import Chain1D

# ── Physics solvers ───────────────────────────────────────────────────────────
from .solvers.greens   import retarded_green, lesser_green, transmission
from .solvers.wbl      import self_energy_wbl, gamma_from_sigma
from .solvers.poisson1d import solve_poisson_1d

# ── SCF runners ───────────────────────────────────────────────────────────────
from .scf        import SCFRunner1D
from .scf_hybrid import SCFRunnerHybrid

# ── Utilities ─────────────────────────────────────────────────────────────────
from .utils import fermi, linear_mixing, rel_err

__all__ = [
    # Models
    "Chain1D",
    # Solvers
    "retarded_green", "lesser_green", "transmission",
    "self_energy_wbl", "gamma_from_sigma",
    "solve_poisson_1d",
    # SCF runners
    "SCFRunner1D", "SCFRunnerHybrid",
    # Utils
    "fermi", "linear_mixing", "rel_err",
]

__version__ = "0.1.0"
