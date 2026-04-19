"""
negf_scf.solvers.poisson1d — 1D Poisson Equation Solver (Finite Differences)
=============================================================================

Solves the 1D electrostatics problem that closes the NEGF-SCF loop:

    d/dx [ ε(x) dφ/dx ] = −ρ(x)

with Dirichlet boundary conditions  φ(0) = φ_left,  φ(N-1) = φ_right.

Role in the SCF loop
--------------------
After each NEGF step we have the electron density n_i on each site.
The charge density relative to the neutral background is

    ρ_i = −(n_i − n0_i)       (sign convention: electrons carry charge −e;
                                here e=+1 in our tight-binding units)

Poisson's equation then gives a *new* electrostatic potential φ_i, which is
fed back into the Hamiltonian

    H = H_0 + diag(φ)

and the cycle repeats until φ converges.

Finite-Difference Discretisation
---------------------------------
For non-uniform permittivity ε(x), a second-order centered scheme at
interior node i reads:

    ε_{i-1/2} (φ_{i-1} − φ_i)/Δx² + ε_{i+1/2} (φ_{i+1} − φ_i)/Δx² = −ρ_i

where the half-point permittivity is approximated as
    ε_{i-1/2} ≈ ε_{i-1},   ε_{i+1/2} ≈ ε_i    (left-cell average)

This yields a tridiagonal system A φ = b, solved by numpy.linalg.solve.

Notes on units
--------------
For a toy tight-binding model all quantities are dimensionless:
  * Energies in eV,  distances in lattice spacings (dx = 1),
  * ρ is dimensionless charge excess per site,
  * The Poisson equation is used in "scaled" form with the physical
    factor q / (ε₀ ε_r) absorbed into the coupling constant.

References
----------
- R. Lake & S. Datta, PRB 45, 6670 (1992) — NEGF-Poisson self-consistency
- W. H. Press et al., "Numerical Recipes", Ch. 2 — tridiagonal systems
"""

import numpy as np


def solve_poisson_1d(rho: np.ndarray,
                     eps_r: np.ndarray,
                     dx: float,
                     phi_left: float,
                     phi_right: float) -> np.ndarray:
    """
    Solve the 1D Poisson equation with Dirichlet boundary conditions.

    Equation:  d/dx [ε_r(x) dφ/dx] = −ρ(x)
    BCs:       φ[0] = phi_left,  φ[N-1] = phi_right

    Parameters
    ----------
    rho       : (N,) array — charge density per site (dimensionless in TB units)
    eps_r     : (N,) array — relative permittivity at each site (1.0 = vacuum)
    dx        : lattice spacing (set to 1.0 for dimensionless TB calculations)
    phi_left  : Dirichlet BC at left boundary (eV, equals left chemical potential
                in the common convention φ_L = μ_L)
    phi_right : Dirichlet BC at right boundary (eV, equals right chemical potential)

    Returns
    -------
    phi : (N,) float array — electrostatic potential on each site (eV)

    Implementation notes
    --------------------
    The assembled matrix A is tridiagonal:
      * Row 0    (left BC):   A[0,0] = 1,           b[0] = phi_left
      * Row N-1  (right BC):  A[N-1,N-1] = 1,       b[N-1] = phi_right
      * Row i (interior):
          A[i, i-1] =  ε_{i-1} / dx²
          A[i, i]   = −(ε_{i-1} + ε_i) / dx²
          A[i, i+1] =  ε_i / dx²
          b[i]      = −ρ[i]

    For uniform ε = 1 and dx = 1 this reduces to the standard 1D Laplacian
    stencil [1, −2, 1] and the solution is the linear interpolant corrected
    by the charge profile.
    """
    N = len(rho)
    A = np.zeros((N, N), dtype=float)      # coefficient matrix (tridiagonal)
    b = -rho.copy().astype(float)          # RHS starts as −ρ

    # ── Boundary conditions (Dirichlet) ────────────────────────────────────
    # Row 0: φ[0] = phi_left  →  1·φ[0] = phi_left
    A[0, 0] = 1.0
    b[0]    = phi_left

    # Row N-1: φ[N-1] = phi_right
    A[N - 1, N - 1] = 1.0
    b[N - 1]        = phi_right

    # ── Interior nodes: finite-difference stencil ──────────────────────────
    for i in range(1, N - 1):
        # Half-point permittivities:
        #   ε_{i-1/2} ≈ eps_r[i-1]  (left interface)
        #   ε_{i+1/2} ≈ eps_r[i]    (right interface)
        eL = eps_r[i - 1]   # left half-point
        eR = eps_r[i]       # right half-point

        A[i, i - 1] =  eL / dx**2          # coupling to left neighbour
        A[i, i]     = -(eL + eR) / dx**2   # self (diagonal)
        A[i, i + 1] =  eR / dx**2          # coupling to right neighbour

    # ── Solve A φ = b ────────────────────────────────────────────────────
    # For the typical system sizes in NEGF-SCF (N ~ 20–200) a direct
    # solver is fast and numerically robust.  A sparse or Thomas-algorithm
    # solver could be used for N > 1000.
    phi = np.linalg.solve(A, b)

    return phi
