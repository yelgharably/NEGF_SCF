"""
negf_scf.scf — Self-Consistent Field (SCF) Runner for NEGF-Poisson
===================================================================

Implements the NEGF-Poisson self-consistent loop that couples quantum
transport (NEGF) to electrostatics (Poisson equation):

    ┌─────────────────────────────────────────────┐
    │  Initial guess: φ = linear ramp μ_L → μ_R   │
    └──────────────────┬──────────────────────────┘
                       │
           ┌───────────▼────────────┐
           │  H(φ) = H₀ + diag(φ)  │  ← add current potential to Hamiltonian
           └───────────┬────────────┘
                       │
           ┌───────────▼─────────────────────────────────────┐
           │  NEGF energy integrals (SCFRunner1D.energy_integrals)      │
           │  • Compute Σ_L, Σ_R, Γ_L, Γ_R  (WBL)           │
           │  • For each energy E on the grid:                │
           │      G^r(E) → G^<(E) → n_i(E)  and  T(E)       │
           │  • Integrate:  n_i = ∫ n_i(E) dE                │
           └───────────┬─────────────────────────────────────┘
                       │
           ┌───────────▼───────────────────────────────┐
           │  Poisson equation (solve_poisson_1d)       │
           │  ρ = −(n_i − n0)                          │
           │  ∇(ε∇φ) = −ρ  with BCs φ_L, φ_R         │
           └───────────┬───────────────────────────────┘
                       │
           ┌───────────▼──────────────────────────────┐
           │  Linear mixing:  φ ← α φ_new + (1−α) φ  │
           │  Convergence check:  rel_err(φ) < tol    │
           └───────────┬──────────────────────────────┘
                       │
           err < tol ──┘  or  max_iter reached
                       │
           ┌───────────▼──────────────────────────────┐
           │  Return: φ, n_i, T(E), I_est             │
           └──────────────────────────────────────────┘

References
----------
- R. Lake & S. Datta, PRB 45, 6670 (1992)  — original NEGF-Poisson formulation
- S. Datta, "Quantum Transport: Atom to Transistor", Ch. 9
"""

import numpy as np
from .utils import fermi, trapz, linear_mixing, rel_err
from .solvers.greens import retarded_green, lesser_green, transmission
from .solvers.wbl import self_energy_wbl, gamma_from_sigma
from .solvers.poisson1d import solve_poisson_1d


class SCFRunner1D:
    """
    Self-consistent NEGF-Poisson solver for a 1D tight-binding device.

    The runner owns all physics parameters (contacts, bias, temperature)
    and exposes two methods:
      * energy_integrals(H) — one NEGF pass at fixed H
      * run(...)            — full SCF loop until convergence

    Parameters
    ----------
    model   : object with method add_potential(phi) → (N×N) ndarray
              (e.g. Chain1D)
    N       : number of device sites
    E_grid  : 1D array of energy points for numerical integration (eV)
    muL/muR : chemical potentials of left/right leads (eV);  bias V = muL − muR
    T       : temperature (K)
    gammaL/R: WBL broadening parameters for left/right contacts (eV)
    tdep    : (unused) reserved for time-dependent extension
    """

    def __init__(self, model, N: int, E_grid: np.ndarray,
                 muL: float, muR: float, T: float,
                 gammaL: float, gammaR: float,
                 tdep=None):
        self.model  = model
        self.N      = N
        self.E      = E_grid
        self.muL    = muL
        self.muR    = muR
        self.T      = T
        self.gammaL = gammaL
        self.gammaR = gammaR
        self.dx     = 1.0              # lattice spacing (dimensionless)
        self.eps_r  = np.ones(N)       # uniform permittivity (ε = 1 everywhere)
        self.n0     = np.zeros(N)      # charge-neutral background density

    # ── NEGF energy integration ───────────────────────────────────────────

    def energy_integrals(self, H: np.ndarray):
        """
        Perform one NEGF pass for a fixed Hamiltonian H(φ).

        For each energy point E in self.E:
          1. Build WBL self-energies  Σ_L, Σ_R  and broadening  Γ_L, Γ_R
          2. Compute retarded Green's function  G^r(E)
          3. Evaluate Fermi occupations  f_L(E), f_R(E)
          4. Compute lesser GF  G^<(E) = G^r [Γ_L f_L + Γ_R f_R] (G^r)†
          5. Extract local density per energy:  n_i(E) = −Im G^<_{ii}(E) / π
          6. Compute transmission T(E) = Tr[Γ_L G^r Γ_R (G^r)†]

        Then integrate:
          n_i = ∫ n_i(E) dE       (electron density per site)
          I   = ∫ (f_L − f_R) T(E) dE  (current estimate, Landauer formula)

        Parameters
        ----------
        H : (N×N) ndarray — current Hamiltonian (includes self-consistent φ)

        Returns
        -------
        n_i   : (N,) float array — charge density per site
        T_E   : (nE,) float array — transmission vs. energy
        I_est : float — current estimate (dimensionless / arb. units)
        """
        N = self.N

        # Build WBL self-energies (energy-independent in WBL)
        SigmaL = self_energy_wbl(self.gammaL, N, 'left')
        SigmaR = self_energy_wbl(self.gammaR, N, 'right')

        # Broadening matrices Γ = i(Σ − Σ†)
        GammaL = gamma_from_sigma(SigmaL)
        GammaR = gamma_from_sigma(SigmaR)

        # Accumulators: density-per-energy and transmission-per-energy
        n_i_E = np.zeros((len(self.E), N), dtype=float)
        T_E   = np.zeros(len(self.E), dtype=float)

        # ── Energy loop ───────────────────────────────────────────────────
        for k, E in enumerate(self.E):
            # Step 1: retarded Green's function G^r(E)
            Gr   = retarded_green(E, H, SigmaL, SigmaR)

            # Step 2: Fermi occupations at this energy
            fL   = fermi(E, self.muL, self.T)
            fR   = fermi(E, self.muR, self.T)

            # Step 3: lesser Green's function G^< (electron density matrix)
            Gless = lesser_green(Gr, GammaL, GammaR, fL, fR)

            # Step 4: local density per energy  n_i(E) = −Im G^<_{ii} / π
            # The factor 1/π comes from the definition of the spectral function
            n_i_E[k, :] = -np.imag(np.diag(Gless)) / np.pi

            # Step 5: transmission (Fisher-Lee formula)
            T_E[k] = transmission(Gr, GammaL, GammaR)

        # ── Energy integration ────────────────────────────────────────────
        # Charge density: n_i = ∫ n_i(E) dE  (trapezoidal rule over E_grid)
        n_i = np.trapz(n_i_E, self.E, axis=0)

        # Current (Landauer): I = ∫ [f_L(E) − f_R(E)] T(E) dE
        # This is proportional to (2e/h) × (above integral) in proper units.
        fL_arr = fermi(self.E, self.muL, self.T)
        fR_arr = fermi(self.E, self.muR, self.T)
        I_est  = np.trapz((fL_arr - fR_arr) * T_E, self.E)

        return n_i, T_E, I_est

    # ── SCF loop ──────────────────────────────────────────────────────────

    def run(self, maxit: int = 100, alpha: float = 0.2, tol: float = 1e-5,
            phi_left: float = 0.5, phi_right: float = -0.5) -> dict:
        """
        Run the NEGF-Poisson self-consistent field loop.

        Algorithm
        ---------
        1. Initialise φ as a linear ramp from phi_left to phi_right.
        2. At each iteration:
           a. Build H(φ) = H₀ + diag(φ)
           b. Run NEGF to get n_i, T(E), I_est
           c. Compute charge excess  ρ = −(n_i − n0)
           d. Solve Poisson: φ_new = solve_poisson_1d(ρ, ε, Δx, BCs)
           e. Mix:  φ ← α φ_new + (1−α) φ  (linear damping)
           f. Check convergence:  rel_err(φ_mixed, φ_old) < tol
        3. Return results dict.

        Parameters
        ----------
        maxit     : maximum number of SCF iterations
        alpha     : mixing parameter (0 < α ≤ 1).  Smaller → more stable but
                    slower convergence.  Typical: 0.2–0.4.
        tol       : convergence threshold for relative change in φ
        phi_left  : Dirichlet BC for Poisson (left boundary potential, eV)
        phi_right : Dirichlet BC for Poisson (right boundary potential, eV)

        Returns
        -------
        dict with keys:
          'phi'       : (N,) converged electrostatic potential (eV)
          'n'         : (N,) electron density per site
          'T_E'       : (nE,) transmission vs. energy
          'I_est'     : float — current estimate
          'iters'     : number of iterations performed
          'converged' : bool — True if tolerance was reached
        """
        N   = self.N
        phi = np.linspace(phi_left, phi_right, N)   # linear initial guess

        for it in range(1, maxit + 1):

            # ── Step a: update Hamiltonian with current potential ─────────
            H = self.model.add_potential(phi)

            # ── Step b: NEGF pass ─────────────────────────────────────────
            n_i, T_E, I_est = self.energy_integrals(H)

            # ── Step c: charge density (excess relative to neutral) ───────
            # ρ = −(n_i − n0): if more electrons than neutral → negative ρ
            rho = -(n_i - self.n0)

            # ── Step d: Poisson solve ─────────────────────────────────────
            phi_new = solve_poisson_1d(rho, self.eps_r, self.dx,
                                       phi_left, phi_right)

            # ── Step e: linear mixing ─────────────────────────────────────
            phi_mixed = linear_mixing(phi_new, phi, alpha)

            # ── Step f: convergence check ─────────────────────────────────
            err = rel_err(phi_mixed, phi)
            phi = phi_mixed

            if err < tol:
                return {
                    'phi'      : phi,
                    'n'        : n_i,
                    'T_E'      : T_E,
                    'I_est'    : I_est,
                    'iters'    : it,
                    'converged': True,
                }

        # Maximum iterations reached without convergence
        return {
            'phi'      : phi,
            'n'        : n_i,
            'T_E'      : T_E,
            'I_est'    : I_est,
            'iters'    : maxit,
            'converged': False,
        }
