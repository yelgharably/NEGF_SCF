"""
negf_scf.scf_hybrid — NEGF-Poisson SCF with Optional C++ Acceleration
======================================================================

Drop-in replacement for SCFRunner1D that transparently switches to a C++
backend when the negf_cpp extension is available and falls back to pure
Python otherwise.

Design pattern: graceful degradation
--------------------------------------
The module attempts to import the compiled Cython/pybind11 extension at
import time.  If the extension is missing (not compiled, wrong platform,
etc.) the code still works — it just runs more slowly with the pure-Python
NEGF routines from negf_scf.solvers.

    try:
        from negf_cpp import NEGFSolver   ← compiled extension
        CPP_AVAILABLE = True
    except ImportError:
        CPP_AVAILABLE = False             ← silent fallback

The C++ extension (see cpp_extension/negf_solver.cpp) implements the same
algorithm as SCFRunner1D.energy_integrals_python() but with:
  * Eigen-based dense linear algebra (faster for N ~ 50–200)
  * OpenMP-parallel energy loop (scales with CPU cores)
  * ~5–20× speedup for typical NEGF-SCF workloads

Class hierarchy
---------------
  SCFRunnerHybrid   — main class; chooses Python or C++ backend
  SCFRunner1D       — backward-compatibility alias; always uses Python backend
                      so existing scripts need no changes
"""

import numpy as np
from .utils import fermi, trapz, linear_mixing, rel_err
from .solvers.greens import retarded_green, lesser_green, transmission
from .solvers.wbl import self_energy_wbl, gamma_from_sigma
from .solvers.poisson1d import solve_poisson_1d

# ── Attempt to load C++ extension ────────────────────────────────────────────
try:
    from negf_cpp import NEGFSolver
    CPP_AVAILABLE = True
    print("C++ acceleration available — using optimized backend")
except ImportError:
    CPP_AVAILABLE = False
    print("C++ acceleration not available — using Python backend")


class SCFRunnerHybrid:
    """
    NEGF-Poisson SCF runner with optional C++ acceleration.

    The public API (constructor signature and run() return dict) is identical
    to SCFRunner1D, so this class is a drop-in replacement.

    Parameters
    ----------
    model    : device object with add_potential(phi) method
    N        : number of device sites
    E_grid   : energy integration grid (eV)
    muL/muR  : left/right chemical potentials (eV)
    T        : temperature (K)
    gammaL/R : WBL broadening parameters (eV)
    use_cpp  : if True and C++ extension is available, use it; otherwise
               fall back to Python silently
    """

    def __init__(self, model, N: int, E_grid: np.ndarray,
                 muL: float, muR: float, T: float,
                 gammaL: float, gammaR: float,
                 use_cpp: bool = True):
        self.model  = model
        self.N      = N
        self.E      = E_grid
        self.muL    = muL
        self.muR    = muR
        self.T      = T
        self.gammaL = gammaL
        self.gammaR = gammaR
        self.dx     = 1.0
        self.eps_r  = np.ones(N)
        self.n0     = np.zeros(N)

        # Resolve which backend to use at construction time
        self.use_cpp = use_cpp and CPP_AVAILABLE
        if use_cpp and not CPP_AVAILABLE:
            print("Warning: C++ backend requested but not available — "
                  "falling back to Python")

    # ── Python backend (reference implementation) ─────────────────────────

    def energy_integrals_python(self, H: np.ndarray):
        """
        Pure-Python NEGF energy integration (reference implementation).

        Loops over all energy points and computes G^r, G^<, T at each.
        This is the O(N³ × nE) bottleneck of the SCF calculation.

        Parameters / returns: same as energy_integrals().
        """
        N = self.N
        SigmaL = self_energy_wbl(self.gammaL, N, 'left')
        SigmaR = self_energy_wbl(self.gammaR, N, 'right')
        GammaL = gamma_from_sigma(SigmaL)
        GammaR = gamma_from_sigma(SigmaR)

        n_i_E = np.zeros((len(self.E), N), dtype=float)
        T_E   = np.zeros(len(self.E), dtype=float)

        for k, E in enumerate(self.E):
            Gr     = retarded_green(E, H, SigmaL, SigmaR)
            fL     = fermi(E, self.muL, self.T)
            fR     = fermi(E, self.muR, self.T)
            Gless  = lesser_green(Gr, GammaL, GammaR, fL, fR)
            n_i_E[k, :] = -np.imag(np.diag(Gless)) / np.pi
            T_E[k]      = transmission(Gr, GammaL, GammaR)

        n_i    = np.trapz(n_i_E, self.E, axis=0)
        fL_arr = fermi(self.E, self.muL, self.T)
        fR_arr = fermi(self.E, self.muR, self.T)
        I_est  = np.trapz((fL_arr - fR_arr) * T_E, self.E)
        return n_i, T_E, I_est

    # ── C++ backend ───────────────────────────────────────────────────────

    def energy_integrals_cpp(self, H: np.ndarray):
        """
        C++-accelerated NEGF energy integration.

        Delegates the entire energy loop to the compiled NEGFSolver class
        (Eigen + OpenMP).  The C++ code performs the same physics as
        energy_integrals_python() but parallelises over the energy grid.

        Parameters / returns: same as energy_integrals().
        """
        result = NEGFSolver.energy_integrals(
            self.E,
            H.astype(np.complex128),   # ensure correct dtype for Eigen
            self.muL, self.muR, self.T,
            self.gammaL, self.gammaR
        )
        # result is a NEGFSolver.IntegrationResult struct (pybind11 object)
        return result.density, result.transmission_E, result.current_estimate

    # ── Dispatcher ───────────────────────────────────────────────────────

    def energy_integrals(self, H: np.ndarray):
        """
        Dispatch to C++ or Python backend based on self.use_cpp.

        This single method is called by run() so the SCF loop itself is
        backend-agnostic.
        """
        if self.use_cpp:
            return self.energy_integrals_cpp(H)
        else:
            return self.energy_integrals_python(H)

    # ── SCF loop ──────────────────────────────────────────────────────────

    def run(self, maxit: int = 100, alpha: float = 0.2, tol: float = 1e-5,
            phi_left: float = 0.5, phi_right: float = -0.5,
            verbose: bool = False) -> dict:
        """
        Self-consistent NEGF-Poisson loop (see scf.py for full algorithm).

        Parameters
        ----------
        maxit     : maximum SCF iterations
        alpha     : linear mixing parameter (0, 1]
        tol       : convergence threshold on relative change in φ
        phi_left  : left Dirichlet BC (eV)
        phi_right : right Dirichlet BC (eV)
        verbose   : if True, print progress every 10 iterations

        Returns
        -------
        dict with keys: phi, n, T_E, I_est, iters, converged, backend
        """
        N   = self.N
        phi = np.linspace(phi_left, phi_right, N)

        if verbose:
            backend = "C++" if self.use_cpp else "Python"
            print(f"Starting SCF with {backend} backend")

        for it in range(1, maxit + 1):
            H = self.model.add_potential(phi)
            n_i, T_E, I_est = self.energy_integrals(H)

            rho       = -(n_i - self.n0)
            phi_new   = solve_poisson_1d(rho, self.eps_r, self.dx,
                                         phi_left, phi_right)
            phi_mixed = linear_mixing(phi_new, phi, alpha)
            err       = rel_err(phi_mixed, phi)
            phi       = phi_mixed

            if verbose and (it <= 4 or it % 10 == 0):
                print(f"  Iter {it:3d}: err = {err:.2e},  I_est = {I_est:.6f}")

            if err < tol:
                if verbose:
                    print(f"Converged in {it} iterations")
                return {
                    'phi'      : phi,
                    'n'        : n_i,
                    'T_E'      : T_E,
                    'I_est'    : I_est,
                    'iters'    : it,
                    'converged': True,
                    'backend'  : 'C++' if self.use_cpp else 'Python',
                }

        if verbose:
            print(f"Did not converge in {maxit} iterations")
        return {
            'phi'      : phi,
            'n'        : n_i,
            'T_E'      : T_E,
            'I_est'    : I_est,
            'iters'    : maxit,
            'converged': False,
            'backend'  : 'C++' if self.use_cpp else 'Python',
        }


# ── Backward compatibility ────────────────────────────────────────────────────

class SCFRunner1D(SCFRunnerHybrid):
    """
    Backward-compatible alias for SCFRunnerHybrid.

    Always uses the Python backend (use_cpp=False) so existing scripts
    that import SCFRunner1D from scf.py continue to work without changes.

    The extra `tdep` parameter (reserved for time-dependent future work)
    is silently ignored.
    """

    def __init__(self, model, N, E_grid, muL, muR, T, gammaL, gammaR,
                 tdep=None):
        super().__init__(model, N, E_grid, muL, muR, T, gammaL, gammaR,
                         use_cpp=False)
