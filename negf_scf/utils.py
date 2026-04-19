"""
negf_scf.utils — Shared Numerical Utilities
============================================

Small collection of helper functions used by the SCF runner and scripts.
All functions are designed to handle both scalar and array inputs.

Physical constants (in eV-based units)
---------------------------------------
kB_eV    : Boltzmann constant  (8.617 × 10⁻⁵ eV/K)
e_charge : electron charge — set to 1 in tight-binding units (common trick
           that absorbs e into the potential φ so H += φ rather than H += eφ)
hbar     : reduced Planck constant in eV·s (useful for lifetime ℏ/Γ)
"""

import numpy as np

# ── Physical constants ──────────────────────────────────────────────────────
kB_eV    = 8.617333262145e-5   # eV / K
e_charge = 1.0                 # dimensionless in tight-binding units
hbar     = 6.582119569e-16     # eV · s


# ── Fermi-Dirac distribution ─────────────────────────────────────────────────

def fermi(E, mu: float, T: float):
    """
    Numerically stable Fermi-Dirac distribution f(E; μ, T).

        f(E) = 1 / [1 + exp((E − μ) / k_B T)]

    Stability notes
    ---------------
    A naive implementation exp(x) / (1 + exp(x)) overflows for x ≫ 1 and
    underflows for x ≪ −1.  We avoid this by splitting on the sign of x:

      x > 0:  f = exp(−x) / (1 + exp(−x))    (exp(−x) is small, safe)
      x ≤ 0:  f = 1 / (1 + exp(x))           (exp(x) is small, safe)

    At T = 0 the function returns the step function θ(μ − E).

    Parameters
    ----------
    E  : energy, scalar or array-like (eV)
    mu : chemical potential (eV)
    T  : temperature (K); T = 0 returns the zero-temperature step function

    Returns
    -------
    f  : same shape as E — Fermi-Dirac occupation ∈ [0, 1]
    """
    if T > 0:
        beta = 1.0 / (kB_eV * T)   # inverse thermal energy (eV⁻¹)
    else:
        # Zero-temperature limit: f = θ(μ − E)
        beta = np.inf

    x = (np.asarray(E, dtype=float) - mu) * beta   # reduced energy

    x_arr = np.atleast_1d(x)
    out   = np.empty_like(x_arr, dtype=float)

    # For x > 0 use the equivalent form that avoids exp overflow
    mask_pos         = x_arr > 0
    out[mask_pos]    = np.exp(-x_arr[mask_pos]) / (1.0 + np.exp(-x_arr[mask_pos]))
    out[~mask_pos]   = 1.0 / (1.0 + np.exp(x_arr[~mask_pos]))

    # Return scalar if scalar was passed
    return out if np.ndim(E) else out[0]


# ── Numerical integration ─────────────────────────────────────────────────────

def trapz(y: np.ndarray, x: np.ndarray) -> float:
    """
    Trapezoidal integration ∫ y(x) dx.

    Thin wrapper around numpy.trapz kept here so that the SCF runner
    only imports from utils (making it easier to swap for a higher-order
    integrator later without touching scf.py).

    Parameters
    ----------
    y, x : 1D arrays of equal length

    Returns
    -------
    integral : float
    """
    return np.trapz(y, x)


# ── SCF mixing ────────────────────────────────────────────────────────────────

def linear_mixing(new: np.ndarray, old: np.ndarray, alpha: float) -> np.ndarray:
    """
    Simple linear (Pulay-0) mixing for the SCF update.

        φ_mixed = α · φ_new + (1 − α) · φ_old

    Role in the SCF loop
    --------------------
    Directly substituting φ_new = φ_Poisson often leads to oscillations
    or divergence.  Linear mixing damps the update: α = 1 is full substitution,
    α → 0 makes updates infinitesimally small.  Typical α ≈ 0.2–0.4.

    For difficult cases (strong charging effects) Pulay/DIIS mixing can
    be used, but linear mixing is usually sufficient for 1D toy models.

    Parameters
    ----------
    new   : (N,) array — newly computed potential φ_Poisson
    old   : (N,) array — previous iteration's potential φ_old
    alpha : mixing parameter ∈ (0, 1]

    Returns
    -------
    mixed : (N,) array — damped update
    """
    return alpha * new + (1.0 - alpha) * old


# ── Convergence metric ────────────────────────────────────────────────────────

def rel_err(a: np.ndarray, b: np.ndarray) -> float:
    """
    Relative L₂ error between two arrays.

        rel_err = ‖a − b‖₂ / max(‖b‖₂, 1e-12)

    Used to test convergence of the potential in the SCF loop:
        err = rel_err(φ_mixed, φ_old) < tol  →  converged

    The floor 1e-12 prevents division by zero when b ≈ 0 (e.g. early
    iterations with a flat initial potential).

    Parameters
    ----------
    a, b : arrays of the same shape

    Returns
    -------
    err : float — relative error (dimensionless)
    """
    num = np.linalg.norm(a - b)
    den = max(np.linalg.norm(b), 1e-12)
    return num / den
