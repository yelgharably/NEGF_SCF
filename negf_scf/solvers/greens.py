"""
negf_scf.solvers.greens — Core NEGF Green's Function Routines
==============================================================

Implements the three fundamental objects in NEGF transport theory:

  G^r(E) — Retarded Green's function
            Describes the propagation (coherent scattering) of electrons
            across the device at energy E.

  G^<(E) — Lesser Green's function
            The off-equilibrium density matrix.
            Its diagonal gives the local electron density n(x, E).

  T(E)   — Transmission coefficient (Fisher-Lee formula)
            Probability that an electron injected from the left lead
            at energy E exits through the right lead.

References
----------
- S. Datta, "Electronic Transport in Mesoscopic Systems", Cambridge (1995)
- Y. Meir & N. S. Wingreen, PRL 68, 2512 (1992) — current formula
"""

import numpy as np


def retarded_green(E: float,
                   H: np.ndarray,
                   SigmaL: np.ndarray,
                   SigmaR: np.ndarray,
                   eta: float = 1e-6) -> np.ndarray:
    """
    Retarded Green's function  G^r(E) = [(E + iη)I − H − Σ_L − Σ_R]^{-1}.

    Physical meaning
    ----------------
    G^r(E) encodes how an electron with energy E propagates through the
    device region while coupled to the leads via Σ_L and Σ_R.

    The small imaginary shift +iη ensures the matrix is invertible and
    selects the *retarded* (causal) solution — poles lie just below the
    real axis, corresponding to decaying response after a perturbation.

    Parameters
    ----------
    E      : energy (eV)
    H      : (N×N) device Hamiltonian, including any applied potential
    SigmaL : (N×N) left-lead self-energy matrix
    SigmaR : (N×N) right-lead self-energy matrix
    eta    : positive infinitesimal for retarded boundary condition (eV)

    Returns
    -------
    Gr : (N×N) complex ndarray — retarded Green's function
    """
    N = H.shape[0]
    I = np.eye(N, dtype=complex)

    # System matrix A = (E + iη)·I − H − Σ_L − Σ_R
    # Im(Σ_{L/R}) < 0 from WBL, so combined with +iη the matrix is always
    # non-singular for E on the real axis.
    A = (E + 1j * eta) * I - H - SigmaL - SigmaR

    return np.linalg.inv(A)


def lesser_green(Gr: np.ndarray,
                 GammaL: np.ndarray,
                 GammaR: np.ndarray,
                 fL: float,
                 fR: float) -> np.ndarray:
    """
    Lesser Green's function  G^<(E) = G^r [Γ_L f_L + Γ_R f_R] (G^r)†.

    Physical meaning
    ----------------
    G^< is the electron density matrix (occupied states).
    Its diagonal elements give the local electron density per unit energy:
        n(x, E) = −(1/π) Im G^<_{xx}(E)

    The formula has a simple interpretation:
      - Γ_L f_L : electrons injected from the left lead (occupied up to μ_L)
      - Γ_R f_R : electrons injected from the right lead (occupied up to μ_R)
    These two contributions propagate through the device via G^r and (G^r)†.

    At equilibrium (f_L = f_R = f), G^< reduces to the fluctuation-dissipation
    result: G^< = f(G^r − G^a) = −2i f · Im G^r.

    Parameters
    ----------
    Gr     : (N×N) retarded Green's function from retarded_green()
    GammaL : (N×N) left broadening matrix  Γ_L = i(Σ_L − Σ_L†)
    GammaR : (N×N) right broadening matrix Γ_R = i(Σ_R − Σ_R†)
    fL, fR : Fermi-Dirac occupations at energy E for left/right leads

    Returns
    -------
    Gless : (N×N) complex ndarray — lesser Green's function
    """
    # Gr† = hermitian conjugate of retarded GF (advanced Green's function G^a = (G^r)†)
    Gr_dag = Gr.conj().T

    # In-scattering function: Σ^< = Γ_L f_L + Γ_R f_R  (Keldysh equation)
    # This represents the "source" of electrons from both contacts.
    in_scatter = GammaL * fL + GammaR * fR

    return Gr @ in_scatter @ Gr_dag


def transmission(Gr: np.ndarray,
                 GammaL: np.ndarray,
                 GammaR: np.ndarray) -> float:
    """
    Transmission coefficient via the Fisher-Lee (Caroli) formula.

    T(E) = Tr[Γ_L · G^r · Γ_R · (G^r)†]

    Physical meaning
    ----------------
    T(E) is the probability that an electron injected from the left lead
    at energy E exits through the right lead. It counts the total number
    of propagating channels (modes) that transmit completely.

    T = 0 : perfect reflection (e.g., in a band gap)
    T = 1 : one fully open channel (e.g., 1D clean chain at E inside band)
    T = N : N fully open channels (for a multimode conductor)

    The Landauer conductance is then G = G₀ · T(E_F) where G₀ = 2e²/h.

    Parameters
    ----------
    Gr     : (N×N) retarded Green's function
    GammaL : (N×N) left broadening matrix
    GammaR : (N×N) right broadening matrix

    Returns
    -------
    T : float — transmission coefficient (non-negative)
    """
    # T = Tr[Γ_L G^r Γ_R (G^r)†]
    # The trace ensures T is real. The cyclic property Tr[ABCD] = Tr[BCDA]
    # makes T independent of which contact is "left" or "right".
    Gr_dag = Gr.conj().T
    T_complex = np.trace(GammaL @ Gr @ GammaR @ Gr_dag)

    return float(np.real(T_complex))   # Im part is numerically zero
