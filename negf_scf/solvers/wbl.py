"""
negf_scf.solvers.wbl — Wide-Band Limit (WBL) Lead Self-Energies
================================================================

In a full NEGF calculation the lead self-energy Σ_{L/R}(E) is energy-dependent
and requires either a Sancho-Rubio surface Green's function or an analytic
formula.  The *Wide-Band Limit* replaces that full expression with a constant:

    Σ_contact = −iγ/2 · |contact_site><contact_site|

i.e. a purely imaginary, energy-independent broadening localised on the
boundary site of the device.

Physical motivation
-------------------
For a metallic lead with a wide, featureless band (bandwidth >> device energy
scale), the real part of Σ(E) (the "level shift") varies slowly and can be
absorbed into the Hamiltonian, while Im Σ(E) ≈ const = −γ/2.

γ sets the coupling strength between device and lead (eV):
  * γ → 0   : tunnel (weakly coupled) limit — sharp resonances
  * γ ≥ t   : strongly coupled (overdamped) — broad, diffuse states

The broadening matrix Γ = i(Σ − Σ†) appears in the current formula and in
the Fisher-Lee transmission.  For WBL it reduces to a single non-zero element
  Γ[contact_site, contact_site] = γ

References
----------
- S. Datta, "Electronic Transport in Mesoscopic Systems", Ch. 3
- M. Brandbyge et al., PRB 65, 165401 (2002)
"""

import numpy as np


def self_energy_wbl(gamma: float, N: int, contact: str = 'left') -> np.ndarray:
    """
    Wide-Band Limit self-energy matrix for one contact.

    In the WBL the lead only affects the boundary site of the device:
        Σ_L[0, 0]       = −iγ/2   (left contact, site 0)
        Σ_R[N-1, N-1]   = −iγ/2   (right contact, site N-1)
    All other elements are zero.

    The negative imaginary part Im Σ = −γ/2 < 0 is physically correct:
    it gives a finite lifetime τ = ℏ/γ to electrons near the contact, which
    is equivalent to saying the contact acts as a perfectly absorbing reservoir.

    Parameters
    ----------
    gamma   : coupling strength / broadening parameter (eV).  γ > 0.
    N       : number of sites in the device (sets matrix size N×N)
    contact : 'left'  → non-zero element at (0, 0)
              'right' → non-zero element at (N-1, N-1)

    Returns
    -------
    Sigma : (N×N) complex ndarray — WBL self-energy matrix
    """
    Sigma = np.zeros((N, N), dtype=complex)

    # Choose boundary site: 0 for left lead, N-1 for right lead
    idx = 0 if contact == 'left' else N - 1

    # Σ = −iγ/2 : purely imaginary, negative → adds a loss term to the device
    Sigma[idx, idx] = -1j * gamma / 2.0

    return Sigma


def gamma_from_sigma(Sigma: np.ndarray) -> np.ndarray:
    """
    Compute the broadening matrix Γ from a self-energy Σ.

    Definition:  Γ = i (Σ − Σ†)

    Physical meaning
    ----------------
    Γ is the spectral weight injected (or absorbed) by the contact.
    For WBL it is a diagonal matrix with a single non-zero element
        Γ[idx, idx] = γ
    which is real and positive.

    Γ appears directly in:
      * Fisher-Lee transmission:  T = Tr[Γ_L G^r Γ_R (G^r)†]
      * Keldysh in-scattering:    Σ^< = Γ_L f_L + Γ_R f_R

    Parameters
    ----------
    Sigma : (N×N) complex ndarray — self-energy (from self_energy_wbl or
            a full surface-Green's-function calculation)

    Returns
    -------
    Gamma : (N×N) complex ndarray — broadening matrix (Hermitian, ≥ 0)
    """
    # Γ = i(Σ − Σ†):  for WBL Sigma[i,i] = −iγ/2, so
    #   Σ − Σ† = −iγ/2 − iγ/2 = −iγ  →  Γ = i·(−iγ) = γ  ✓
    return 1j * (Sigma - Sigma.conj().T)
