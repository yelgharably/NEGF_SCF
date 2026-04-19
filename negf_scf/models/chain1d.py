"""
negf_scf.models.chain1d — Minimal 1D Tight-Binding Chain Model
===============================================================

Provides the simplest possible device Hamiltonian: a uniform 1D chain of
N atomic sites with nearest-neighbour hopping −t and equal on-site energies ε₀.

This model is the standard benchmark for NEGF transport codes because:
  * The band structure is analytic: E(k) = ε₀ − 2t cos(ka)
  * Bandwidth = 4t,  band centre at ε₀
  * The transmission T(E) = 1 inside the band (perfectly transmitting 1D wire)
  * It couples naturally to WBL leads at sites 0 and N-1

Tight-binding Hamiltonian (N×N tridiagonal)
--------------------------------------------
         ┌ ε₀  −t          ┐
         │ −t   ε₀  −t     │
    H₀ = │      −t   ε₀  … │
         │           ⋱   −t│
         └              −t ε₀┘

When a self-consistent electrostatic potential φ_i is computed by the Poisson
solver, it is added to the diagonal:

    H(φ) = H₀ + diag(φ)

This is the tight-binding equivalent of the real-space Schrödinger equation
under an applied electric field.

Usage
-----
    from negf_scf.models.chain1d import Chain1D

    device = Chain1D(N=50, t=1.0, eps0=0.0)
    H0 = device.h0()               # bare Hamiltonian (complex 50×50)
    H  = device.add_potential(phi) # Hamiltonian with potential φ added
"""

import numpy as np


class Chain1D:
    """
    1D tight-binding chain used as the canonical test device in NEGF-SCF.

    Parameters
    ----------
    N    : number of lattice sites (device length)
    t    : nearest-neighbour hopping integral (eV).  Typically t = 1 eV
           (sets the energy unit).  Bandwidth = 4t.
    eps0 : uniform on-site energy (eV).  Sets the band centre.  Usually 0.
    """

    def __init__(self, N: int = 50, t: float = 1.0, eps0: float = 0.0):
        self.N    = N
        self.t    = t
        self.eps0 = eps0

    def h0(self) -> np.ndarray:
        """
        Build the bare (unperturbed) Hamiltonian H₀.

        The Hamiltonian is tridiagonal:
          * diagonal:          ε₀  (on-site energy, same on all sites)
          * super/sub-diagonal: −t  (hopping to left/right neighbour)

        Returns
        -------
        H : (N×N) complex ndarray — bare tight-binding Hamiltonian
        """
        N, t, eps0 = self.N, self.t, self.eps0

        H = np.zeros((N, N), dtype=complex)

        # On-site energies: H[i, i] = ε₀ for all i
        np.fill_diagonal(H, eps0)

        # Hopping terms: H[i, i+1] = H[i+1, i] = −t
        # np.diag(v, k) places v on the k-th diagonal (k=1 → superdiagonal)
        off = -t * np.ones(N - 1, dtype=complex)
        H += np.diag(off, 1) + np.diag(off, -1)

        return H

    def add_potential(self, phi: np.ndarray) -> np.ndarray:
        """
        Return the Hamiltonian with an electrostatic potential applied.

        H(φ) = H₀ + diag(φ)

        Physical interpretation: φ_i is the electrostatic potential energy
        (in eV, with e = +1) at site i.  Adding it to the diagonal shifts
        the on-site energies, modelling a gate voltage or a self-consistent
        Hartree potential from the Poisson equation.

        Parameters
        ----------
        phi : (N,) array — electrostatic potential on each site (eV)

        Returns
        -------
        H : (N×N) complex ndarray — Hamiltonian including the potential
        """
        H = self.h0().copy()

        # Add φ_i to the diagonal of H (equivalent to H += e·φ with e = 1)
        H += np.diag(phi.astype(complex))

        return H
