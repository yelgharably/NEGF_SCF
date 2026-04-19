"""
negf_scf.models — Device Hamiltonian Builders
==============================================

Currently provides:

  Chain1D — minimal 1D tight-binding chain (tridiagonal Hamiltonian)
            Bandwidth = 4t,  sites 0..N-1,  hopping −t,  on-site ε₀

Additional models (graphene ribbon, double quantum dot, etc.) can be
added here without changing the solver or SCF runner layers.
"""

from .chain1d import Chain1D

__all__ = ["Chain1D"]
