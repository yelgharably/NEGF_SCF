"""
negf_scf.solvers — Physics Solver Sub-Package
==============================================

Provides the three core numerical solvers used in the NEGF-Poisson SCF loop:

  greens    — Retarded and lesser Green's functions, Fisher-Lee transmission
  wbl       — Wide-Band Limit self-energy and broadening matrices
  poisson1d — 1D Poisson equation solver (finite differences, Dirichlet BCs)
"""

from .greens import retarded_green, lesser_green, transmission
from .wbl import self_energy_wbl, gamma_from_sigma
from .poisson1d import solve_poisson_1d

__all__ = [
    "retarded_green",
    "lesser_green",
    "transmission",
    "self_energy_wbl",
    "gamma_from_sigma",
    "solve_poisson_1d",
]
