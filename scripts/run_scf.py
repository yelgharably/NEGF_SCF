#!/usr/bin/env python3
"""
scripts/run_scf.py — Basic NEGF-Poisson SCF Demo (Pure Python)
===============================================================

Runs a self-consistent NEGF-Poisson calculation on a 50-site tight-binding
chain under 1 V bias at room temperature.

Physics summary
---------------
Device:   1D chain, N = 50 sites, hopping t = 1 eV (bandwidth 4 eV)
Bias:     V = 1 V  →  μ_L = +0.5 eV,  μ_R = −0.5 eV
Contacts: WBL with γ = 0.5 eV (moderately coupled)
Temperature: 300 K

The SCF loop converges the self-consistent potential φ(x) that satisfies
both the NEGF charge equation and the 1D Poisson equation simultaneously.

Output
------
  * Prints convergence info and current estimate
  * Saves  scf_output_chain1d.npz  with arrays: phi, n, T_E, E

Usage
-----
    python scripts/run_scf.py
    # or, if installed:
    cd negf-scf && python -m scripts.run_scf
"""

import numpy as np
from negf_scf.models.chain1d import Chain1D
from negf_scf.scf import SCFRunner1D


def main():
    # ── Device ────────────────────────────────────────────────────────────
    N     = 50          # number of lattice sites
    t     = 1.0         # hopping (eV); sets bandwidth = 4t = 4 eV
    model = Chain1D(N=N, t=t, eps0=0.0)

    # ── Energy grid ───────────────────────────────────────────────────────
    # Cover the full bandwidth ±3 eV with fine resolution.
    # nE = 1201 gives ~5 meV spacing — sufficient for 300 K calculations.
    E_min, E_max, nE = -3.0, 3.0, 1201
    E = np.linspace(E_min, E_max, nE)

    # ── Bias and temperature ──────────────────────────────────────────────
    V   = 1.0           # applied bias voltage (V)
    muL =  0.5 * V      # left contact chemical potential (eV)
    muR = -0.5 * V      # right contact chemical potential (eV)
    T   = 300.0         # temperature (K)

    # ── WBL coupling strengths ────────────────────────────────────────────
    # γ ≈ 0.5t: moderately coupled contacts.  Smaller γ → sharper resonances.
    gammaL, gammaR = 0.5, 0.5

    # ── Build and run SCF ─────────────────────────────────────────────────
    runner = SCFRunner1D(model, N, E, muL, muR, T, gammaL, gammaR)

    out = runner.run(
        maxit     = 200,    # max iterations (usually converges in ~20–50)
        alpha     = 0.3,    # mixing: 30 % new, 70 % old
        tol       = 1e-5,   # convergence: relative change in φ < 10⁻⁵
        phi_left  = muL,    # left BC: set equal to left chemical potential
        phi_right = muR,    # right BC: set equal to right chemical potential
    )

    # ── Report ────────────────────────────────────────────────────────────
    print(f"Converged : {out['converged']} (in {out['iters']} iterations)")
    print(f"Current   : {out['I_est']:.6f}  (arb. units, ∝ 2e/h)")

    # ── Save output arrays ────────────────────────────────────────────────
    out_file = 'scf_output_chain1d.npz'
    np.savez(out_file,
             phi = out['phi'],   # self-consistent potential φ_i (eV)
             n   = out['n'],     # electron density per site
             T_E = out['T_E'],   # transmission T(E)
             E   = E)            # energy grid used
    print(f"Results saved to {out_file}")
    print("  Arrays: phi (potential), n (density), T_E (transmission), E (grid)")


if __name__ == "__main__":
    main()
