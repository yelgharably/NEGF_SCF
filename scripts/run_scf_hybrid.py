#!/usr/bin/env python3
"""
scripts/run_scf_hybrid.py — NEGF-Poisson SCF with C++ Acceleration
====================================================================

Enhanced version of run_scf.py that uses the hybrid SCF runner.
Attempts to use the C++ backend (Eigen + OpenMP) for the energy integration
loop and falls back to pure Python if the extension is not compiled.

When to use this script
-----------------------
  * For large systems (N > 50) or dense energy grids (nE > 2000)
  * For benchmarking Python vs C++ performance
  * As a template for production calculations

Building the C++ extension (optional but recommended)
------------------------------------------------------
    cd cpp_extension
    pip install pybind11
    python setup.py build_ext --inplace

Expected speedup (after building C++):
  N=50,  nE=1201 : ~5–10×
  N=100, nE=2401 : ~10–20×
  N=200+          : ~20–50× (with OpenMP parallelism)

Output
------
  * Console output with iteration progress and physical analysis
  * scf_output_hybrid.npz — all arrays plus metadata for reproducibility

Usage
-----
    python scripts/run_scf_hybrid.py
"""

import numpy as np
import time
import sys
import os

# Allow running from the repo root without installing the package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from negf_scf.models.chain1d import Chain1D

# Try the hybrid runner first; fall back to the pure-Python one if unavailable
try:
    from negf_scf.scf_hybrid import SCFRunnerHybrid as SCFRunner
    HYBRID_AVAILABLE = True
except ImportError:
    from negf_scf.scf import SCFRunner1D as SCFRunner
    HYBRID_AVAILABLE = False
    print("Warning: hybrid module not found — using pure-Python SCFRunner1D")


def main():
    # ── System parameters ─────────────────────────────────────────────────
    N     = 50           # device size (sites)
    t     = 1.0          # hopping integral (eV)
    model = Chain1D(N=N, t=t, eps0=0.0)

    # Energy grid: ±3 eV covers the full tight-binding band (bandwidth = 4t)
    E_min, E_max, nE = -3.0, 3.0, 1201
    E = np.linspace(E_min, E_max, nE)

    # Transport parameters
    V   = 1.0            # applied bias (V)
    muL =  0.5 * V       # left chemical potential (eV)
    muR = -0.5 * V       # right chemical potential (eV)
    T   = 300.0          # temperature (K)

    # WBL contact coupling (eV)
    gammaL, gammaR = 0.5, 0.5

    # ── Print header ──────────────────────────────────────────────────────
    print("NEGF-Poisson Self-Consistent Transport Calculation")
    print("=" * 55)
    print(f"System size (N):        {N}")
    print(f"Energy grid points:     {nE}")
    print(f"Applied bias (V):       {V}")
    print(f"Temperature (K):        {T}")
    print(f"Lead couplings:         γL={gammaL}, γR={gammaR}")

    # ── Construct SCF runner ──────────────────────────────────────────────
    if HYBRID_AVAILABLE:
        # Try C++ first; SCFRunnerHybrid will warn and fall back if unavailable
        runner = SCFRunner(model, N, E, muL, muR, T, gammaL, gammaR,
                           use_cpp=True)
    else:
        runner = SCFRunner(model, N, E, muL, muR, T, gammaL, gammaR)

    print(f"Backend:                {'C++ (if available)' if HYBRID_AVAILABLE else 'Python'}")
    print("-" * 55)

    # ── Run SCF ───────────────────────────────────────────────────────────
    start = time.time()
    result = runner.run(
        maxit     = 200,     # generous iteration budget
        alpha     = 0.3,     # 30 % mixing — balances speed and stability
        tol       = 1e-5,    # converge to 10⁻⁵ relative change in φ
        phi_left  = muL,     # left BC = left chemical potential
        phi_right = muR,     # right BC = right chemical potential
        verbose   = True,    # print iteration log
    )
    elapsed = time.time() - start

    # ── Results summary ───────────────────────────────────────────────────
    print("\nResults:")
    print("-" * 55)
    print(f"Converged:              {result['converged']}")
    print(f"Iterations:             {result['iters']}")
    print(f"Calculation time:       {elapsed:.3f} s")
    print(f"Backend used:           {result.get('backend', 'Python')}")
    print(f"Final current (arb.):   {result['I_est']:.6f}")
    print(f"Total charge:           {np.sum(result['n']):.6f}")
    print(f"Potential range:        [{np.min(result['phi']):.4f}, "
          f"{np.max(result['phi']):.4f}]")

    # ── Save detailed output ──────────────────────────────────────────────
    out_file = 'scf_output_hybrid.npz'
    np.savez(out_file,
             phi            = result['phi'],
             n              = result['n'],
             T_E            = result['T_E'],
             E              = E,
             I_est          = result['I_est'],
             converged      = result['converged'],
             iters          = result['iters'],
             backend        = result.get('backend', 'Python'),
             calculation_time = elapsed,
             # Store parameters for reproducibility
             N=N, V=V, T=T, gammaL=gammaL, gammaR=gammaR,
             nE=nE, E_min=E_min, E_max=E_max)
    print(f"\nDetailed results saved to {out_file}")

    # ── Quick physical analysis ───────────────────────────────────────────
    print("\nPhysical Analysis:")
    print("-" * 55)
    peak_idx = np.argmax(result['T_E'])
    print(f"Peak transmission at:   E = {E[peak_idx]:.3f} eV")
    print(f"Peak transmission:      T = {result['T_E'][peak_idx]:.6f}")

    # For a 1D chain with 1 electron per site, the neutral background is
    # n0 = 1, so charge conservation means Σ(n_i − 1) ≈ 0.
    excess_charge = np.sum(result['n']) - N
    print(f"Charge conservation:    Δn = {excess_charge:.6f}  (≈ 0 if neutral)")

    if not result['converged']:
        print("\nWarning: SCF did not converge.  Suggestions:")
        print("  • Reduce alpha (e.g. 0.1) for stronger damping")
        print("  • Increase maxit (e.g. 500)")
        print("  • Reduce tol (e.g. 1e-4) for a looser criterion")


if __name__ == "__main__":
    main()
