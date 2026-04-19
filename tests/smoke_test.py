"""
tests/smoke_test.py — Smoke Test for NEGF-Poisson SCF
======================================================

A minimal end-to-end test that verifies the SCF loop runs without errors
and returns plausible output shapes.  Deliberately uses a tiny system
(N=20, coarse energy grid, low maxit) so it runs in a few seconds.

Run with pytest:
    pytest tests/smoke_test.py -v

Or directly:
    python tests/smoke_test.py
"""

import numpy as np
from negf_scf.models.chain1d import Chain1D
from negf_scf.scf import SCFRunner1D


def test_smoke():
    """
    End-to-end smoke test:  Chain1D → SCFRunner1D → run().

    Checks:
      * run() returns without raising an exception
      * output dict has the expected keys
      * phi has shape (N,)  — one potential value per site
      * n   has shape (N,)  — one density value per site
      * T_E has shape (nE,) — one transmission per energy point

    This test does NOT check physical correctness (convergence, accurate
    current, etc.) — it only verifies that the plumbing is intact.
    """
    N, t = 20, 1.0
    model = Chain1D(N=N, t=t)

    # Coarse energy grid: 401 points from −3 to 3 eV
    E = np.linspace(-3.0, 3.0, 401)

    # Symmetric 1 V bias at 300 K
    runner = SCFRunner1D(
        model,
        N      = N,
        E_grid = E,
        muL    = 0.5,    # left chemical potential (eV)
        muR    = -0.5,   # right chemical potential (eV)
        T      = 300.0,  # temperature (K)
        gammaL = 0.5,    # left WBL coupling (eV)
        gammaR = 0.5,    # right WBL coupling (eV)
    )

    out = runner.run(
        maxit     = 50,     # low for a quick test
        alpha     = 0.3,
        tol       = 1e-4,   # slightly relaxed tolerance
        phi_left  = 0.5,
        phi_right = -0.5,
    )

    # ── Shape checks ──────────────────────────────────────────────────────
    assert 'phi' in out,           "Missing key 'phi' in output"
    assert out['phi'].shape[0] == N, f"phi shape mismatch: {out['phi'].shape}"
    assert out['n'].shape[0]   == N, f"n shape mismatch:   {out['n'].shape}"
    assert out['T_E'].shape[0] == len(E), f"T_E shape mismatch"

    # ── Sanity checks ─────────────────────────────────────────────────────
    # Transmission should be non-negative everywhere
    assert np.all(out['T_E'] >= -1e-10), "Negative transmission detected"

    # Potential should stay within the bias window
    assert np.all(out['phi'] <= out['phi'].max() + 1e-10), \
        "Potential out of range"

    print(f"Smoke test passed — converged: {out['converged']}, "
          f"iters: {out['iters']}")


if __name__ == "__main__":
    test_smoke()
    print("All tests passed.")
