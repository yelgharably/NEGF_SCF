# C++ Acceleration for NEGF-Poisson Solver

This directory contains an optional C++ extension that accelerates the
energy-integration inner loop of the NEGF-Poisson calculation.

The Python package works without this extension — if it is not compiled,
`SCFRunnerHybrid` automatically falls back to the pure-Python backend.

## What is accelerated

The bottleneck in the SCF loop is the energy integration in
`SCFRunner1D.energy_integrals()`:

```
for E in E_grid:             # 1000+ points
    G^r(E) = inv(A(E))       # O(N³) matrix inversion
    G^<(E) = ...             # O(N²) matrix products
    T(E) = Tr[...]           # O(N²) trace
```

The C++ extension (`negf_solver.cpp`) implements the same algorithm with:
- **Eigen** dense linear algebra (faster for N = 50–200 than NumPy)
- **OpenMP** parallel `for` loop over energies (scales with CPU cores)
- ~5–50× speedup depending on system size and number of cores

## Prerequisites

1. **Python packages**:
   ```bash
   pip install pybind11 numpy
   ```

2. **C++ compiler**:
   - Linux: GCC 7+ or Clang 6+
   - macOS: Xcode command line tools (`xcode-select --install`)
   - Windows: Visual Studio 2019+ Build Tools

3. **Eigen library** (header-only C++ linear algebra):
   ```bash
   # Ubuntu / Debian
   sudo apt install libeigen3-dev

   # macOS (Homebrew)
   brew install eigen

   # Conda
   conda install -c conda-forge eigen
   ```

4. **OpenMP** (optional, for parallel energy loop):
   - Usually bundled with GCC/Clang
   - macOS: `brew install libomp`

## Building

```bash
cd cpp_extension
python setup.py build_ext --inplace
```

Or with CMake:

```bash
cd cpp_extension
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
make -j4
```

## Testing the installation

```python
try:
    from negf_cpp import NEGFSolver
    print("C++ extension successfully installed!")
except ImportError as e:
    print(f"Not installed: {e}")
```

## Expected speedup

| System size | Energy points | Speedup |
|-------------|--------------|---------|
| N = 50      | nE = 1201    | ~5–10×  |
| N = 100     | nE = 2401    | ~10–20× |
| N = 200+    | nE = 4801    | ~20–50× |

## Fallback behaviour

`SCFRunnerHybrid` (and the `run_scf_hybrid.py` script) detect the
extension at import time.  If unavailable, they silently use the Python
backend — no code changes needed.
