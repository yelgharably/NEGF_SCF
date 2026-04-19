#!/usr/bin/env python3
"""
Setup script for NEGF C++ acceleration backend

This compiles a high-performance C++ backend for the computationally
expensive parts of the NEGF-Poisson quantum transport calculation.

Usage:
    python setup.py build_ext --inplace
"""

from setuptools import setup, find_packages
from pybind11.setup_helpers import Pybind11Extension, build_ext
from pybind11 import get_cmake_dir
import pybind11
import numpy as np
import os
import subprocess
import sys

def find_eigen_path():
    """Find Eigen installation path"""
    print("Searching for Eigen installation...")
    
    # Common Eigen locations
    possible_paths = [
        '/usr/include/eigen3',
        '/usr/local/include/eigen3', 
        '/opt/homebrew/include/eigen3',  # macOS Homebrew
    ]
    
    # Try conda environment first
    try:
        conda_prefix = os.environ.get('CONDA_PREFIX', '')
        if conda_prefix:
            conda_eigen = os.path.join(conda_prefix, 'include', 'eigen3')
            possible_paths.insert(0, conda_eigen)
            print(f"Checking conda environment: {conda_prefix}")
    except:
        pass
    
    # Check each path
    for path in possible_paths:
        eigen_core = os.path.join(path, 'Eigen', 'Core')
        if os.path.exists(eigen_core):
            print(f"✅ Found Eigen at: {path}")
            return path
    
    # Try pkg-config as last resort
    try:
        result = subprocess.run(['pkg-config', '--cflags', 'eigen3'], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            # Parse -I/path/to/eigen3 from output
            cflags = result.stdout.strip()
            for flag in cflags.split():
                if flag.startswith('-I'):
                    path = flag[2:]  # Remove -I prefix
                    if os.path.exists(os.path.join(path, 'Eigen', 'Core')):
                        print(f"✅ Found Eigen via pkg-config: {path}")
                        return path
    except:
        pass
    
    print("❌ Could not find Eigen installation!")
    print("\n💡 SOLUTION: Install Eigen in your conda environment:")
    print("  conda activate qse-env")
    print("  conda install -c conda-forge eigen")
    print("  # Then try building again")
    return None

def main():
    eigen_path = find_eigen_path()
    
    if eigen_path is None:
        print("\nEigen not found. Please install it first.")
        sys.exit(1)
    
    # Include directories
    include_dirs = [
        pybind11.get_include(),
        np.get_include(),
        eigen_path,  # Add Eigen path
    ]
    
    print(f"\nUsing include directories:")
    for inc_dir in include_dirs:
        print(f"  - {inc_dir}")
    
    # Define the extension module
    ext_modules = [
        Pybind11Extension(
            "negf_cpp_solver",  # Changed name to match hyb.py import
            ["negf_solver.cpp"],
            include_dirs=include_dirs,
            language='c++',
            cxx_std=17,
            define_macros=[
                ('VERSION_INFO', '"dev"'),
                ('HAVE_EIGEN', '1'),  # Define Eigen availability
            ],
            extra_compile_args=[
                '-O3',           # Optimization
                '-march=native', # Optimize for current CPU
            ],
        ),
    ]

    setup(
        name="negf_cpp",
        ext_modules=ext_modules,
        cmdclass={"build_ext": build_ext},
        zip_safe=False,
        python_requires=">=3.6",
    )

if __name__ == "__main__":
    main()