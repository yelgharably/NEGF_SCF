"""
setup.py — negf-scf package installation
"""

from setuptools import setup, find_packages

setup(
    name="negf-scf",
    version="0.1.0",
    description=(
        "NEGF-Poisson self-consistent quantum transport solver "
        "with optional C++ acceleration"
    ),
    author="Youssef El Gharably",
    python_requires=">=3.8",

    packages=find_packages(exclude=["tests*", "scripts*", "cpp_extension*"]),

    install_requires=[
        "numpy>=1.21",
        "scipy>=1.7",
    ],

    extras_require={
        # Build the pybind11 C++ extension manually via:
        #   cd cpp_extension && python setup.py build_ext --inplace
        "cpp": ["pybind11>=2.9"],
        "dev": ["pytest>=7.0"],
    },

    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Physics",
        "Intended Audience :: Science/Research",
    ],
)
