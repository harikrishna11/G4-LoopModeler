"""Setup script for G4-LoopModeler."""

from setuptools import setup, find_packages

setup(
    name="g4-loop-modeler",
    version="1.0.0",
    author="Hari Jayanthan",
    description=(
        "Conformational Sampling of G-Quadruplex Loop Regions "
        "via Fragment Assembly and Cyclic Coordinate Descent"
    ),
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.20.0",
    ],
    extras_require={
        "minimization": [
            "openmm>=7.7.0",
            "pdbfixer",
        ],
        "analysis": [
            "scipy>=1.7.0",
            "matplotlib>=3.4.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "g4-loop-modeler=run_g4_loop_modeler:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "Topic :: Scientific/Engineering :: Chemistry",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "License :: OSI Approved :: MIT License",
    ],
    keywords="g-quadruplex loop modeling conformational sampling CCD nucleic acid",
)
