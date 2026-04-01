"""
G4-LoopModeler: Conformational Sampling of G-Quadruplex Loop Regions

A fragment assembly and CCD-based algorithm for generating diverse,
stereochemically valid conformational ensembles of G-quadruplex loop regions.

Usage:
    from g4_loop_modeler import G4LoopModeler

    modeler = G4LoopModeler("structure.pdb", n_conformations=1000, n_output=50)
    conformations = modeler.run()
"""

__version__ = "1.0.0"
__author__ = "Hari Jayanthan"

from .core.fragment_assembly import FragmentAssemblyModeler as G4LoopModeler
from .core.fragment_assembly import FragmentAssemblyModeler, LoopChain
from .core.g4_utils import PDBParser, GTetradDetector, calculate_rmsd

__all__ = [
    "G4LoopModeler",
    "FragmentAssemblyModeler",
    "LoopChain",
    "PDBParser",
    "GTetradDetector",
    "calculate_rmsd",
]
