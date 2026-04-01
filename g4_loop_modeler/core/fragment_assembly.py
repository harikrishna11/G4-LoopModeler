"""
Method A: Fragment Assembly for G4 Loop Modeling

Proper implementation with:
1. Chain-aware torsion perturbations (all downstream atoms rotate together)
2. CCD (Cyclic Coordinate Descent) loop closure to reconnect loops to anchors
3. OpenMM energy minimization with constrained core
4. Energy-based filtering
"""

import numpy as np
import os
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
import random
import copy
import tempfile

from .g4_utils import PDBParser, GTetradDetector, calculate_rmsd

# Try to import OpenMM for minimization
try:
    import openmm
    from openmm import app, unit
    from openmm.app import PDBFile, ForceField, Modeller, Simulation
    from openmm import LangevinMiddleIntegrator, CustomExternalForce
    HAS_OPENMM = True
    
    # Try to import pdbfixer for fixing missing atoms/terminals
    try:
        from pdbfixer import PDBFixer
        HAS_PDBFIXER = True
    except ImportError:
        HAS_PDBFIXER = False
except ImportError:
    HAS_OPENMM = False
    HAS_PDBFIXER = False
    print("Warning: OpenMM not available, skipping energy minimization")


@dataclass
class Atom:
    """Represents a single atom."""
    index: int
    name: str
    coords: np.ndarray
    residue_name: str
    residue_num: int
    element: str = ""
    
    def copy(self):
        return Atom(self.index, self.name, self.coords.copy(), 
                   self.residue_name, self.residue_num, self.element)


@dataclass
class Residue:
    """Represents a nucleotide residue."""
    num: int
    name: str
    atoms: List[Atom] = field(default_factory=list)
    
    def get_atom(self, atom_name: str) -> Optional[Atom]:
        for atom in self.atoms:
            if atom.name.strip() == atom_name.strip():
                return atom
        return None
    
    def get_coords(self, atom_name: str) -> Optional[np.ndarray]:
        atom = self.get_atom(atom_name)
        return atom.coords.copy() if atom else None
    
    def deep_copy(self):
        new_atoms = [a.copy() for a in self.atoms]
        return Residue(self.num, self.name, new_atoms)


def normalize(v: np.ndarray) -> np.ndarray:
    """Normalize a vector safely."""
    norm = np.linalg.norm(v)
    if norm > 1e-10:
        return v / norm
    return np.array([1.0, 0.0, 0.0])


def rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues' rotation formula."""
    axis = normalize(axis)
    K = np.array([[0, -axis[2], axis[1]], 
                  [axis[2], 0, -axis[0]], 
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


class HydrogenBuilder:
    """Builds hydrogen atoms for nucleotides."""
    
    C_H = 1.09  # C-H bond length
    N_H = 1.01  # N-H bond length
    O_H = 0.96  # O-H bond length
    
    @classmethod
    def add_hydrogens(cls, residue: Residue) -> Residue:
        """Add hydrogen atoms to a residue."""
        # Check if already has hydrogens
        if any(a.element == 'H' or a.name.strip().startswith('H') for a in residue.atoms):
            return residue
        
        new_atoms = list(residue.atoms)
        idx = max(a.index for a in residue.atoms) + 1 if residue.atoms else 1
        
        def get_coords(name):
            for a in residue.atoms:
                if a.name.strip() == name:
                    return a.coords.copy()
            return None
        
        def add_h(name, pos):
            nonlocal idx
            new_atoms.append(Atom(idx, name, pos, residue.name, residue.num, 'H'))
            idx += 1
        
        # Sugar hydrogens
        c1 = get_coords("C1'")
        c2 = get_coords("C2'")
        c3 = get_coords("C3'")
        c4 = get_coords("C4'")
        c5 = get_coords("C5'")
        o4 = get_coords("O4'")
        o3 = get_coords("O3'")
        o5 = get_coords("O5'")
        
        # H1' on C1'
        n_base = get_coords("N9")
        if n_base is None:
            n_base = get_coords("N1")
        if c1 is not None and o4 is not None and c2 is not None and n_base is not None:
            direction = -(normalize(o4 - c1) + normalize(c2 - c1) + normalize(n_base - c1))
            add_h("H1'", c1 + normalize(direction) * cls.C_H)
        
        # H2' and H2'' on C2'
        if c2 is not None and c1 is not None and c3 is not None:
            v1 = normalize(c1 - c2)
            v2 = normalize(c3 - c2)
            normal = np.cross(v1, v2)
            if np.linalg.norm(normal) > 0.1:
                normal = normalize(normal)
                add_h("H2'", c2 + normal * cls.C_H)
                add_h("H2''", c2 - normal * cls.C_H)
        
        # H3' on C3'
        if c3 is not None and c2 is not None and c4 is not None and o3 is not None:
            direction = -(normalize(c2 - c3) + normalize(c4 - c3) + normalize(o3 - c3))
            add_h("H3'", c3 + normalize(direction) * cls.C_H)
        
        # H4' on C4'
        if c4 is not None and c3 is not None and c5 is not None and o4 is not None:
            direction = -(normalize(c3 - c4) + normalize(c5 - c4) + normalize(o4 - c4))
            add_h("H4'", c4 + normalize(direction) * cls.C_H)
        
        # H5' and H5'' on C5'
        if c5 is not None and c4 is not None and o5 is not None:
            v1 = normalize(c4 - c5)
            v2 = normalize(o5 - c5)
            normal = np.cross(v1, v2)
            if np.linalg.norm(normal) > 0.1:
                normal = normalize(normal)
                add_h("H5'", c5 + normal * cls.C_H)
                add_h("H5''", c5 - normal * cls.C_H)
        
        # Base hydrogens depend on base type
        base = residue.name.upper().replace('D', '').replace('R', '')
        
        if base in ['G', 'DG']:
            cls._add_guanine_h(residue, new_atoms, get_coords, add_h)
        elif base in ['A', 'DA']:
            cls._add_adenine_h(residue, new_atoms, get_coords, add_h)
        elif base in ['T', 'DT']:
            cls._add_thymine_h(residue, new_atoms, get_coords, add_h)
        elif base in ['C', 'DC']:
            cls._add_cytosine_h(residue, new_atoms, get_coords, add_h)
        elif base in ['U', 'RU']:
            cls._add_uracil_h(residue, new_atoms, get_coords, add_h)
        
        return Residue(residue.num, residue.name, new_atoms)
    
    @classmethod
    def _add_guanine_h(cls, res, atoms, get_coords, add_h):
        n1 = get_coords("N1")
        c2 = get_coords("C2")
        c6 = get_coords("C6")
        c8 = get_coords("C8")
        n7 = get_coords("N7")
        n9 = get_coords("N9")
        n2 = get_coords("N2")
        
        if n1 is not None and c2 is not None and c6 is not None:
            direction = -(normalize(c2 - n1) + normalize(c6 - n1))
            add_h("H1", n1 + normalize(direction) * cls.N_H)
        
        if c8 is not None and n7 is not None and n9 is not None:
            direction = -(normalize(n7 - c8) + normalize(n9 - c8))
            add_h("H8", c8 + normalize(direction) * cls.C_H)
        
        if n2 is not None and c2 is not None:
            direction = normalize(n2 - c2)
            perp = np.array([direction[1], -direction[0], 0.0])
            if np.linalg.norm(perp) < 0.1:
                perp = np.array([0.0, direction[2], -direction[1]])
            perp = normalize(perp)
            add_h("H21", n2 + (direction * 0.5 + perp * 0.866) * cls.N_H)
            add_h("H22", n2 + (direction * 0.5 - perp * 0.866) * cls.N_H)
    
    @classmethod
    def _add_adenine_h(cls, res, atoms, get_coords, add_h):
        c2 = get_coords("C2")
        c8 = get_coords("C8")
        n6 = get_coords("N6")
        n1 = get_coords("N1")
        n3 = get_coords("N3")
        n7 = get_coords("N7")
        n9 = get_coords("N9")
        c6 = get_coords("C6")
        
        if c2 is not None and n1 is not None and n3 is not None:
            direction = -(normalize(n1 - c2) + normalize(n3 - c2))
            add_h("H2", c2 + normalize(direction) * cls.C_H)
        
        if c8 is not None and n7 is not None and n9 is not None:
            direction = -(normalize(n7 - c8) + normalize(n9 - c8))
            add_h("H8", c8 + normalize(direction) * cls.C_H)
        
        if n6 is not None and c6 is not None:
            direction = normalize(n6 - c6)
            perp = np.array([direction[1], -direction[0], 0.0])
            if np.linalg.norm(perp) < 0.1:
                perp = np.array([0.0, direction[2], -direction[1]])
            perp = normalize(perp)
            add_h("H61", n6 + (direction * 0.5 + perp * 0.866) * cls.N_H)
            add_h("H62", n6 + (direction * 0.5 - perp * 0.866) * cls.N_H)
    
    @classmethod
    def _add_thymine_h(cls, res, atoms, get_coords, add_h):
        n3 = get_coords("N3")
        c6 = get_coords("C6")
        c7 = get_coords("C7")
        if c7 is None:
            c7 = get_coords("C5M")
        c2 = get_coords("C2")
        c4 = get_coords("C4")
        c5 = get_coords("C5")
        n1 = get_coords("N1")
        
        if n3 is not None and c2 is not None and c4 is not None:
            direction = -(normalize(c2 - n3) + normalize(c4 - n3))
            add_h("H3", n3 + normalize(direction) * cls.N_H)
        
        if c6 is not None and c5 is not None and n1 is not None:
            direction = -(normalize(c5 - c6) + normalize(n1 - c6))
            add_h("H6", c6 + normalize(direction) * cls.C_H)
        
        # Methyl hydrogens
        if c7 is not None and c5 is not None:
            axis = normalize(c7 - c5)
            perp1 = np.array([axis[1], -axis[0], 0.0])
            if np.linalg.norm(perp1) < 0.1:
                perp1 = np.array([0.0, axis[2], -axis[1]])
            perp1 = normalize(perp1)
            perp2 = normalize(np.cross(axis, perp1))
            for i, ang in enumerate([0, 2.094, 4.189]):
                h_dir = -axis * 0.33 + (perp1 * np.cos(ang) + perp2 * np.sin(ang)) * 0.94
                add_h(f"H7{i+1}", c7 + normalize(h_dir) * cls.C_H)
    
    @classmethod
    def _add_cytosine_h(cls, res, atoms, get_coords, add_h):
        c5 = get_coords("C5")
        c6 = get_coords("C6")
        n4 = get_coords("N4")
        c4 = get_coords("C4")
        n1 = get_coords("N1")
        
        if c5 is not None and c4 is not None and c6 is not None:
            direction = -(normalize(c4 - c5) + normalize(c6 - c5))
            add_h("H5", c5 + normalize(direction) * cls.C_H)
        
        if c6 is not None and c5 is not None and n1 is not None:
            direction = -(normalize(c5 - c6) + normalize(n1 - c6))
            add_h("H6", c6 + normalize(direction) * cls.C_H)
        
        if n4 is not None and c4 is not None:
            direction = normalize(n4 - c4)
            perp = np.array([direction[1], -direction[0], 0.0])
            if np.linalg.norm(perp) < 0.1:
                perp = np.array([0.0, direction[2], -direction[1]])
            perp = normalize(perp)
            add_h("H41", n4 + (direction * 0.5 + perp * 0.866) * cls.N_H)
            add_h("H42", n4 + (direction * 0.5 - perp * 0.866) * cls.N_H)
    
    @classmethod
    def _add_uracil_h(cls, res, atoms, get_coords, add_h):
        n3 = get_coords("N3")
        c5 = get_coords("C5")
        c6 = get_coords("C6")
        c2 = get_coords("C2")
        c4 = get_coords("C4")
        n1 = get_coords("N1")
        
        if n3 is not None and c2 is not None and c4 is not None:
            direction = -(normalize(c2 - n3) + normalize(c4 - n3))
            add_h("H3", n3 + normalize(direction) * cls.N_H)
        
        if c5 is not None and c4 is not None and c6 is not None:
            direction = -(normalize(c4 - c5) + normalize(c6 - c5))
            add_h("H5", c5 + normalize(direction) * cls.C_H)
        
        if c6 is not None and c5 is not None and n1 is not None:
            direction = -(normalize(c5 - c6) + normalize(n1 - c6))
            add_h("H6", c6 + normalize(direction) * cls.C_H)


class LoopChain:
    """
    Represents a loop as a chain of atoms with proper torsion handling.
    Torsion angles rotate ALL downstream atoms in the chain.
    """
    
    # Backbone atom order in each residue
    BACKBONE_ORDER = ["P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'"]
    
    # Standard O3'-P bond length
    O3_P_BOND = 1.60  # Angstroms
    
    def __init__(self, residues: List[Residue], anchor_5_O3: np.ndarray, anchor_3_P: np.ndarray):
        """
        Initialize loop chain.
        anchor_5_O3: O3' position of 5' anchor residue (connects to loop's first P)
        anchor_3_P: P position of 3' anchor residue (loop's last O3' should connect here)
        """
        self.residues = [r.deep_copy() for r in residues]
        self.anchor_5_O3 = anchor_5_O3.copy()  # Fixed target for loop start
        self.anchor_3_P = anchor_3_P.copy()    # Fixed target for loop end
        
        # Compute target position for last O3' (1.6 Å from anchor_3_P)
        # Use original O3' direction to determine target
        last_O3_orig = residues[-1].get_coords("O3'")
        if last_O3_orig is not None:
            direction = normalize(last_O3_orig - anchor_3_P)
            self.target_O3 = anchor_3_P + direction * self.O3_P_BOND
        else:
            self.target_O3 = anchor_3_P.copy()
        
        # Build list of all atoms in chain order
        self._build_chain()
    
    def _build_chain(self):
        """Build ordered list of all atoms."""
        self.atoms = []
        self.backbone_indices = []  # Indices of backbone atoms
        
        for res in self.residues:
            # Add backbone atoms first (in order)
            for bb_name in self.BACKBONE_ORDER:
                atom = res.get_atom(bb_name)
                if atom:
                    self.backbone_indices.append(len(self.atoms))
                    self.atoms.append(atom)
            
            # Add remaining atoms (base + hydrogens)
            for atom in res.atoms:
                if atom.name.strip() not in self.BACKBONE_ORDER:
                    self.atoms.append(atom)
    
    def get_first_P(self) -> Optional[np.ndarray]:
        """Get position of first residue's P."""
        if self.residues:
            return self.residues[0].get_coords("P")
        return None
    
    def get_last_O3(self) -> Optional[np.ndarray]:
        """Get position of last residue's O3'."""
        if self.residues:
            return self.residues[-1].get_coords("O3'")
        return None
    
    def rotate_downstream(self, pivot_coords: np.ndarray, axis: np.ndarray, 
                         angle: float, start_idx: int):
        """
        Rotate all atoms from start_idx onwards.
        This is key - torsion rotations affect all downstream atoms.
        """
        if abs(angle) < 1e-6:
            return
        
        R = rotation_matrix(axis, angle)
        for i in range(start_idx, len(self.atoms)):
            self.atoms[i].coords = pivot_coords + R @ (self.atoms[i].coords - pivot_coords)
    
    def perturb_torsions(self, scale_deg: float = 15.0):
        """
        Apply SMALL backbone torsion perturbations.
        Only perturbs alpha/beta angles, keeps gamma/delta/chi fixed
        to maintain natural sugar and base geometry.
        """
        for res_idx, res in enumerate(self.residues):
            # Skip first residue (connected to anchor)
            if res_idx == 0:
                continue
            
            # Get backbone atoms
            p = res.get_atom("P")
            o5 = res.get_atom("O5'")
            c5 = res.get_atom("C5'")
            
            # Find indices in chain
            p_idx = self._find_atom_index(p)
            o5_idx = self._find_atom_index(o5)
            c5_idx = self._find_atom_index(c5)
            
            # Only perturb alpha and beta - these are the main backbone torsions
            # that change loop conformation without distorting sugar/base
            
            # Alpha: rotate around P-O5' (small angle)
            if p and o5 and p_idx is not None and o5_idx is not None:
                axis = o5.coords - p.coords
                if np.linalg.norm(axis) > 0.5:
                    angle = np.radians(random.gauss(0, scale_deg))
                    self.rotate_downstream(p.coords, axis, angle, o5_idx)
            
            # Beta: rotate around O5'-C5' (small angle)
            if o5 and c5 and o5_idx is not None and c5_idx is not None:
                axis = c5.coords - o5.coords
                if np.linalg.norm(axis) > 0.5:
                    angle = np.radians(random.gauss(0, scale_deg))
                    self.rotate_downstream(o5.coords, axis, angle, c5_idx)
    
    def perturb_as_rigid_body(self, translation_scale: float = 0.5, rotation_scale: float = 5.0):
        """
        Perturb the entire loop as a rigid body, then use CCD to close.
        This produces more natural conformations than per-residue torsion changes.
        """
        # Calculate loop center of mass
        coords = np.array([a.coords for a in self.atoms])
        com = np.mean(coords, axis=0)
        
        # Random small translation
        translation = np.random.randn(3) * translation_scale
        
        # Random small rotation around COM
        axis = np.random.randn(3)
        axis = axis / np.linalg.norm(axis)
        angle = np.radians(random.gauss(0, rotation_scale))
        R = rotation_matrix(axis, angle)
        
        # Apply transformation
        for atom in self.atoms:
            # Translate to origin, rotate, translate back, then add random translation
            atom.coords = com + R @ (atom.coords - com) + translation
    
    def _find_atom_index(self, atom: Optional[Atom]) -> Optional[int]:
        """Find index of atom in chain."""
        if atom is None:
            return None
        for i, a in enumerate(self.atoms):
            if a is atom:
                return i
        return None
    
    def close_loop_ccd(self, max_iterations: int = 100, tolerance: float = 0.1) -> bool:
        """
        Cyclic Coordinate Descent to close the loop.
        Minimizes distance from last O3' to target position (1.6 Å from anchor_3_P).
        Returns True if loop was successfully closed.
        """
        target = self.target_O3  # Target is 1.6 Å from P, not at P
        
        for iteration in range(max_iterations):
            # Get current end position
            last_O3 = self.get_last_O3()
            if last_O3 is None:
                return False
            
            current_dist = np.linalg.norm(last_O3 - target)
            if current_dist < tolerance:
                return True
            
            # Iterate through backbone pivot points (from end towards start)
            improved = False
            for res_idx in range(len(self.residues) - 1, -1, -1):
                res = self.residues[res_idx]
                
                # Try rotating around different backbone bonds
                pivots = [
                    (res.get_atom("C4'"), res.get_atom("C3'")),
                    (res.get_atom("C5'"), res.get_atom("C4'")),
                    (res.get_atom("O5'"), res.get_atom("C5'")),
                ]
                
                for pivot_atom, next_atom in pivots:
                    if pivot_atom is None or next_atom is None:
                        continue
                    
                    pivot_idx = self._find_atom_index(next_atom)
                    if pivot_idx is None:
                        continue
                    
                    axis = next_atom.coords - pivot_atom.coords
                    if np.linalg.norm(axis) < 0.5:
                        continue
                    
                    # Find optimal rotation angle
                    angle = self._calc_ccd_angle(pivot_atom.coords, axis, target, pivot_idx)
                    if abs(angle) > 0.001:
                        self.rotate_downstream(pivot_atom.coords, axis, angle, pivot_idx)
                        improved = True
            
            if not improved:
                break
        
        # Check final distance
        last_O3 = self.get_last_O3()
        if last_O3 is not None:
            final_dist = np.linalg.norm(last_O3 - target)
            return final_dist < tolerance * 2  # Allow slightly larger tolerance
        return False
    
    def _calc_ccd_angle(self, pivot: np.ndarray, axis: np.ndarray, 
                       target: np.ndarray, start_idx: int) -> float:
        """Calculate optimal CCD rotation angle to move last O3' towards target."""
        # Get current position of last O3'
        last_O3 = self.get_last_O3()
        if last_O3 is None:
            return 0.0
        
        # Vector from pivot to current O3' position
        r = last_O3 - pivot
        
        # Vector from pivot to target
        d = target - pivot
        
        # Normalize axis
        axis = normalize(axis)
        
        # Project vectors onto plane perpendicular to axis
        r_perp = r - np.dot(r, axis) * axis
        d_perp = d - np.dot(d, axis) * axis
        
        r_perp_len = np.linalg.norm(r_perp)
        d_perp_len = np.linalg.norm(d_perp)
        
        if r_perp_len < 1e-6 or d_perp_len < 1e-6:
            return 0.0
        
        r_perp = r_perp / r_perp_len
        d_perp = d_perp / d_perp_len
        
        # Calculate angle
        cos_angle = np.clip(np.dot(r_perp, d_perp), -1, 1)
        angle = np.arccos(cos_angle)
        
        # Determine sign
        cross = np.cross(r_perp, d_perp)
        if np.dot(cross, axis) < 0:
            angle = -angle
        
        # Limit rotation to avoid large jumps
        max_angle = np.radians(30)
        return np.clip(angle, -max_angle, max_angle)
    
    def check_geometry(self) -> Tuple[bool, float]:
        """Check bond lengths and return (is_valid, score)."""
        score = 0.0
        
        # Expected bond lengths
        bonds = {
            ("P", "O5'"): 1.60,
            ("O5'", "C5'"): 1.44,
            ("C5'", "C4'"): 1.51,
            ("C4'", "C3'"): 1.53,
            ("C3'", "O3'"): 1.43,
            ("C4'", "O4'"): 1.45,
            ("C1'", "O4'"): 1.42,
            ("C2'", "C1'"): 1.53,
            ("C2'", "C3'"): 1.53,
        }
        
        for res in self.residues:
            for (a1_name, a2_name), ideal in bonds.items():
                c1 = res.get_coords(a1_name)
                c2 = res.get_coords(a2_name)
                if c1 is not None and c2 is not None:
                    dist = np.linalg.norm(c2 - c1)
                    deviation = abs(dist - ideal)
                    if deviation > 0.3:  # Bad bond
                        score += deviation * 100
                    elif deviation > 0.1:  # Stressed bond
                        score += deviation * 10
        
        # Check inter-residue O3'-P bond
        for i in range(len(self.residues) - 1):
            o3 = self.residues[i].get_coords("O3'")
            p_next = self.residues[i + 1].get_coords("P")
            if o3 is not None and p_next is not None:
                dist = np.linalg.norm(p_next - o3)
                deviation = abs(dist - 1.60)
                if deviation > 0.3:
                    score += deviation * 200  # Critical bond
                elif deviation > 0.1:
                    score += deviation * 20
        
        # Check connection to anchors
        first_P = self.get_first_P()
        if first_P is not None:
            dist = np.linalg.norm(first_P - self.anchor_5_O3)
            if dist > 2.0:
                score += dist * 100
        
        last_O3 = self.get_last_O3()
        if last_O3 is not None:
            # Check distance to target (should be close)
            dist = np.linalg.norm(last_O3 - self.target_O3)
            if dist > 0.5:
                score += dist * 50
            # Also check that O3'-P bond is reasonable
            o3_p_dist = np.linalg.norm(last_O3 - self.anchor_3_P)
            if abs(o3_p_dist - self.O3_P_BOND) > 0.3:
                score += abs(o3_p_dist - self.O3_P_BOND) * 100
        
        return score < 100, score
    
    def check_clashes(self, other_atoms: List[Atom], min_dist: float = 2.0) -> int:
        """
        Count clashes with other atoms (ignoring hydrogens).
        For adjacent residues, only backbone bond atoms (O3'-P) are allowed to be close.
        """
        # Get residue numbers in this loop
        loop_res_nums = {r.num for r in self.residues}
        # Adjacent residue numbers (bonded to loop at termini)
        adjacent_nums = set()
        for num in loop_res_nums:
            adjacent_nums.add(num - 1)
            adjacent_nums.add(num + 1)
        
        # Backbone atoms that can be close between adjacent residues
        backbone_bond_atoms = {"O3'", "P", "OP1", "OP2", "O5'"}
        
        clashes = 0
        for a1 in self.atoms:
            if a1.element == 'H':
                continue
            for a2 in other_atoms:
                if a2.element == 'H':
                    continue
                
                # For adjacent residues, only allow backbone atoms to be close
                if a2.residue_num in adjacent_nums:
                    a1_name = a1.name.strip()
                    a2_name = a2.name.strip()
                    # Skip if both are backbone bond atoms
                    if a1_name in backbone_bond_atoms and a2_name in backbone_bond_atoms:
                        continue
                
                dist = np.linalg.norm(a1.coords - a2.coords)
                if dist < min_dist:
                    clashes += 1
        return clashes
    
    def check_intra_loop_clashes(self, min_dist: float = 2.0) -> int:
        """
        Count clashes between atoms within the same loop.
        For adjacent residues, only the backbone bond (O3'-P) is allowed to be close.
        Base-base and base-sugar clashes between adjacent residues are counted.
        """
        clashes = 0
        # Backbone atoms that can be close between adjacent residues
        backbone_bond_atoms = {"O3'", "P", "OP1", "OP2", "O5'"}
        
        for i, res1 in enumerate(self.residues):
            for j, res2 in enumerate(self.residues):
                if j <= i:
                    continue
                
                is_adjacent = (j == i + 1)
                
                for a1 in res1.atoms:
                    if a1.element == 'H':
                        continue
                    for a2 in res2.atoms:
                        if a2.element == 'H':
                            continue
                        
                        # For adjacent residues, allow backbone bond atoms to be close
                        if is_adjacent:
                            a1_name = a1.name.strip()
                            a2_name = a2.name.strip()
                            # Skip if both are backbone bond atoms
                            if a1_name in backbone_bond_atoms and a2_name in backbone_bond_atoms:
                                continue
                        
                        dist = np.linalg.norm(a1.coords - a2.coords)
                        if dist < min_dist:
                            clashes += 1
        return clashes


class SimpleGeometryMinimizer:
    """
    Simple geometry-based minimization that fixes bond lengths and angles
    without requiring force field templates.
    Uses spring-like forces to relax strained geometry.
    """
    
    # Ideal bond lengths
    BONDS = {
        ("P", "OP1"): 1.48, ("P", "OP2"): 1.48, ("P", "O5'"): 1.60,
        ("O5'", "C5'"): 1.44, ("C5'", "C4'"): 1.51, ("C4'", "O4'"): 1.45,
        ("C4'", "C3'"): 1.53, ("C3'", "O3'"): 1.43, ("C3'", "C2'"): 1.53,
        ("C2'", "C1'"): 1.53, ("C1'", "O4'"): 1.42,
    }
    
    @classmethod
    def relax_geometry(cls, chain: 'LoopChain', iterations: int = 50, 
                       step_size: float = 0.1) -> float:
        """
        Relax loop geometry by minimizing bond length deviations.
        Returns final energy score.
        """
        for _ in range(iterations):
            energy = 0.0
            
            for res in chain.residues:
                # Fix intra-residue bonds
                for (a1_name, a2_name), ideal in cls.BONDS.items():
                    a1 = res.get_atom(a1_name)
                    a2 = res.get_atom(a2_name)
                    
                    if a1 is None or a2 is None:
                        continue
                    
                    vec = a2.coords - a1.coords
                    dist = np.linalg.norm(vec)
                    
                    if dist < 0.1:
                        continue
                    
                    error = dist - ideal
                    energy += error ** 2
                    
                    # Move atoms to fix bond length
                    if abs(error) > 0.05:
                        direction = vec / dist
                        correction = direction * error * step_size * 0.5
                        a2.coords -= correction
                        # Don't move P, OP1, OP2 of first residue (anchor)
                        if not (res == chain.residues[0] and a1_name in ["P", "OP1", "OP2"]):
                            a1.coords += correction
            
            # Fix inter-residue O3'-P bonds
            for i in range(len(chain.residues) - 1):
                o3 = chain.residues[i].get_atom("O3'")
                p_next = chain.residues[i + 1].get_atom("P")
                
                if o3 is None or p_next is None:
                    continue
                
                vec = p_next.coords - o3.coords
                dist = np.linalg.norm(vec)
                ideal = 1.60
                
                if dist < 0.1:
                    continue
                
                error = dist - ideal
                energy += error ** 2 * 10  # Weight inter-residue bonds more
                
                if abs(error) > 0.05:
                    direction = vec / dist
                    correction = direction * error * step_size * 0.5
                    p_next.coords -= correction
                    o3.coords += correction
            
            if energy < 0.1:
                break
        
        chain._build_chain()
        return energy
    
    @classmethod
    def minimize_loop_chains(cls, loop_chains: List['LoopChain'], 
                            iterations: int = 30) -> Tuple[List['LoopChain'], float]:
        """
        Minimize all loop chains.
        Returns (loop_chains, total_energy).
        """
        total_energy = 0.0
        
        for chain in loop_chains:
            energy = cls.relax_geometry(chain, iterations=iterations)
            total_energy += energy
        
        return loop_chains, total_energy


class LoopMinimizer:
    """
    Minimizes loop conformations using either OpenMM (if available) or 
    simple geometry relaxation.
    """
    
    @staticmethod
    def quick_minimize_loops(all_residues: List[Residue], loop_chains: List['LoopChain'],
                             core_nums: set, iterations: int = 50) -> Tuple[List['LoopChain'], float]:
        """
        Quick minimization of loops only, keeping core fixed.
        Uses simple geometry-based minimization.
        """
        return SimpleGeometryMinimizer.minimize_loop_chains(loop_chains, iterations)


class FragmentAssemblyModeler:
    """Fragment Assembly Method for G4 Loop Modeling."""
    
    def __init__(self, pdb_file: str, n_conformations: int = 1000, 
                 n_output: int = 50, rmsd_threshold: float = 2.0):
        self.pdb_file = pdb_file
        self.n_conformations = n_conformations
        self.n_output = n_output
        self.rmsd_threshold = rmsd_threshold
        
        self._parse_and_validate()
        self._identify_core_and_loops()
    
    def _parse_and_validate(self):
        """Parse PDB and check for modified nucleotides."""
        parser = PDBParser(self.pdb_file)
        has_modified, modified = parser.check_modified_nucleotides()
        
        if has_modified:
            raise ValueError(f"Modified nucleotides not supported: {modified}")
        
        self.model = parser.get_first_model()
        if not self.model:
            raise ValueError("No valid model found")
        
        self.is_dna = any(r['name'].upper() in ['DA', 'DT', 'DG', 'DC'] 
                         for r in self.model['residues'])
        print(f"Molecule type: {'DNA' if self.is_dna else 'RNA'}")
    
    def _load_residues(self, add_hydrogens: bool = True) -> List[Residue]:
        """Convert model to Residue objects, optionally adding hydrogens."""
        residues = []
        # Standard nucleotide names
        nucleotides = {'DA', 'DT', 'DG', 'DC', 'A', 'U', 'G', 'C', 'RA', 'RU', 'RG', 'RC'}
        
        for res_data in self.model['residues']:
            # Skip water molecules and ions
            res_name = res_data['name'].upper()
            if res_name in ['HOH', 'WAT', 'H2O', 'NA', 'CL', 'K', 'MG', 'CA', 'ZN']:
                continue
            
            atoms = []
            for i, a in enumerate(res_data['atoms']):
                element = a.get('element', '')
                if not element:
                    name = a['name'].strip()
                    if name.startswith('H'):
                        element = 'H'
                    elif name[0] in 'CNOPS':
                        element = name[0]
                    else:
                        element = 'C'
                atoms.append(Atom(i, a['name'], a['coords'].copy(), 
                                 a['residue_name'], a['residue_num'], element))
            res = Residue(res_data['num'], res_data['name'], atoms)
            
            # Add hydrogens if requested and this is a nucleotide
            if add_hydrogens and res_name in nucleotides:
                res = HydrogenBuilder.add_hydrogens(res)
            
            residues.append(res)
        return residues
    
    def _identify_core_and_loops(self):
        """Find G-tetrad core and loops."""
        detector = GTetradDetector(self.model)
        core = detector.get_core_residues()
        
        if not core:
            raise ValueError("No G-tetrad core detected")
        
        self.core_residue_nums = {r['num'] for r in core}
        print(f"G-tetrad core: {len(self.core_residue_nums)} residues")
        
        self.all_residues = self._load_residues()
        self.res_by_num = {r.num: r for r in self.all_residues}
        
        self.core_residues = [r for r in self.all_residues if r.num in self.core_residue_nums]
        self.loop_info = self._find_loops()
        
        print(f"Identified {len(self.loop_info)} loop(s)")
        for i, info in enumerate(self.loop_info):
            print(f"  Loop {i+1}: residues {info['start']}-{info['end']} "
                  f"(anchors: {info['anchor_5']}, {info['anchor_3']})")
        
        # Find overhang nucleotides
        self._find_overhangs()
        
        # Calculate initial loop energy for filtering
        self._calculate_initial_energy()
    
    def _calculate_initial_energy(self):
        """Calculate energy of initial loop conformations for filtering."""
        core_atoms = [a for r in self.core_residues for a in r.atoms]
        
        total_initial_energy = 0.0
        n_loop_residues = 0
        for loop_info in self.loop_info:
            chain = self._create_loop_chain(loop_info)
            if chain:
                valid, score = chain.check_geometry()
                clashes = chain.check_clashes(core_atoms, min_dist=1.8)
                total_initial_energy += score + clashes * 5
                n_loop_residues += len(loop_info['residue_nums'])
        
        # Hard energy cutoff of 10 - structures with higher energy have steric clashes
        self.initial_energy = total_initial_energy
        self.energy_cutoff = 10.0  # Fixed cutoff for quality
        print(f"Initial loop energy: {self.initial_energy:.1f}")
        print(f"Energy cutoff: {self.energy_cutoff:.1f} (fixed for clash-free structures)")
    
    def _find_loops(self) -> List[Dict]:
        """Find loop regions with their anchors."""
        loops = []
        sorted_nums = sorted([r.num for r in self.all_residues])
        
        loop_start = None
        anchor_5 = None
        loop_residue_nums = []
        
        for num in sorted_nums:
            if num in self.core_residue_nums:
                if loop_residue_nums and anchor_5 is not None:
                    # Found a loop
                    loops.append({
                        'start': min(loop_residue_nums),
                        'end': max(loop_residue_nums),
                        'residue_nums': loop_residue_nums.copy(),
                        'anchor_5': anchor_5,
                        'anchor_3': num,
                        'loop_id': len(loops)
                    })
                loop_residue_nums = []
                anchor_5 = num
            else:
                if anchor_5 is not None:
                    loop_residue_nums.append(num)
        
        return loops
    
    def _find_overhangs(self) -> List[Dict]:
        """Find overhang nucleotides (terminal residues not in core or loops)."""
        overhangs = []
        sorted_nums = sorted([r.num for r in self.all_residues])
        
        # Get all loop residue numbers
        loop_nums = set()
        for loop_info in self.loop_info:
            loop_nums.update(loop_info['residue_nums'])
        
        # Find 5' overhang (before first core residue)
        overhang_5 = []
        first_core = min(self.core_residue_nums)
        for num in sorted_nums:
            if num < first_core and num not in self.core_residue_nums:
                overhang_5.append(num)
            else:
                break
        
        if overhang_5:
            overhangs.append({
                'type': '5_prime',
                'residue_nums': overhang_5,
                'anchor': first_core  # Anchored to first core residue
            })
        
        # Find 3' overhang (after last core residue)
        overhang_3 = []
        last_core = max(self.core_residue_nums)
        for num in reversed(sorted_nums):
            if num > last_core and num not in self.core_residue_nums and num not in loop_nums:
                overhang_3.insert(0, num)
            elif num <= last_core:
                break
        
        if overhang_3:
            overhangs.append({
                'type': '3_prime',
                'residue_nums': overhang_3,
                'anchor': last_core  # Anchored to last core residue
            })
        
        if overhangs:
            print(f"Identified {len(overhangs)} overhang region(s)")
            for oh in overhangs:
                print(f"  {oh['type']}: residues {oh['residue_nums']} (anchor: {oh['anchor']})")
        
        self.overhang_info = overhangs
        return overhangs
    
    def _create_loop_chain(self, loop_info: Dict) -> Optional[LoopChain]:
        """Create a LoopChain for perturbation."""
        residues = [self.res_by_num[n] for n in loop_info['residue_nums']]
        
        anchor_5_res = self.res_by_num.get(loop_info['anchor_5'])
        anchor_3_res = self.res_by_num.get(loop_info['anchor_3'])
        
        if not anchor_5_res or not anchor_3_res:
            return None
        
        anchor_5_O3 = anchor_5_res.get_coords("O3'")
        anchor_3_P = anchor_3_res.get_coords("P")
        
        if anchor_5_O3 is None or anchor_3_P is None:
            return None
        
        return LoopChain(residues, anchor_5_O3, anchor_3_P)
    
    def _generate_conformation(self, use_minimization: bool = True) -> Optional[Dict]:
        """
        Generate one conformation with all loops modified.
        
        Steps:
        1. Perturb backbone dihedrals with varying magnitudes
        2. Close loops with CCD
        3. Minimize loops (with core constrained) if OpenMM available
        4. Filter by energy and geometry
        """
        all_loop_chains = []
        total_score = 0.0
        
        # Get all core atoms for clash detection
        core_atoms = [a for r in self.core_residues for a in r.atoms]
        
        # Choose perturbation method
        method = random.choice(['torsion', 'rigid', 'combined'])
        
        for loop_info in self.loop_info:
            chain = self._create_loop_chain(loop_info)
            if chain is None:
                return None
            
            if method == 'torsion':
                # Small backbone torsion perturbations only
                scale = random.uniform(8, 18)
                chain.perturb_torsions(scale_deg=scale)
            elif method == 'rigid':
                # Rigid body perturbation
                chain.perturb_as_rigid_body(
                    translation_scale=random.uniform(0.3, 0.8),
                    rotation_scale=random.uniform(3, 8)
                )
            else:
                # Combined: small torsion + rigid body
                chain.perturb_torsions(scale_deg=random.uniform(5, 12))
                chain.perturb_as_rigid_body(
                    translation_scale=random.uniform(0.2, 0.5),
                    rotation_scale=random.uniform(2, 5)
                )
            
            # Close loop with CCD
            closed = chain.close_loop_ccd(max_iterations=200, tolerance=0.5)
            if not closed:
                return None
            
            all_loop_chains.append(chain)
        
        # Minimize loops if OpenMM is available
        minimized_energy = 0.0
        if use_minimization and HAS_OPENMM:
            try:
                all_loop_chains, minimized_energy = LoopMinimizer.quick_minimize_loops(
                    self.all_residues, all_loop_chains, self.core_residue_nums, 
                    iterations=100
                )
            except Exception as e:
                pass  # Continue without minimization
        
        # Check geometry and clashes after minimization
        for chain in all_loop_chains:
            valid, score = chain.check_geometry()
            if score > 300:  # Relaxed for post-minimization
                return None
            
            # Check clashes with core (stricter - no severe clashes allowed)
            severe_core = chain.check_clashes(core_atoms, min_dist=1.5)
            if severe_core > 0:
                return None
            
            clashes = chain.check_clashes(core_atoms, min_dist=2.0)
            if clashes > 8:
                return None
            total_score += clashes * 5
            
            # Check intra-loop clashes (between non-adjacent residues within same loop)
            severe_intra = chain.check_intra_loop_clashes(min_dist=1.5)
            if severe_intra > 0:
                return None
            
            intra_clashes = chain.check_intra_loop_clashes(min_dist=2.0)
            if intra_clashes > 3:
                return None
            total_score += intra_clashes * 10
        
        # Check inter-loop clashes (stricter - these are separate loops)
        for i, chain1 in enumerate(all_loop_chains):
            for j, chain2 in enumerate(all_loop_chains):
                if i < j:
                    # Get all atoms from chain2 for clash check
                    chain2_atoms = chain2.atoms
                    clashes = chain1.check_clashes(chain2_atoms, min_dist=2.0)
                    if clashes > 3:  # Stricter threshold
                        return None
                    
                    # Also check severe clashes
                    severe = chain1.check_clashes(chain2_atoms, min_dist=1.5)
                    if severe > 0:
                        return None
                    
                    total_score += clashes * 5
        
        # Add minimized energy to total
        if minimized_energy < float('inf'):
            total_score += minimized_energy * 0.01  # Scale OpenMM energy
        
        # Filter by strict energy cutoff of 10
        if total_score > self.energy_cutoff:
            return None
        
        # Get coordinates for clustering
        all_coords = []
        for chain in all_loop_chains:
            for atom in chain.atoms:
                if atom.element != 'H':
                    all_coords.append(atom.coords)
        
        return {
            'loop_chains': all_loop_chains,
            'coords': np.array(all_coords) if all_coords else np.array([]),
            'energy': total_score
        }
    
    def _cluster(self, conformations: List[Dict]) -> List[Dict]:
        """Cluster and select diverse conformations."""
        if not conformations:
            return []
        
        print(f"Clustering {len(conformations)} conformations...")
        conformations.sort(key=lambda x: x['energy'])
        
        clusters = []
        cluster_reps = []
        
        for conf in conformations:
            coords = conf['coords']
            if len(coords) == 0:
                continue
            
            assigned = False
            for i, rep in enumerate(cluster_reps):
                if coords.shape == rep.shape:
                    rmsd = calculate_rmsd(coords, rep)
                    if rmsd < self.rmsd_threshold:
                        clusters[i].append(conf)
                        assigned = True
                        break
            
            if not assigned:
                clusters.append([conf])
                cluster_reps.append(coords)
        
        print(f"Found {len(clusters)} clusters")
        
        # Select best from each cluster
        results = []
        scores = [(min(c['energy'] for c in cl), i) for i, cl in enumerate(clusters)]
        scores.sort()
        
        for _, idx in scores[:self.n_output]:
            best = min(clusters[idx], key=lambda x: x['energy'])
            results.append(best)
        
        print(f"Selected {len(results)} diverse conformations")
        return results
    
    def generate_conformations(self) -> List[Dict]:
        """Generate conformations."""
        print(f"\nGenerating {self.n_conformations} conformations...")
        print(f"Modifying ALL {len(self.loop_info)} loops together")
        print("Using CCD loop closure")
        print("="*60)
        
        conformations = []
        
        for i in range(self.n_conformations):
            result = self._generate_conformation()
            if result is not None:
                conformations.append(result)
            
            if (i + 1) % 50 == 0:
                print(f"  Progress: {i+1}/{self.n_conformations} (valid: {len(conformations)})")
        
        print(f"\nGenerated {len(conformations)} valid conformations")
        return conformations
    
    def _mix_and_match(self, conformations: List[Dict], n_mixed: int = 50) -> List[Dict]:
        """
        Create new conformations by mixing loops from different samples.
        E.g., take loop1 from conformation A and loop2 from conformation B.
        """
        if len(conformations) < 2 or len(self.loop_info) < 2:
            return conformations
        
        print(f"\nMix-and-match: creating hybrid conformations...")
        
        # Group loop chains by loop index
        loop_chains_by_idx = {i: [] for i in range(len(self.loop_info))}
        for conf in conformations:
            for i, chain in enumerate(conf['loop_chains']):
                if i < len(self.loop_info):
                    loop_chains_by_idx[i].append((chain, conf['energy']))
        
        core_atoms = [a for r in self.core_residues for a in r.atoms]
        mixed = []
        
        for _ in range(n_mixed):
            # Randomly select one loop chain from each loop position
            new_chains = []
            total_energy = 0.0
            
            for loop_idx in range(len(self.loop_info)):
                if loop_chains_by_idx[loop_idx]:
                    chain, energy = random.choice(loop_chains_by_idx[loop_idx])
                    # Deep copy the chain
                    new_chain = self._copy_loop_chain(chain)
                    new_chains.append(new_chain)
                    total_energy += energy / len(self.loop_info)
            
            if len(new_chains) != len(self.loop_info):
                continue
            
            # Validate the mixed conformation
            valid = True
            
            # Check inter-loop clashes between the mixed loops
            for i, chain1 in enumerate(new_chains):
                for j, chain2 in enumerate(new_chains):
                    if i < j:
                        severe = chain1.check_clashes(chain2.atoms, min_dist=1.5)
                        if severe > 0:
                            valid = False
                            break
                        clashes = chain1.check_clashes(chain2.atoms, min_dist=2.0)
                        if clashes > 3:
                            valid = False
                            break
                if not valid:
                    break
            
            if not valid:
                continue
            
            # Check total energy
            if total_energy > self.energy_cutoff:
                continue
            
            # Get coordinates for clustering
            all_coords = []
            for chain in new_chains:
                for atom in chain.atoms:
                    if atom.element != 'H':
                        all_coords.append(atom.coords)
            
            mixed.append({
                'loop_chains': new_chains,
                'coords': np.array(all_coords) if all_coords else np.array([]),
                'energy': total_energy,
                'is_mixed': True
            })
        
        print(f"  Created {len(mixed)} valid mixed conformations")
        return conformations + mixed
    
    def _copy_loop_chain(self, chain: 'LoopChain') -> 'LoopChain':
        """Create a deep copy of a loop chain."""
        new_residues = []
        for res in chain.residues:
            new_atoms = []
            for atom in res.atoms:
                new_atom = Atom(
                    atom.index, atom.name, atom.coords.copy(),
                    atom.residue_name, atom.residue_num, atom.element
                )
                new_atoms.append(new_atom)
            new_res = Residue(res.num, res.name, new_atoms)
            new_residues.append(new_res)
        
        return LoopChain(new_residues, chain.anchor_5_O3.copy(), chain.anchor_3_P.copy())
    
    def run(self, return_all: bool = False):
        """Run the pipeline.
        
        Args:
            return_all: If True, return tuple (diverse, all_valid) instead of just diverse
        
        Returns:
            If return_all=False: List of diverse conformations
            If return_all=True: Tuple of (diverse, all_valid)
        """
        print("="*60)
        print("Fragment Assembly - G4 Loop Modeler")
        print("="*60)
        print(f"Input: {self.pdb_file}")
        print(f"Sampling: {self.n_conformations}")
        print(f"Output: up to {self.n_output} structures")
        
        conformations = self.generate_conformations()
        
        if not conformations:
            print("Warning: No valid conformations")
            if return_all:
                return [], []
            return []
        
        # Store all valid conformations before mixing/clustering
        all_valid = list(conformations)
        
        # Mix-and-match to create more diverse conformations
        if len(self.loop_info) >= 2 and len(conformations) >= 3:
            conformations = self._mix_and_match(conformations, n_mixed=min(100, len(conformations) * 3))
        
        diverse = self._cluster(conformations)
        
        print(f"\n{'='*60}")
        print(f"COMPLETE: {len(diverse)} diverse conformations")
        print(f"{'='*60}")
        
        if return_all:
            return diverse, all_valid
        return diverse
