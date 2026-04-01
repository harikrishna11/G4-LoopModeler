"""
Shared utilities for G4 loop modeling packages.
Handles PDB parsing, G-tetrad detection, and modified nucleotide checking.
"""

import numpy as np
from collections import defaultdict
from typing import List, Tuple, Dict, Optional
import re


# Standard nucleotide codes
STANDARD_DNA = {'DA', 'DT', 'DG', 'DC'}
STANDARD_RNA = {'A', 'U', 'G', 'C', 'RA', 'RU', 'RG', 'RC'}

# Modified nucleotide patterns (common ones)
MODIFIED_PATTERNS = [
    'DI', 'I',  # Inosine
    'PSU', 'U*',  # Pseudouridine
    'M2G', 'OMG',  # Modified guanines
    '5MU', '5MC',  # 5-methyl
    'P',  # Phosphate modifications
]


class PDBParser:
    """Parser for PDB files with G-quadruplex structures."""
    
    def __init__(self, pdb_file: str):
        self.pdb_file = pdb_file
        self.models = []
        self.parse()
    
    def parse(self):
        """Parse PDB file and extract models."""
        current_model = None
        current_residues = []
        current_residue_num = None
        current_residue_name = None
        
        with open(self.pdb_file, 'r') as f:
            for line in f:
                if line.startswith('MODEL'):
                    if current_model is not None:
                        self.models.append(current_model)
                    current_model = {'atoms': [], 'residues': []}
                    current_residues = []
                    current_residue_num = None
                    current_residue_name = None
                
                elif line.startswith('ATOM') or line.startswith('HETATM'):
                    atom_name = line[12:16].strip()
                    residue_name = line[17:20].strip()
                    residue_num = int(line[22:26].strip())
                    x = float(line[30:38].strip())
                    y = float(line[38:46].strip())
                    z = float(line[46:54].strip())
                    element = line[76:78].strip() if len(line) > 76 else ''
                    
                    atom_data = {
                        'name': atom_name,
                        'residue_name': residue_name,
                        'residue_num': residue_num,
                        'coords': np.array([x, y, z]),
                        'element': element
                    }
                    
                    if current_model is None:
                        # No MODEL record, create first model
                        current_model = {'atoms': [], 'residues': []}
                    
                    current_model['atoms'].append(atom_data)
                    
                    # Track residues
                    if residue_num != current_residue_num:
                        if current_residue_num is not None:
                            current_model['residues'].append({
                                'num': current_residue_num,
                                'name': current_residue_name,
                                'atoms': current_residues
                            })
                        current_residues = [atom_data]
                        current_residue_num = residue_num
                        current_residue_name = residue_name
                    else:
                        current_residues.append(atom_data)
                
                elif line.startswith('ENDMDL'):
                    if current_residue_num is not None:
                        current_model['residues'].append({
                            'num': current_residue_num,
                            'name': current_residue_name,
                            'atoms': current_residues
                        })
                    if current_model is not None:
                        self.models.append(current_model)
                    current_model = None
        
        # Handle case where file ends without ENDMDL
        if current_model is not None:
            if current_residue_num is not None:
                current_model['residues'].append({
                    'num': current_residue_num,
                    'name': current_residue_name,
                    'atoms': current_residues
                })
            self.models.append(current_model)
        
        # If no models found, treat entire file as one model
        if not self.models:
            self.models = [{'atoms': [], 'residues': []}]
    
    def get_first_model(self):
        """Get the first model from the PDB file."""
        return self.models[0] if self.models else None
    
    def check_modified_nucleotides(self) -> Tuple[bool, List[str]]:
        """
        Check for modified nucleotides in the structure.
        Returns (has_modified, list_of_modified_residues)
        """
        modified_residues = []
        has_modified = False
        
        for model in self.models:
            for residue in model['residues']:
                res_name = residue['name']
                # Check if it's a standard nucleotide
                is_standard = (res_name in STANDARD_DNA or 
                              res_name in STANDARD_RNA)
                
                if not is_standard:
                    # Check if it matches modified patterns
                    for pattern in MODIFIED_PATTERNS:
                        if pattern in res_name.upper():
                            modified_residues.append(f"{res_name}_{residue['num']}")
                            has_modified = True
                            break
        
        return has_modified, modified_residues


class GTetradDetector:
    """Detect G-tetrads (G-quartets) in the structure."""
    
    def __init__(self, model: Dict):
        self.model = model
        self.guanines = []
        self.identify_guanines()
    
    def identify_guanines(self):
        """Identify all guanine residues."""
        for residue in self.model['residues']:
            res_name = residue['name'].upper()
            if res_name in ['DG', 'G', 'RG']:
                self.guanines.append(residue)
    
    def detect_tetrads(self, distance_threshold: float = 3.5) -> List[List[Dict]]:
        """
        Detect G-tetrads based on Hoogsteen hydrogen bonding geometry.
        Returns list of tetrads, each containing 4 guanine residues.
        """
        if len(self.guanines) < 4:
            return []
        
        tetrads = []
        used_guanines = set()
        
        # Simple heuristic: find groups of 4 guanines with O6 atoms close together
        # (O6 atoms form the center of the tetrad)
        for i, g1 in enumerate(self.guanines):
            if i in used_guanines:
                continue
            
            g1_o6 = self._get_atom_coords(g1, 'O6')
            if g1_o6 is None:
                continue
            
            candidates = []
            for j, g2 in enumerate(self.guanines):
                if i == j or j in used_guanines:
                    continue
                g2_o6 = self._get_atom_coords(g2, 'O6')
                if g2_o6 is None:
                    continue
                
                dist = np.linalg.norm(g1_o6 - g2_o6)
                if dist < distance_threshold * 2:  # O6 atoms should be ~3-4 Å apart
                    candidates.append((j, g2, dist))
            
            if len(candidates) >= 3:
                # Sort by distance and take closest 3
                candidates.sort(key=lambda x: x[2])
                tetrad = [g1] + [c[1] for c in candidates[:3]]
                
                # Verify tetrad geometry (check N1-N2 distances for Hoogsteen)
                if self._verify_tetrad_geometry(tetrad):
                    tetrads.append(tetrad)
                    used_guanines.update([i] + [c[0] for c in candidates[:3]])
        
        return tetrads
    
    def _get_atom_coords(self, residue: Dict, atom_name: str) -> Optional[np.ndarray]:
        """Get coordinates of a specific atom in a residue."""
        for atom in residue['atoms']:
            if atom['name'].strip() == atom_name:
                return atom['coords']
        return None
    
    def _verify_tetrad_geometry(self, tetrad: List[Dict], 
                                max_dist: float = 4.5) -> bool:
        """Verify that 4 guanines form a proper tetrad."""
        if len(tetrad) != 4:
            return False
        
        # Check that N1 atoms are roughly in a plane
        n1_coords = []
        for g in tetrad:
            n1 = self._get_atom_coords(g, 'N1')
            if n1 is None:
                return False
            n1_coords.append(n1)
        
        # Check distances between N1 atoms (should be ~4-5 Å)
        for i in range(4):
            for j in range(i+1, 4):
                dist = np.linalg.norm(n1_coords[i] - n1_coords[j])
                if dist > max_dist * 2 or dist < 2.0:
                    return False
        
        return True
    
    def get_core_residues(self) -> List[Dict]:
        """Get all residues that are part of the G-tetrad core."""
        tetrads = self.detect_tetrads()
        core_residues = []
        core_residue_nums = set()
        
        for tetrad in tetrads:
            for g in tetrad:
                if g['num'] not in core_residue_nums:
                    core_residues.append(g)
                    core_residue_nums.add(g['num'])
        
        return core_residues


class LoopIdentifier:
    """Identify loop regions in G-quadruplex structures."""
    
    def __init__(self, model: Dict, core_residues: List[Dict]):
        self.model = model
        self.core_residues = core_residues
        self.core_residue_nums = {r['num'] for r in core_residues}
        self.loops = []
        self.identify_loops()
    
    def identify_loops(self):
        """Identify loop regions between G-tetrad core residues."""
        all_residues = sorted(self.model['residues'], key=lambda x: x['num'])
        loop_start = None
        current_loop = []
        
        for residue in all_residues:
            if residue['num'] in self.core_residue_nums:
                # End of loop
                if current_loop:
                    self.loops.append({
                        'residues': current_loop,
                        'start_anchor': loop_start,
                        'end_anchor': residue
                    })
                    current_loop = []
                loop_start = residue
            else:
                # Part of loop
                if loop_start is not None:
                    current_loop.append(residue)
        
        # Handle loop at the end
        if current_loop and loop_start:
            # Find next core residue or end
            self.loops.append({
                'residues': current_loop,
                'start_anchor': loop_start,
                'end_anchor': None
            })
    
    def get_loops(self) -> List[Dict]:
        """Get all identified loops."""
        return self.loops


def calculate_rmsd(coords1: np.ndarray, coords2: np.ndarray) -> float:
    """Calculate RMSD between two sets of coordinates."""
    if coords1.shape != coords2.shape:
        raise ValueError("Coordinate arrays must have same shape")
    
    # Center coordinates
    coords1_centered = coords1 - np.mean(coords1, axis=0)
    coords2_centered = coords2 - np.mean(coords2, axis=0)
    
    # Calculate RMSD
    diff = coords1_centered - coords2_centered
    rmsd = np.sqrt(np.mean(np.sum(diff**2, axis=1)))
    
    return rmsd


def get_loop_atom_coords(loop: Dict) -> np.ndarray:
    """Extract all atom coordinates from a loop."""
    coords = []
    for residue in loop['residues']:
        for atom in residue['atoms']:
            coords.append(atom['coords'])
    return np.array(coords) if coords else np.array([])
