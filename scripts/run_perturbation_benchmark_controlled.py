#!/usr/bin/env python3
"""
Run perturbation benchmark with controlled perturbation scales for all G-quadruplex structures.
This script patches the FragmentAssemblyModeler to use specific perturbation scales.
"""

import os
import sys
import json
import glob
import random
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple, Optional

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

from g4_loop_modeler import FragmentAssemblyModeler, LoopChain

# Perturbation scales to test (torsion angle range in degrees)
PERTURBATION_SCALES = [
    (2, 5),    # Very conservative
    (5, 10),   # Conservative
    (10, 15),  # Mild
    (15, 20),  # Moderate
    (20, 25),  # Standard
    (25, 30),  # Aggressive
    (30, 40)   # Very aggressive
]

N_SAMPLES = 300  # Number of samples per scale
N_OUTPUT = 10    # Number of diverse conformations to select


class PerturbationControlledModeler(FragmentAssemblyModeler):
    """Modified modeler with controlled perturbation scale."""
    
    def __init__(self, pdb_file: str, n_conformations: int = 1000,
                 n_output: int = 50, rmsd_threshold: float = 2.0,
                 perturbation_scale: Tuple[float, float] = (10, 20)):
        self.perturbation_min = perturbation_scale[0]
        self.perturbation_max = perturbation_scale[1]
        super().__init__(pdb_file, n_conformations, n_output, rmsd_threshold)
    
    def _generate_conformation(self, use_minimization: bool = True) -> Optional[Dict]:
        """Generate a single conformation with controlled perturbation."""
        all_loop_chains = []
        total_score = 0.0
        
        # Get all core atoms for clash detection
        core_atoms = [a for r in self.core_residues for a in r.atoms]
        
        # Use only torsion method with controlled scale for consistent results
        for loop_info in self.loop_info:
            chain = self._create_loop_chain(loop_info)
            if chain is None:
                return None
            
            # Apply controlled perturbation
            scale = random.uniform(self.perturbation_min, self.perturbation_max)
            chain.perturb_torsions(scale_deg=scale)
            
            # Also apply small rigid body perturbation scaled to torsion
            rigid_scale = scale / 3.0  # Proportional to torsion scale
            chain.perturb_as_rigid_body(
                translation_scale=rigid_scale * 0.03,
                rotation_scale=rigid_scale * 0.3
            )
            
            # Close loop with CCD
            closed = chain.close_loop_ccd(max_iterations=200, tolerance=0.5)
            if not closed:
                return None
            
            all_loop_chains.append(chain)
        
        # Skip minimization for speed in benchmark
        minimized_energy = 0.0
        
        # Extract coordinates for all loop atoms
        all_coords = []
        for chain in all_loop_chains:
            for res in chain.residues:
                for atom in res.atoms:
                    all_coords.append(atom.coords)
        
        return {
            'loop_chains': all_loop_chains,
            'coords': np.array(all_coords) if all_coords else np.array([]),
            'energy': total_score + minimized_energy,
            'method': f'torsion_{self.perturbation_min}-{self.perturbation_max}'
        }


def calculate_pairwise_rmsd(conformations: List[Dict]) -> Dict:
    """Calculate pairwise RMSD statistics."""
    if not conformations or len(conformations) < 2:
        return {
            'mean_pairwise_rmsd': 0.0,
            'std_pairwise_rmsd': 0.0,
            'max_pairwise_rmsd': 0.0,
            'n_conformations': len(conformations) if conformations else 0
        }
    
    # Extract coordinates
    coords_list = []
    for conf in conformations:
        if 'loop_chains' in conf:
            all_coords = []
            for chain in conf['loop_chains']:
                for res in chain.residues:
                    for atom in res.atoms:
                        all_coords.append(atom.coords)
            if all_coords:
                coords_list.append(np.array(all_coords))
    
    if len(coords_list) < 2:
        return {
            'mean_pairwise_rmsd': 0.0,
            'std_pairwise_rmsd': 0.0,
            'max_pairwise_rmsd': 0.0,
            'n_conformations': len(coords_list)
        }
    
    # Calculate pairwise RMSDs
    pairwise_rmsds = []
    for i in range(len(coords_list)):
        for j in range(i + 1, len(coords_list)):
            c1 = coords_list[i]
            c2 = coords_list[j]
            
            # Ensure same number of atoms
            min_atoms = min(len(c1), len(c2))
            c1 = c1[:min_atoms]
            c2 = c2[:min_atoms]
            
            # Center and align
            c1_centered = c1 - np.mean(c1, axis=0)
            c2_centered = c2 - np.mean(c2, axis=0)
            
            # Kabsch alignment
            H = c1_centered.T @ c2_centered
            U, S, Vt = np.linalg.svd(H)
            R = Vt.T @ U.T
            if np.linalg.det(R) < 0:
                Vt[-1, :] *= -1
                R = Vt.T @ U.T
            
            c2_aligned = c2_centered @ R
            rmsd = np.sqrt(np.mean(np.sum((c1_centered - c2_aligned) ** 2, axis=1)))
            pairwise_rmsds.append(rmsd)
    
    return {
        'mean_pairwise_rmsd': np.mean(pairwise_rmsds),
        'std_pairwise_rmsd': np.std(pairwise_rmsds),
        'max_pairwise_rmsd': np.max(pairwise_rmsds),
        'min_pairwise_rmsd': np.min(pairwise_rmsds),
        'n_conformations': len(coords_list),
        'n_pairwise': len(pairwise_rmsds)
    }


def run_perturbation_benchmark(pdb_file: str, scale: Tuple[float, float]) -> Dict:
    """Run benchmark for a single perturbation scale."""
    try:
        modeler = PerturbationControlledModeler(
            pdb_file,
            n_conformations=N_SAMPLES,
            n_output=N_OUTPUT,
            rmsd_threshold=1.5,
            perturbation_scale=scale
        )
        
        diverse, all_valid = modeler.run(return_all=True)
        
        if diverse:
            metrics = calculate_pairwise_rmsd(diverse)
            metrics['n_all_valid'] = len(all_valid)
            metrics['acceptance_rate'] = len(all_valid) / N_SAMPLES
            metrics['scale'] = f"{scale[0]}-{scale[1]}"
            return metrics
        else:
            return {
                'mean_pairwise_rmsd': 0.0,
                'n_conformations': 0,
                'n_all_valid': 0,
                'acceptance_rate': 0.0,
                'scale': f"{scale[0]}-{scale[1]}"
            }
    except Exception as e:
        print(f"      Error: {str(e)[:40]}")
        return None


def main():
    print("="*80)
    print("PERTURBATION BENCHMARK WITH CONTROLLED SCALES")
    print(f"Started: {datetime.now()}")
    print("="*80)
    
    # Find all PDB files
    pdb_files = sorted(glob.glob("*.pdb"))
    pdb_files = [f for f in pdb_files if not any(x in f.lower() for x in ['test', 'clean', 'minimized'])]
    
    print(f"\nFound {len(pdb_files)} PDB files")
    print(f"Perturbation scales: {PERTURBATION_SCALES}")
    print(f"Samples per scale: {N_SAMPLES}")
    
    output_dir = os.path.join(BASE_DIR, "benchmark_results")
    os.makedirs(output_dir, exist_ok=True)
    
    all_results = {}
    
    for pdb_file in pdb_files:
        pdb_name = pdb_file.replace('.pdb', '')
        print(f"\n{'='*60}")
        print(f"Processing: {pdb_name}")
        print(f"{'='*60}")
        
        results = {}
        
        for scale in PERTURBATION_SCALES:
            scale_key = f"{scale[0]}-{scale[1]}"
            print(f"  Scale {scale_key}°...", end=" ", flush=True)
            
            metrics = run_perturbation_benchmark(pdb_file, scale)
            
            if metrics:
                results[scale_key] = metrics
                print(f"RMSD={metrics['mean_pairwise_rmsd']:.2f}Å, "
                      f"n={metrics['n_conformations']}, "
                      f"accept={metrics['acceptance_rate']*100:.1f}%")
            else:
                print("Failed")
        
        all_results[pdb_name] = results
        
        # Save individual results
        output_file = os.path.join(output_dir, f"{pdb_name}_perturbation_benchmark.json")
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
    
    # Save combined results
    combined_file = os.path.join(output_dir, "all_perturbation_benchmark.json")
    with open(combined_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n{'='*80}")
    print(f"Completed: {datetime.now()}")
    print(f"Results saved to: {combined_file}")
    print(f"{'='*80}")
    
    return all_results


if __name__ == "__main__":
    results = main()
