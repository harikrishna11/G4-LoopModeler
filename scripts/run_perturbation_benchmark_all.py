#!/usr/bin/env python3
"""
Run perturbation benchmark for all G-quadruplex structures and create combined figures.
"""

import os
import sys
import json
import glob
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

from g4_loop_modeler import FragmentAssemblyModeler

# Perturbation scales to test
PERTURBATION_SCALES = [
    (2, 5),    # Very conservative
    (5, 10),   # Conservative
    (8, 15),   # Mild
    (10, 20),  # Moderate
    (15, 25),  # Standard
    (20, 35),  # Aggressive
    (30, 50)   # Very aggressive
]

N_REPEATS = 3  # Number of independent runs per scale
N_SAMPLES = 200  # Number of samples per run


def calculate_pairwise_rmsd(coords_list: List[np.ndarray]) -> Dict:
    """Calculate pairwise RMSD statistics for a list of conformations."""
    n = len(coords_list)
    if n < 2:
        return {
            'mean_pairwise_rmsd': 0.0,
            'median_pairwise_rmsd': 0.0,
            'max_pairwise_rmsd': 0.0,
            'min_pairwise_rmsd': 0.0,
            'std_pairwise_rmsd': 0.0,
            'n_conformations': n,
            'all_pairwise_rmsds': []
        }
    
    pairwise_rmsds = []
    for i in range(n):
        for j in range(i + 1, n):
            # Align and calculate RMSD
            c1 = coords_list[i]
            c2 = coords_list[j]
            
            # Ensure same number of atoms
            min_atoms = min(len(c1), len(c2))
            c1 = c1[:min_atoms]
            c2 = c2[:min_atoms]
            
            # Center coordinates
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
        'median_pairwise_rmsd': np.median(pairwise_rmsds),
        'max_pairwise_rmsd': np.max(pairwise_rmsds),
        'min_pairwise_rmsd': np.min(pairwise_rmsds),
        'std_pairwise_rmsd': np.std(pairwise_rmsds),
        'n_conformations': n,
        'all_pairwise_rmsds': pairwise_rmsds
    }


def run_perturbation_benchmark(pdb_file: str, perturbation_scale: Tuple[int, int], 
                                n_samples: int = 200) -> Dict:
    """Run a single perturbation benchmark."""
    try:
        modeler = FragmentAssemblyModeler(
            pdb_file, 
            n_conformations=n_samples,
            n_output=10,
            rmsd_threshold=1.5,
            perturbation_range=perturbation_scale
        )
        
        diverse, all_valid = modeler.run(return_all=True)
        
        if diverse:
            # Extract coordinates
            coords_list = []
            for conf in diverse:
                if 'loop_chains' in conf:
                    all_coords = []
                    for chain in conf['loop_chains']:
                        for res in chain.residues:
                            for atom in res.atoms:
                                all_coords.append(atom.coord)
                    if all_coords:
                        coords_list.append(np.array(all_coords))
            
            metrics = calculate_pairwise_rmsd(coords_list)
            metrics['n_all_valid'] = len(all_valid)
            metrics['acceptance_rate'] = len(all_valid) / n_samples
            return metrics
        else:
            return {
                'mean_pairwise_rmsd': 0.0,
                'n_conformations': 0,
                'n_all_valid': 0,
                'acceptance_rate': 0.0
            }
            
    except Exception as e:
        print(f"    Error: {str(e)[:50]}")
        return None


def run_all_perturbation_benchmarks():
    """Run perturbation benchmarks for all structures."""
    print("="*80)
    print("PERTURBATION BENCHMARK FOR ALL G-QUADRUPLEX STRUCTURES")
    print(f"Started: {datetime.now()}")
    print("="*80)
    
    # Find all PDB files
    pdb_files = sorted(glob.glob("*.pdb"))
    pdb_files = [f for f in pdb_files if not any(x in f.lower() for x in ['test', 'clean', 'minimized'])]
    
    print(f"\nFound {len(pdb_files)} PDB files:")
    for f in pdb_files:
        print(f"  - {f}")
    
    output_dir = os.path.join(BASE_DIR, "benchmark_results")
    os.makedirs(output_dir, exist_ok=True)
    
    all_results = {}
    
    for pdb_file in pdb_files:
        pdb_name = pdb_file.replace('.pdb', '')
        print(f"\n{'='*60}")
        print(f"Processing: {pdb_name}")
        print(f"{'='*60}")
        
        results = {}
        
        for scale_min, scale_max in PERTURBATION_SCALES:
            scale_key = f"{scale_min}-{scale_max}"
            print(f"\n  Scale {scale_key}°:")
            
            scale_results = []
            for repeat in range(N_REPEATS):
                print(f"    Repeat {repeat + 1}/{N_REPEATS}...", end=" ", flush=True)
                
                metrics = run_perturbation_benchmark(pdb_file, (scale_min, scale_max), N_SAMPLES)
                
                if metrics:
                    metrics['perturbation_scale'] = scale_key
                    metrics['scale_min'] = scale_min
                    metrics['scale_max'] = scale_max
                    metrics['repeat'] = repeat
                    scale_results.append(metrics)
                    print(f"RMSD={metrics['mean_pairwise_rmsd']:.2f}Å, n={metrics['n_conformations']}")
                else:
                    print("Failed")
            
            results[scale_key] = scale_results
        
        # Save individual results
        output_file = os.path.join(output_dir, f"{pdb_name}_perturbation_results.json")
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n  Saved: {output_file}")
        
        all_results[pdb_name] = results
    
    # Save combined results
    combined_file = os.path.join(output_dir, "all_perturbation_results.json")
    with open(combined_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved combined results: {combined_file}")
    
    print(f"\nCompleted: {datetime.now()}")
    
    return all_results


if __name__ == "__main__":
    results = run_all_perturbation_benchmarks()
