#!/usr/bin/env python3
"""
Simplified perturbation benchmark that generates conformations directly without mix-and-match.
"""

import os
import sys
import json
import glob
import random
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple, Optional

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

from g4_loop_modeler import FragmentAssemblyModeler

# Perturbation scales to test
PERTURBATION_SCALES = [
    (2, 5),
    (5, 10),
    (10, 15),
    (15, 20),
    (20, 25),
    (25, 30),
    (30, 40)
]

N_SAMPLES = 200
N_OUTPUT = 10


def calculate_rmsd(coords1: np.ndarray, coords2: np.ndarray) -> float:
    """Calculate RMSD between two coordinate sets after alignment."""
    # Ensure same length
    min_len = min(len(coords1), len(coords2))
    c1 = coords1[:min_len]
    c2 = coords2[:min_len]
    
    # Center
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
    return np.sqrt(np.mean(np.sum((c1_centered - c2_aligned) ** 2, axis=1)))


def generate_with_scale(modeler, scale_min: float, scale_max: float, n_samples: int) -> List[Dict]:
    """Generate conformations with a specific perturbation scale."""
    valid_conformations = []
    
    for i in range(n_samples):
        # Generate single conformation
        conf = generate_single_conformation(modeler, scale_min, scale_max)
        if conf is not None:
            valid_conformations.append(conf)
    
    return valid_conformations


def generate_single_conformation(modeler, scale_min: float, scale_max: float) -> Optional[Dict]:
    """Generate a single conformation with specific scale."""
    all_loop_chains = []
    all_coords = []
    
    for loop_info in modeler.loop_info:
        chain = modeler._create_loop_chain(loop_info)
        if chain is None:
            return None
        
        # Apply controlled perturbation
        scale = random.uniform(scale_min, scale_max)
        chain.perturb_torsions(scale_deg=scale)
        
        # Small rigid body perturbation
        rigid_scale = scale / 4.0
        chain.perturb_as_rigid_body(
            translation_scale=rigid_scale * 0.02,
            rotation_scale=rigid_scale * 0.25
        )
        
        # Close loop
        closed = chain.close_loop_ccd(max_iterations=200, tolerance=0.5)
        if not closed:
            return None
        
        all_loop_chains.append(chain)
        
        # Extract coordinates
        for res in chain.residues:
            for atom in res.atoms:
                all_coords.append(atom.coords.copy())
    
    if not all_coords:
        return None
    
    return {
        'loop_chains': all_loop_chains,
        'coords': np.array(all_coords),
        'scale': f"{scale_min}-{scale_max}"
    }


def select_diverse(conformations: List[Dict], n_select: int, threshold: float = 1.5) -> List[Dict]:
    """Select diverse conformations using greedy selection."""
    if not conformations or n_select <= 0:
        return []
    
    # Get coordinates
    coords_list = [c['coords'] for c in conformations if len(c['coords']) > 0]
    
    if len(coords_list) <= n_select:
        return conformations[:len(coords_list)]
    
    # Greedy selection
    selected_indices = [0]
    
    for _ in range(n_select - 1):
        best_idx = -1
        best_min_dist = -1
        
        for i, coords in enumerate(coords_list):
            if i in selected_indices:
                continue
            
            # Find minimum distance to selected
            min_dist = float('inf')
            for j in selected_indices:
                rmsd = calculate_rmsd(coords, coords_list[j])
                min_dist = min(min_dist, rmsd)
            
            if min_dist > best_min_dist:
                best_min_dist = min_dist
                best_idx = i
        
        if best_idx >= 0:
            selected_indices.append(best_idx)
    
    return [conformations[i] for i in selected_indices]


def calculate_metrics(conformations: List[Dict]) -> Dict:
    """Calculate diversity metrics for conformations."""
    if not conformations or len(conformations) < 2:
        return {
            'mean_pairwise_rmsd': 0.0,
            'std_pairwise_rmsd': 0.0,
            'max_pairwise_rmsd': 0.0,
            'n_conformations': len(conformations) if conformations else 0
        }
    
    coords_list = [c['coords'] for c in conformations if len(c['coords']) > 0]
    
    if len(coords_list) < 2:
        return {
            'mean_pairwise_rmsd': 0.0,
            'std_pairwise_rmsd': 0.0,
            'max_pairwise_rmsd': 0.0,
            'n_conformations': len(coords_list)
        }
    
    pairwise_rmsds = []
    for i in range(len(coords_list)):
        for j in range(i + 1, len(coords_list)):
            rmsd = calculate_rmsd(coords_list[i], coords_list[j])
            pairwise_rmsds.append(rmsd)
    
    return {
        'mean_pairwise_rmsd': float(np.mean(pairwise_rmsds)),
        'std_pairwise_rmsd': float(np.std(pairwise_rmsds)),
        'max_pairwise_rmsd': float(np.max(pairwise_rmsds)),
        'min_pairwise_rmsd': float(np.min(pairwise_rmsds)),
        'n_conformations': len(coords_list)
    }


def run_benchmark_for_structure(pdb_file: str) -> Dict:
    """Run perturbation benchmark for a single structure."""
    pdb_name = os.path.basename(pdb_file).replace('.pdb', '')
    print(f"\n{'='*60}")
    print(f"Processing: {pdb_name}")
    print(f"{'='*60}")
    
    try:
        modeler = FragmentAssemblyModeler(
            pdb_file,
            n_conformations=N_SAMPLES,
            n_output=N_OUTPUT,
            rmsd_threshold=1.5
        )
    except Exception as e:
        print(f"  Error initializing: {str(e)[:50]}")
        return {}
    
    results = {}
    
    for scale_min, scale_max in PERTURBATION_SCALES:
        scale_key = f"{scale_min}-{scale_max}"
        print(f"  Scale {scale_key}°...", end=" ", flush=True)
        
        try:
            # Generate conformations with specific scale
            all_confs = generate_with_scale(modeler, scale_min, scale_max, N_SAMPLES)
            
            if all_confs:
                # Select diverse subset
                diverse = select_diverse(all_confs, N_OUTPUT, threshold=1.5)
                
                # Calculate metrics
                metrics = calculate_metrics(diverse)
                metrics['n_all_valid'] = len(all_confs)
                metrics['acceptance_rate'] = len(all_confs) / N_SAMPLES
                metrics['scale'] = scale_key
                
                results[scale_key] = metrics
                print(f"RMSD={metrics['mean_pairwise_rmsd']:.2f}Å, "
                      f"n={metrics['n_conformations']}, "
                      f"accept={metrics['acceptance_rate']*100:.1f}%")
            else:
                print("No valid conformations")
                results[scale_key] = {
                    'mean_pairwise_rmsd': 0.0,
                    'n_conformations': 0,
                    'n_all_valid': 0,
                    'acceptance_rate': 0.0,
                    'scale': scale_key
                }
        except Exception as e:
            print(f"Error: {str(e)[:40]}")
            results[scale_key] = {
                'mean_pairwise_rmsd': 0.0,
                'n_conformations': 0,
                'error': str(e)[:50],
                'scale': scale_key
            }
    
    return results


def main():
    print("="*80)
    print("SIMPLIFIED PERTURBATION BENCHMARK")
    print(f"Started: {datetime.now()}")
    print("="*80)
    
    # Find PDB files
    pdb_files = sorted(glob.glob("*.pdb"))
    pdb_files = [f for f in pdb_files if not any(x in f.lower() for x in ['test', 'clean', 'minimized'])]
    
    print(f"\nFound {len(pdb_files)} PDB files")
    print(f"Perturbation scales: {[f'{s[0]}-{s[1]}' for s in PERTURBATION_SCALES]}")
    
    output_dir = os.path.join(BASE_DIR, "benchmark_results")
    os.makedirs(output_dir, exist_ok=True)
    
    all_results = {}
    
    for pdb_file in pdb_files:
        pdb_name = pdb_file.replace('.pdb', '')
        results = run_benchmark_for_structure(pdb_file)
        
        if results:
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
    main()
