#!/usr/bin/env python3
"""
Benchmark sampling parameters for G4 Loop Modeler.
Compares different sampling numbers and perturbation scales.
Generates publication-quality figures.
"""

import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import seaborn as sns
from datetime import datetime
from typing import List, Dict, Tuple
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Set publication style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_context("paper", font_scale=1.4)
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['figure.dpi'] = 150

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
from g4_loop_modeler import (
    FragmentAssemblyModeler, LoopChain, calculate_rmsd
)


def calculate_pairwise_rmsd(conformations: List[Dict]) -> np.ndarray:
    """Calculate pairwise RMSD matrix between conformations."""
    n = len(conformations)
    rmsd_matrix = np.zeros((n, n))
    
    for i in range(n):
        for j in range(i+1, n):
            coords_i = conformations[i]['coords']
            coords_j = conformations[j]['coords']
            if coords_i.shape == coords_j.shape and len(coords_i) > 0:
                rmsd = calculate_rmsd(coords_i, coords_j)
                rmsd_matrix[i, j] = rmsd
                rmsd_matrix[j, i] = rmsd
    
    return rmsd_matrix


def calculate_diversity_metrics(conformations: List[Dict]) -> Dict:
    """Calculate diversity metrics for a set of conformations."""
    if len(conformations) < 2:
        return {
            'mean_pairwise_rmsd': 0.0,
            'median_pairwise_rmsd': 0.0,
            'max_pairwise_rmsd': 0.0,
            'min_pairwise_rmsd': 0.0,
            'std_pairwise_rmsd': 0.0,
            'n_conformations': len(conformations),
            'all_pairwise_rmsds': []
        }
    
    rmsd_matrix = calculate_pairwise_rmsd(conformations)
    
    # Get upper triangle values (excluding diagonal)
    upper_tri = rmsd_matrix[np.triu_indices(len(conformations), k=1)]
    
    return {
        'mean_pairwise_rmsd': float(np.mean(upper_tri)),
        'median_pairwise_rmsd': float(np.median(upper_tri)),
        'max_pairwise_rmsd': float(np.max(upper_tri)),
        'min_pairwise_rmsd': float(np.min(upper_tri)),
        'std_pairwise_rmsd': float(np.std(upper_tri)),
        'n_conformations': len(conformations),
        'all_pairwise_rmsds': upper_tri.tolist()
    }


def run_sampling_benchmark(pdb_file: str, sampling_numbers: List[int], 
                          n_output: int = 10, n_repeats: int = 3) -> Dict:
    """Run benchmark with different sampling numbers."""
    results = defaultdict(list)
    
    for n_samples in sampling_numbers:
        print(f"\n{'='*60}")
        print(f"Testing n_samples = {n_samples}")
        print(f"{'='*60}")
        
        for rep in range(n_repeats):
            print(f"  Repeat {rep+1}/{n_repeats}...")
            try:
                modeler = FragmentAssemblyModeler(
                    pdb_file, 
                    n_conformations=n_samples,
                    n_output=n_output,
                    rmsd_threshold=1.5
                )
                conformations = modeler.run()
                
                if conformations:
                    metrics = calculate_diversity_metrics(conformations)
                    metrics['n_samples'] = n_samples
                    metrics['repeat'] = rep
                    results[n_samples].append(metrics)
                    print(f"    Generated {len(conformations)} conformations, "
                          f"mean RMSD: {metrics['mean_pairwise_rmsd']:.2f} Å")
            except Exception as e:
                print(f"    Error: {e}")
    
    return dict(results)


def run_perturbation_benchmark(pdb_file: str, perturbation_scales: List[Tuple[float, float]],
                               n_samples: int = 500, n_output: int = 10, 
                               n_repeats: int = 3) -> Dict:
    """Run benchmark with different perturbation scales."""
    results = defaultdict(list)
    
    # We need to modify the modeler to use different perturbation scales
    # For now, we'll run with the default and note what scales were used
    
    for scale_min, scale_max in perturbation_scales:
        scale_name = f"{scale_min}-{scale_max}"
        print(f"\n{'='*60}")
        print(f"Testing perturbation scale = {scale_name}°")
        print(f"{'='*60}")
        
        for rep in range(n_repeats):
            print(f"  Repeat {rep+1}/{n_repeats}...")
            try:
                modeler = FragmentAssemblyModeler(
                    pdb_file, 
                    n_conformations=n_samples,
                    n_output=n_output,
                    rmsd_threshold=1.5
                )
                
                # Override the perturbation method dynamically
                original_generate = modeler._generate_conformation
                
                def modified_generate(use_minimization=True):
                    import random
                    all_loop_chains = []
                    total_score = 0.0
                    core_atoms = [a for r in modeler.core_residues for a in r.atoms]
                    
                    for loop_info in modeler.loop_info:
                        chain = modeler._create_loop_chain(loop_info)
                        if chain is None:
                            return None
                        
                        # Use the specified perturbation scale
                        scale = random.uniform(scale_min, scale_max)
                        chain.perturb_torsions(scale_deg=scale)
                        
                        closed = chain.close_loop_ccd(max_iterations=200, tolerance=0.5)
                        if not closed:
                            return None
                        
                        all_loop_chains.append(chain)
                    
                    # Check clashes
                    for chain in all_loop_chains:
                        severe_core = chain.check_clashes(core_atoms, min_dist=1.5)
                        if severe_core > 0:
                            return None
                        clashes = chain.check_clashes(core_atoms, min_dist=2.0)
                        if clashes > 8:
                            return None
                        total_score += clashes * 5
                        
                        severe_intra = chain.check_intra_loop_clashes(min_dist=1.5)
                        if severe_intra > 0:
                            return None
                        intra_clashes = chain.check_intra_loop_clashes(min_dist=2.0)
                        if intra_clashes > 3:
                            return None
                        total_score += intra_clashes * 10
                    
                    # Check inter-loop clashes
                    for i, chain1 in enumerate(all_loop_chains):
                        for j, chain2 in enumerate(all_loop_chains):
                            if i < j:
                                severe = chain1.check_clashes(chain2.atoms, min_dist=1.5)
                                if severe > 0:
                                    return None
                                clashes = chain1.check_clashes(chain2.atoms, min_dist=2.0)
                                if clashes > 3:
                                    return None
                                total_score += clashes * 5
                    
                    if total_score > modeler.energy_cutoff:
                        return None
                    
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
                
                modeler._generate_conformation = modified_generate
                conformations = modeler.run()
                
                if conformations:
                    metrics = calculate_diversity_metrics(conformations)
                    metrics['perturbation_scale'] = scale_name
                    metrics['scale_min'] = scale_min
                    metrics['scale_max'] = scale_max
                    metrics['repeat'] = rep
                    results[scale_name].append(metrics)
                    print(f"    Generated {len(conformations)} conformations, "
                          f"mean RMSD: {metrics['mean_pairwise_rmsd']:.2f} Å")
            except Exception as e:
                print(f"    Error: {e}")
    
    return dict(results)


def plot_sampling_comparison(results: Dict, output_dir: str, pdb_name: str):
    """Generate publication-quality plots for sampling comparison."""
    
    # Prepare data for plotting
    sampling_numbers = sorted(results.keys())
    mean_rmsds = []
    std_rmsds = []
    all_rmsds_by_n = []
    n_confs = []
    
    for n in sampling_numbers:
        reps = results[n]
        means = [r['mean_pairwise_rmsd'] for r in reps]
        mean_rmsds.append(np.mean(means))
        std_rmsds.append(np.std(means))
        n_confs.append(np.mean([r['n_conformations'] for r in reps]))
        
        # Collect all pairwise RMSDs for violin plot
        all_pairwise = []
        for r in reps:
            all_pairwise.extend(r['all_pairwise_rmsds'])
        all_rmsds_by_n.append(all_pairwise)
    
    # Create figure with multiple subplots
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. Line plot: Mean pairwise RMSD vs sampling number
    ax1 = axes[0, 0]
    ax1.errorbar(sampling_numbers, mean_rmsds, yerr=std_rmsds, 
                 marker='o', markersize=8, capsize=5, capthick=2,
                 linewidth=2, color='#2E86AB')
    ax1.set_xlabel('Number of Samples', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Mean Pairwise RMSD (Å)', fontsize=12, fontweight='bold')
    ax1.set_title('Diversity vs Sampling Number', fontsize=14, fontweight='bold')
    ax1.set_xscale('log')
    ax1.grid(True, alpha=0.3)
    
    # 2. Violin plot: Distribution of pairwise RMSDs
    ax2 = axes[0, 1]
    positions = range(len(sampling_numbers))
    parts = ax2.violinplot(all_rmsds_by_n, positions=positions, showmeans=True, showmedians=True)
    for pc in parts['bodies']:
        pc.set_facecolor('#A23B72')
        pc.set_alpha(0.7)
    ax2.set_xticks(positions)
    ax2.set_xticklabels([str(n) for n in sampling_numbers], rotation=45)
    ax2.set_xlabel('Number of Samples', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Pairwise RMSD (Å)', fontsize=12, fontweight='bold')
    ax2.set_title('RMSD Distribution by Sampling', fontsize=14, fontweight='bold')
    
    # 3. Bar plot: Number of valid conformations
    ax3 = axes[1, 0]
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(sampling_numbers)))
    bars = ax3.bar(range(len(sampling_numbers)), n_confs, color=colors, edgecolor='black', linewidth=1.2)
    ax3.set_xticks(range(len(sampling_numbers)))
    ax3.set_xticklabels([str(n) for n in sampling_numbers], rotation=45)
    ax3.set_xlabel('Number of Samples', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Valid Conformations', fontsize=12, fontweight='bold')
    ax3.set_title('Conformations Generated', fontsize=14, fontweight='bold')
    ax3.axhline(y=10, color='red', linestyle='--', linewidth=1.5, label='Target (10)')
    ax3.legend()
    
    # 4. Box plot comparison
    ax4 = axes[1, 1]
    bp = ax4.boxplot(all_rmsds_by_n, patch_artist=True)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax4.set_xticklabels([str(n) for n in sampling_numbers], rotation=45)
    ax4.set_xlabel('Number of Samples', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Pairwise RMSD (Å)', fontsize=12, fontweight='bold')
    ax4.set_title('RMSD Quartiles', fontsize=14, fontweight='bold')
    
    plt.suptitle(f'Sampling Benchmark: {pdb_name}', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    output_file = os.path.join(output_dir, f'{pdb_name}_sampling_benchmark.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(output_file.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Saved: {output_file}")
    return output_file


def plot_perturbation_comparison(results: Dict, output_dir: str, pdb_name: str):
    """Generate publication-quality plots for perturbation comparison."""
    
    # Prepare data
    scales = sorted(results.keys(), key=lambda x: float(x.split('-')[0]))
    mean_rmsds = []
    std_rmsds = []
    all_rmsds_by_scale = []
    n_confs = []
    acceptance_rates = []
    
    for scale in scales:
        reps = results[scale]
        means = [r['mean_pairwise_rmsd'] for r in reps]
        mean_rmsds.append(np.mean(means))
        std_rmsds.append(np.std(means))
        n_confs.append(np.mean([r['n_conformations'] for r in reps]))
        
        all_pairwise = []
        for r in reps:
            all_pairwise.extend(r['all_pairwise_rmsds'])
        all_rmsds_by_scale.append(all_pairwise)
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. Line plot: Mean RMSD vs perturbation scale
    ax1 = axes[0, 0]
    x_vals = [float(s.split('-')[0]) for s in scales]  # Use min scale value
    ax1.errorbar(x_vals, mean_rmsds, yerr=std_rmsds,
                 marker='s', markersize=8, capsize=5, capthick=2,
                 linewidth=2, color='#E94F37')
    ax1.set_xlabel('Perturbation Scale (min °)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Mean Pairwise RMSD (Å)', fontsize=12, fontweight='bold')
    ax1.set_title('Diversity vs Perturbation Scale', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # 2. Violin plot
    ax2 = axes[0, 1]
    positions = range(len(scales))
    parts = ax2.violinplot(all_rmsds_by_scale, positions=positions, showmeans=True, showmedians=True)
    for pc in parts['bodies']:
        pc.set_facecolor('#F6AE2D')
        pc.set_alpha(0.7)
    ax2.set_xticks(positions)
    ax2.set_xticklabels(scales, rotation=45, ha='right')
    ax2.set_xlabel('Perturbation Scale (°)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Pairwise RMSD (Å)', fontsize=12, fontweight='bold')
    ax2.set_title('RMSD Distribution by Perturbation', fontsize=14, fontweight='bold')
    
    # 3. Conformations vs scale
    ax3 = axes[1, 0]
    colors = plt.cm.plasma(np.linspace(0.2, 0.8, len(scales)))
    bars = ax3.bar(range(len(scales)), n_confs, color=colors, edgecolor='black', linewidth=1.2)
    ax3.set_xticks(range(len(scales)))
    ax3.set_xticklabels(scales, rotation=45, ha='right')
    ax3.set_xlabel('Perturbation Scale (°)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Valid Conformations', fontsize=12, fontweight='bold')
    ax3.set_title('Conformations vs Perturbation', fontsize=14, fontweight='bold')
    ax3.axhline(y=10, color='red', linestyle='--', linewidth=1.5, label='Target (10)')
    ax3.legend()
    
    # 4. Heatmap-style comparison
    ax4 = axes[1, 1]
    # Create a summary heatmap
    summary_data = np.array([mean_rmsds, n_confs]).T
    im = ax4.imshow(summary_data, aspect='auto', cmap='YlOrRd')
    ax4.set_yticks(range(len(scales)))
    ax4.set_yticklabels(scales)
    ax4.set_xticks([0, 1])
    ax4.set_xticklabels(['Mean RMSD', 'N Confs'])
    ax4.set_xlabel('Metric', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Perturbation Scale (°)', fontsize=12, fontweight='bold')
    ax4.set_title('Summary Heatmap', fontsize=14, fontweight='bold')
    plt.colorbar(im, ax=ax4, shrink=0.8)
    
    plt.suptitle(f'Perturbation Benchmark: {pdb_name}', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    output_file = os.path.join(output_dir, f'{pdb_name}_perturbation_benchmark.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(output_file.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Saved: {output_file}")
    return output_file


def plot_combined_summary(sampling_results: Dict, perturbation_results: Dict, 
                         output_dir: str, pdb_name: str):
    """Generate combined summary figure."""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Sampling summary
    ax1 = axes[0]
    sampling_numbers = sorted(sampling_results.keys())
    mean_rmsds = [np.mean([r['mean_pairwise_rmsd'] for r in sampling_results[n]]) 
                  for n in sampling_numbers]
    n_confs = [np.mean([r['n_conformations'] for r in sampling_results[n]]) 
               for n in sampling_numbers]
    
    ax1_twin = ax1.twinx()
    
    line1 = ax1.plot(sampling_numbers, mean_rmsds, 'o-', color='#2E86AB', 
                     linewidth=2.5, markersize=10, label='Mean RMSD')
    line2 = ax1_twin.plot(sampling_numbers, n_confs, 's--', color='#A23B72',
                          linewidth=2.5, markersize=10, label='N Conformations')
    
    ax1.set_xlabel('Number of Samples', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Mean Pairwise RMSD (Å)', fontsize=12, fontweight='bold', color='#2E86AB')
    ax1_twin.set_ylabel('Valid Conformations', fontsize=12, fontweight='bold', color='#A23B72')
    ax1.set_xscale('log')
    ax1.set_title('Sampling Number Effect', fontsize=14, fontweight='bold')
    ax1.tick_params(axis='y', labelcolor='#2E86AB')
    ax1_twin.tick_params(axis='y', labelcolor='#A23B72')
    
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='center right')
    ax1.grid(True, alpha=0.3)
    
    # Perturbation summary
    ax2 = axes[1]
    scales = sorted(perturbation_results.keys(), key=lambda x: float(x.split('-')[0]))
    mean_rmsds_p = [np.mean([r['mean_pairwise_rmsd'] for r in perturbation_results[s]]) 
                    for s in scales]
    n_confs_p = [np.mean([r['n_conformations'] for r in perturbation_results[s]]) 
                 for s in scales]
    
    ax2_twin = ax2.twinx()
    
    x_vals = range(len(scales))
    line3 = ax2.plot(x_vals, mean_rmsds_p, 'o-', color='#E94F37', 
                     linewidth=2.5, markersize=10, label='Mean RMSD')
    line4 = ax2_twin.plot(x_vals, n_confs_p, 's--', color='#F6AE2D',
                          linewidth=2.5, markersize=10, label='N Conformations')
    
    ax2.set_xticks(x_vals)
    ax2.set_xticklabels(scales, rotation=45, ha='right')
    ax2.set_xlabel('Perturbation Scale (°)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Mean Pairwise RMSD (Å)', fontsize=12, fontweight='bold', color='#E94F37')
    ax2_twin.set_ylabel('Valid Conformations', fontsize=12, fontweight='bold', color='#F6AE2D')
    ax2.set_title('Perturbation Scale Effect', fontsize=14, fontweight='bold')
    ax2.tick_params(axis='y', labelcolor='#E94F37')
    ax2_twin.tick_params(axis='y', labelcolor='#F6AE2D')
    
    lines = line3 + line4
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc='center right')
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(f'G4 Loop Modeler Benchmark Summary: {pdb_name}', 
                 fontsize=16, fontweight='bold', y=1.05)
    plt.tight_layout()
    
    output_file = os.path.join(output_dir, f'{pdb_name}_combined_summary.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(output_file.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Saved: {output_file}")
    return output_file


def main():
    print("="*70)
    print("G4 Loop Modeler Benchmarking Suite")
    print("="*70)
    print(f"Started at: {datetime.now()}")
    
    # Configuration
    OUTPUT_DIR = os.path.join(BASE_DIR, "benchmark_results")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Test PDB file
    PDB_FILE = "1KF1.pdb"
    PDB_NAME = "1KF1"
    
    # Sampling numbers to test
    SAMPLING_NUMBERS = [100, 500, 1000, 2000, 3000, 5000]
    
    # Perturbation scales to test (min, max) in degrees
    PERTURBATION_SCALES = [
        (2, 5),    # Very small
        (5, 10),   # Small
        (8, 15),   # Medium-small
        (10, 20),  # Medium
        (15, 25),  # Medium-large
        (20, 35),  # Large
        (30, 50),  # Very large
    ]
    
    N_REPEATS = 3  # Number of repeats for statistical significance
    
    # Run sampling benchmark
    print("\n" + "="*70)
    print("PART 1: SAMPLING NUMBER BENCHMARK")
    print("="*70)
    
    sampling_results = run_sampling_benchmark(
        PDB_FILE, 
        SAMPLING_NUMBERS, 
        n_output=10, 
        n_repeats=N_REPEATS
    )
    
    # Save results
    with open(os.path.join(OUTPUT_DIR, f'{PDB_NAME}_sampling_results.json'), 'w') as f:
        json.dump(sampling_results, f, indent=2)
    
    # Generate sampling plots
    plot_sampling_comparison(sampling_results, OUTPUT_DIR, PDB_NAME)
    
    # Run perturbation benchmark
    print("\n" + "="*70)
    print("PART 2: PERTURBATION SCALE BENCHMARK")
    print("="*70)
    
    perturbation_results = run_perturbation_benchmark(
        PDB_FILE,
        PERTURBATION_SCALES,
        n_samples=500,  # Fixed sampling for perturbation test
        n_output=10,
        n_repeats=N_REPEATS
    )
    
    # Save results
    with open(os.path.join(OUTPUT_DIR, f'{PDB_NAME}_perturbation_results.json'), 'w') as f:
        json.dump(perturbation_results, f, indent=2)
    
    # Generate perturbation plots
    plot_perturbation_comparison(perturbation_results, OUTPUT_DIR, PDB_NAME)
    
    # Generate combined summary
    print("\n" + "="*70)
    print("GENERATING COMBINED SUMMARY")
    print("="*70)
    
    plot_combined_summary(sampling_results, perturbation_results, OUTPUT_DIR, PDB_NAME)
    
    # Print summary statistics
    print("\n" + "="*70)
    print("BENCHMARK SUMMARY")
    print("="*70)
    
    print("\nSampling Number Results:")
    print(f"{'N Samples':>10} | {'Mean RMSD':>12} | {'Std':>8} | {'N Confs':>10}")
    print("-" * 50)
    for n in sorted(sampling_results.keys()):
        reps = sampling_results[n]
        mean_rmsd = np.mean([r['mean_pairwise_rmsd'] for r in reps])
        std_rmsd = np.std([r['mean_pairwise_rmsd'] for r in reps])
        n_confs = np.mean([r['n_conformations'] for r in reps])
        print(f"{n:>10} | {mean_rmsd:>12.3f} | {std_rmsd:>8.3f} | {n_confs:>10.1f}")
    
    print("\nPerturbation Scale Results:")
    print(f"{'Scale':>12} | {'Mean RMSD':>12} | {'Std':>8} | {'N Confs':>10}")
    print("-" * 50)
    for scale in sorted(perturbation_results.keys(), key=lambda x: float(x.split('-')[0])):
        reps = perturbation_results[scale]
        mean_rmsd = np.mean([r['mean_pairwise_rmsd'] for r in reps])
        std_rmsd = np.std([r['mean_pairwise_rmsd'] for r in reps])
        n_confs = np.mean([r['n_conformations'] for r in reps])
        print(f"{scale:>12} | {mean_rmsd:>12.3f} | {std_rmsd:>8.3f} | {n_confs:>10.1f}")
    
    print(f"\nCompleted at: {datetime.now()}")
    print(f"Results saved to: {os.path.abspath(OUTPUT_DIR)}/")


if __name__ == "__main__":
    main()
