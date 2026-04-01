#!/usr/bin/env python3
"""
Comprehensive Benchmark for G4 Loop Modeler with Extended Metrics.
Generates output PDB files and publication-quality figures.
"""

import os
import sys
import json
import glob
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
from datetime import datetime
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.stats import entropy
import warnings
warnings.filterwarnings('ignore')

# Set publication style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_context("paper", font_scale=1.2)
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
from g4_loop_modeler import (
    FragmentAssemblyModeler, calculate_rmsd, Residue, Atom
)


# Color palette for structures
STRUCTURE_COLORS = {
    '143D': '#E63946',
    '1KF1': '#2A9D8F',
    '1XAV': '#E9C46A',
    '2HY9': '#8338EC',
    '2JPZ': '#FF006E',
    '2L7V': '#264653',
    '2LBY': '#F4A261',
    '3IBK': '#A855F7',
    '5MBR': '#06B6D4',
    '6KFJ': '#84CC16',
    '6ZL9': '#FB923C',
    '7CV3': '#14B8A6'
}


def calculate_pairwise_rmsd(conformations: List[Dict]) -> np.ndarray:
    """Calculate pairwise RMSD matrix."""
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


def calculate_radius_of_gyration(coords: np.ndarray) -> float:
    """Calculate radius of gyration for a set of coordinates."""
    if len(coords) == 0:
        return 0.0
    center = np.mean(coords, axis=0)
    distances = np.sqrt(np.sum((coords - center)**2, axis=1))
    return np.sqrt(np.mean(distances**2))


def calculate_end_to_end_distance(coords: np.ndarray) -> float:
    """Calculate end-to-end distance."""
    if len(coords) < 2:
        return 0.0
    return np.linalg.norm(coords[-1] - coords[0])


def calculate_max_span(coords: np.ndarray) -> float:
    """Calculate maximum span (largest pairwise distance)."""
    if len(coords) < 2:
        return 0.0
    distances = pdist(coords)
    return np.max(distances) if len(distances) > 0 else 0.0


def calculate_asphericity(coords: np.ndarray) -> float:
    """Calculate asphericity from gyration tensor."""
    if len(coords) < 3:
        return 0.0
    
    center = np.mean(coords, axis=0)
    centered = coords - center
    
    # Gyration tensor
    S = np.dot(centered.T, centered) / len(coords)
    eigenvalues = np.linalg.eigvalsh(S)
    eigenvalues = np.sort(eigenvalues)[::-1]
    
    # Asphericity
    lambda_avg = np.mean(eigenvalues)
    if lambda_avg == 0:
        return 0.0
    
    asphericity = eigenvalues[0] - 0.5 * (eigenvalues[1] + eigenvalues[2])
    return asphericity / (lambda_avg * 1.5)


def calculate_conformational_entropy(rmsd_matrix: np.ndarray, n_bins: int = 20) -> float:
    """Estimate conformational entropy from RMSD distribution."""
    upper_tri = rmsd_matrix[np.triu_indices(len(rmsd_matrix), k=1)]
    if len(upper_tri) == 0:
        return 0.0
    
    # Create histogram and calculate entropy
    hist, _ = np.histogram(upper_tri, bins=n_bins, density=True)
    hist = hist[hist > 0]  # Remove zeros
    return entropy(hist)


def calculate_cluster_metrics(conformations: List[Dict], rmsd_threshold: float = 1.5) -> Dict:
    """Calculate clustering-based metrics."""
    if len(conformations) < 2:
        return {'n_clusters': 1, 'cluster_sizes': [len(conformations)], 'silhouette': 0.0}
    
    rmsd_matrix = calculate_pairwise_rmsd(conformations)
    
    # Hierarchical clustering
    condensed = squareform(rmsd_matrix)
    Z = linkage(condensed, method='average')
    clusters = fcluster(Z, t=rmsd_threshold, criterion='distance')
    
    unique_clusters = np.unique(clusters)
    cluster_sizes = [np.sum(clusters == c) for c in unique_clusters]
    
    return {
        'n_clusters': len(unique_clusters),
        'cluster_sizes': cluster_sizes,
        'largest_cluster_fraction': max(cluster_sizes) / len(conformations)
    }


def calculate_flexibility_metrics(conformations: List[Dict]) -> Dict:
    """Calculate comprehensive flexibility metrics for loop modeling."""
    if len(conformations) < 2:
        return {}
    
    rmsd_matrix = calculate_pairwise_rmsd(conformations)
    upper_tri = rmsd_matrix[np.triu_indices(len(rmsd_matrix), k=1)]
    
    # Per-conformation metrics
    rg_values = [calculate_radius_of_gyration(c['coords']) for c in conformations]
    e2e_values = [calculate_end_to_end_distance(c['coords']) for c in conformations]
    span_values = [calculate_max_span(c['coords']) for c in conformations]
    asph_values = [calculate_asphericity(c['coords']) for c in conformations]
    energy_values = [c.get('energy', 0.0) for c in conformations]
    
    # Cluster metrics
    cluster_metrics = calculate_cluster_metrics(conformations)
    
    return {
        # RMSD metrics
        'mean_pairwise_rmsd': float(np.mean(upper_tri)) if len(upper_tri) > 0 else 0.0,
        'median_pairwise_rmsd': float(np.median(upper_tri)) if len(upper_tri) > 0 else 0.0,
        'std_pairwise_rmsd': float(np.std(upper_tri)) if len(upper_tri) > 0 else 0.0,
        'max_pairwise_rmsd': float(np.max(upper_tri)) if len(upper_tri) > 0 else 0.0,
        'min_pairwise_rmsd': float(np.min(upper_tri)) if len(upper_tri) > 0 else 0.0,
        'all_pairwise_rmsds': upper_tri.tolist() if len(upper_tri) > 0 else [],
        
        # Radius of gyration
        'mean_rg': float(np.mean(rg_values)),
        'std_rg': float(np.std(rg_values)),
        'rg_range': float(np.max(rg_values) - np.min(rg_values)),
        
        # End-to-end distance
        'mean_e2e': float(np.mean(e2e_values)),
        'std_e2e': float(np.std(e2e_values)),
        'e2e_range': float(np.max(e2e_values) - np.min(e2e_values)),
        
        # Maximum span
        'mean_span': float(np.mean(span_values)),
        'std_span': float(np.std(span_values)),
        
        # Asphericity
        'mean_asphericity': float(np.mean(asph_values)),
        'std_asphericity': float(np.std(asph_values)),
        
        # Energy
        'mean_energy': float(np.mean(energy_values)),
        'std_energy': float(np.std(energy_values)),
        'min_energy': float(np.min(energy_values)),
        'max_energy': float(np.max(energy_values)),
        
        # Conformational entropy
        'conf_entropy': calculate_conformational_entropy(rmsd_matrix),
        
        # Cluster metrics
        'n_clusters': cluster_metrics['n_clusters'],
        'cluster_sizes': cluster_metrics['cluster_sizes'],
        'largest_cluster_fraction': cluster_metrics['largest_cluster_fraction'],
        
        # Count
        'n_conformations': len(conformations)
    }


def save_ensemble_pdb(pdb_name: str, conformations: List[Dict], output_dir: str, 
                      modeler: 'FragmentAssemblyModeler') -> List[str]:
    """Save ensemble conformations as PDB files."""
    pdb_output_dir = os.path.join(output_dir, pdb_name)
    os.makedirs(pdb_output_dir, exist_ok=True)
    
    saved_files = []
    
    # Get all residues from modeler
    all_residues = list(modeler.all_residues)
    
    for i, conf in enumerate(conformations):
        output_file = os.path.join(pdb_output_dir, f'{pdb_name}_ensemble_{i+1:03d}.pdb')
        
        # Create modified residue map from loop chains
        modified_map = {}
        if 'loop_chains' in conf:
            for chain in conf['loop_chains']:
                for res in chain.residues:
                    modified_map[res.num] = res
        
        with open(output_file, 'w') as f:
            # Header
            f.write(f"REMARK   Generated by G4 Loop Modeler\n")
            f.write(f"REMARK   Structure: {pdb_name}\n")
            f.write(f"REMARK   Conformation: {i+1}\n")
            f.write(f"REMARK   Energy: {conf.get('energy', 0.0):.2f}\n")
            f.write(f"MODEL     {i+1:4d}\n")
            
            atom_num = 1
            for res in sorted(all_residues, key=lambda r: r.num):
                is_loop = res.num in modified_map
                source_res = modified_map.get(res.num, res)
                b_factor = 50.0 if is_loop else 0.0
                
                # Filter hydrogens
                atoms_to_write = [a for a in source_res.atoms if not a.name.strip().startswith('H')]
                
                for atom in atoms_to_write:
                    atom_name_raw = atom.name.strip()
                    element = atom.element.strip().upper() if atom.element else ''
                    if not element:
                        if atom_name_raw[0] in 'CNOPS':
                            element = atom_name_raw[0]
                        else:
                            element = 'C'
                    
                    # Format atom name
                    if len(atom_name_raw) == 1:
                        atom_name_pdb = f" {atom_name_raw}  "
                    elif len(atom_name_raw) == 2:
                        atom_name_pdb = f" {atom_name_raw} "
                    elif len(atom_name_raw) == 3:
                        atom_name_pdb = f" {atom_name_raw}"
                    else:
                        atom_name_pdb = atom_name_raw[:4]
                    
                    line = (f"ATOM  {atom_num:5d} {atom_name_pdb:4s}"
                           f" {source_res.name:>3s} A{source_res.num:4d}    "
                           f"{atom.coords[0]:8.3f}{atom.coords[1]:8.3f}{atom.coords[2]:8.3f}"
                           f"  1.00{b_factor:6.2f}          {element:>2s}\n")
                    f.write(line)
                    atom_num += 1
            
            f.write("TER\n")
            f.write("ENDMDL\n")
        
        saved_files.append(output_file)
    
    return saved_files


def run_comprehensive_benchmark(pdb_file: str, sampling_numbers: List[int],
                                output_dir: str, n_output: int = 10) -> Dict:
    """Run comprehensive benchmark for a single structure."""
    pdb_name = os.path.basename(pdb_file).replace('.pdb', '')
    
    results = {
        'pdb_name': pdb_name,
        'pdb_file': pdb_file,
        'timestamp': datetime.now().isoformat(),
        'sampling_results': {},
        'best_conformations': None,
        'output_files': []
    }
    
    best_conformations = None
    best_modeler = None
    best_n = 0
    
    # Run sampling benchmark
    for n_samples in sampling_numbers:
        print(f"    n={n_samples}...", end=" ", flush=True)
        try:
            modeler = FragmentAssemblyModeler(
                pdb_file, n_conformations=n_samples, n_output=n_output, 
                rmsd_threshold=1.5
            )
            conformations = modeler.run()
            
            if conformations:
                metrics = calculate_flexibility_metrics(conformations)
                metrics['n_samples'] = n_samples
                results['sampling_results'][n_samples] = metrics
                
                print(f"{len(conformations)} confs, RMSD={metrics['mean_pairwise_rmsd']:.2f}Å, "
                      f"Rg={metrics['mean_rg']:.2f}Å, clusters={metrics['n_clusters']}")
                
                # Keep best (most diverse) conformations
                if best_conformations is None or metrics['mean_pairwise_rmsd'] > \
                   results['sampling_results'].get(best_n, {}).get('mean_pairwise_rmsd', 0):
                    best_conformations = conformations
                    best_modeler = modeler
                    best_n = n_samples
            else:
                print("0 conformations")
                
        except Exception as e:
            print(f"Error: {str(e)[:50]}")
    
    # Save best ensemble as PDB files
    if best_conformations and best_modeler:
        pdb_output_dir = os.path.join(output_dir, 'ensembles')
        os.makedirs(pdb_output_dir, exist_ok=True)
        saved_files = save_ensemble_pdb(pdb_name, best_conformations, pdb_output_dir, best_modeler)
        results['output_files'] = saved_files
        results['best_n_samples'] = best_n
        print(f"    Saved {len(saved_files)} PDB files to {pdb_output_dir}/{pdb_name}/")
    
    return results


def plot_individual_benchmark(results: Dict, output_dir: str):
    """Generate benchmark plots for individual structure."""
    pdb_name = results['pdb_name']
    sampling_data = results['sampling_results']
    
    if not sampling_data:
        return
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    n_samples = sorted(sampling_data.keys())
    
    # 1. RMSD metrics
    ax1 = axes[0, 0]
    mean_rmsds = [sampling_data[n]['mean_pairwise_rmsd'] for n in n_samples]
    std_rmsds = [sampling_data[n]['std_pairwise_rmsd'] for n in n_samples]
    ax1.errorbar(n_samples, mean_rmsds, yerr=std_rmsds, marker='o', capsize=5, 
                 linewidth=2, color='#2E86AB', markersize=8)
    ax1.set_xlabel('Number of Samples', fontweight='bold')
    ax1.set_ylabel('Mean Pairwise RMSD (Å)', fontweight='bold')
    ax1.set_title('A. Conformational Diversity', fontweight='bold')
    ax1.set_xscale('log')
    ax1.grid(True, alpha=0.3)
    
    # 2. Radius of Gyration
    ax2 = axes[0, 1]
    mean_rg = [sampling_data[n]['mean_rg'] for n in n_samples]
    std_rg = [sampling_data[n]['std_rg'] for n in n_samples]
    ax2.errorbar(n_samples, mean_rg, yerr=std_rg, marker='s', capsize=5,
                 linewidth=2, color='#E94F37', markersize=8)
    ax2.set_xlabel('Number of Samples', fontweight='bold')
    ax2.set_ylabel('Radius of Gyration (Å)', fontweight='bold')
    ax2.set_title('B. Loop Compactness', fontweight='bold')
    ax2.set_xscale('log')
    ax2.grid(True, alpha=0.3)
    
    # 3. Number of clusters
    ax3 = axes[0, 2]
    n_clusters = [sampling_data[n]['n_clusters'] for n in n_samples]
    ax3.plot(n_samples, n_clusters, marker='D', linewidth=2, color='#A23B72', markersize=8)
    ax3.set_xlabel('Number of Samples', fontweight='bold')
    ax3.set_ylabel('Number of Clusters', fontweight='bold')
    ax3.set_title('C. Distinct Conformational States', fontweight='bold')
    ax3.set_xscale('log')
    ax3.grid(True, alpha=0.3)
    
    # 4. Energy distribution
    ax4 = axes[1, 0]
    mean_energy = [sampling_data[n]['mean_energy'] for n in n_samples]
    std_energy = [sampling_data[n]['std_energy'] for n in n_samples]
    ax4.errorbar(n_samples, mean_energy, yerr=std_energy, marker='^', capsize=5,
                 linewidth=2, color='#F6AE2D', markersize=8)
    ax4.set_xlabel('Number of Samples', fontweight='bold')
    ax4.set_ylabel('Mean Energy Score', fontweight='bold')
    ax4.set_title('D. Energy Distribution', fontweight='bold')
    ax4.set_xscale('log')
    ax4.grid(True, alpha=0.3)
    
    # 5. Conformational Entropy
    ax5 = axes[1, 1]
    conf_entropy = [sampling_data[n]['conf_entropy'] for n in n_samples]
    ax5.plot(n_samples, conf_entropy, marker='p', linewidth=2, color='#06B6D4', markersize=8)
    ax5.set_xlabel('Number of Samples', fontweight='bold')
    ax5.set_ylabel('Conformational Entropy', fontweight='bold')
    ax5.set_title('E. Sampling Diversity', fontweight='bold')
    ax5.set_xscale('log')
    ax5.grid(True, alpha=0.3)
    
    # 6. Violin plot of RMSD distribution (best sampling)
    ax6 = axes[1, 2]
    violin_data = []
    violin_labels = []
    for n in n_samples:
        rmsds = sampling_data[n]['all_pairwise_rmsds']
        if rmsds:
            violin_data.append(rmsds)
            violin_labels.append(str(n))
    
    if violin_data:
        parts = ax6.violinplot(violin_data, showmeans=True, showmedians=True)
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(violin_data)))
        for pc, color in zip(parts['bodies'], colors):
            pc.set_facecolor(color)
            pc.set_alpha(0.7)
        ax6.set_xticks(range(1, len(violin_labels) + 1))
        ax6.set_xticklabels(violin_labels, rotation=45)
    ax6.set_xlabel('Number of Samples', fontweight='bold')
    ax6.set_ylabel('Pairwise RMSD (Å)', fontweight='bold')
    ax6.set_title('F. RMSD Distribution', fontweight='bold')
    
    plt.suptitle(f'G4 Loop Modeler Benchmark: {pdb_name}', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    output_file = os.path.join(output_dir, f'{pdb_name}_benchmark.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(output_file.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_file}")


def plot_comprehensive_comparison(all_results: Dict, output_dir: str):
    """Generate comprehensive comparison across all structures."""
    
    structures = sorted(all_results.keys())
    
    # Collect all sampling numbers
    all_n_samples = set()
    for results in all_results.values():
        if 'sampling_results' in results:
            all_n_samples.update(results['sampling_results'].keys())
    all_n_samples = sorted(all_n_samples)
    
    # Figure 1: Main comparison (4 panels)
    fig1, axes1 = plt.subplots(2, 2, figsize=(14, 12))
    
    # 1a. Mean RMSD vs Sampling
    ax = axes1[0, 0]
    for pdb_name in structures:
        results = all_results[pdb_name]
        if 'sampling_results' not in results:
            continue
        sampling_data = results['sampling_results']
        n_samples = sorted(sampling_data.keys())
        mean_rmsds = [sampling_data[n]['mean_pairwise_rmsd'] for n in n_samples]
        color = STRUCTURE_COLORS.get(pdb_name, '#666666')
        ax.plot(n_samples, mean_rmsds, 'o-', label=pdb_name, color=color, linewidth=2, markersize=6)
    
    ax.set_xlabel('Number of Samples', fontsize=12, fontweight='bold')
    ax.set_ylabel('Mean Pairwise RMSD (Å)', fontsize=12, fontweight='bold')
    ax.set_title('A. Conformational Diversity', fontsize=14, fontweight='bold')
    ax.set_xscale('log')
    ax.legend(loc='best', fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    
    # 1b. Radius of Gyration
    ax = axes1[0, 1]
    for pdb_name in structures:
        results = all_results[pdb_name]
        if 'sampling_results' not in results:
            continue
        sampling_data = results['sampling_results']
        n_samples = sorted(sampling_data.keys())
        mean_rg = [sampling_data[n]['mean_rg'] for n in n_samples]
        color = STRUCTURE_COLORS.get(pdb_name, '#666666')
        ax.plot(n_samples, mean_rg, 's-', label=pdb_name, color=color, linewidth=2, markersize=6)
    
    ax.set_xlabel('Number of Samples', fontsize=12, fontweight='bold')
    ax.set_ylabel('Mean Radius of Gyration (Å)', fontsize=12, fontweight='bold')
    ax.set_title('B. Loop Compactness', fontsize=14, fontweight='bold')
    ax.set_xscale('log')
    ax.legend(loc='best', fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    
    # 1c. Number of clusters
    ax = axes1[1, 0]
    for pdb_name in structures:
        results = all_results[pdb_name]
        if 'sampling_results' not in results:
            continue
        sampling_data = results['sampling_results']
        n_samples = sorted(sampling_data.keys())
        n_clusters = [sampling_data[n]['n_clusters'] for n in n_samples]
        color = STRUCTURE_COLORS.get(pdb_name, '#666666')
        ax.plot(n_samples, n_clusters, 'D-', label=pdb_name, color=color, linewidth=2, markersize=6)
    
    ax.set_xlabel('Number of Samples', fontsize=12, fontweight='bold')
    ax.set_ylabel('Number of Clusters', fontsize=12, fontweight='bold')
    ax.set_title('C. Distinct Conformational States', fontsize=14, fontweight='bold')
    ax.set_xscale('log')
    ax.legend(loc='best', fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    
    # 1d. Conformational Entropy
    ax = axes1[1, 1]
    for pdb_name in structures:
        results = all_results[pdb_name]
        if 'sampling_results' not in results:
            continue
        sampling_data = results['sampling_results']
        n_samples = sorted(sampling_data.keys())
        conf_entropy = [sampling_data[n]['conf_entropy'] for n in n_samples]
        color = STRUCTURE_COLORS.get(pdb_name, '#666666')
        ax.plot(n_samples, conf_entropy, '^-', label=pdb_name, color=color, linewidth=2, markersize=6)
    
    ax.set_xlabel('Number of Samples', fontsize=12, fontweight='bold')
    ax.set_ylabel('Conformational Entropy', fontsize=12, fontweight='bold')
    ax.set_title('D. Sampling Efficiency', fontsize=14, fontweight='bold')
    ax.set_xscale('log')
    ax.legend(loc='best', fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    
    plt.suptitle('G4 Loop Modeler: Comprehensive Benchmark Comparison', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    output_file = os.path.join(output_dir, 'all_structures_comparison.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(output_file.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_file}")
    
    # Figure 2: Heatmaps
    fig2, axes2 = plt.subplots(2, 2, figsize=(16, 14))
    
    # 2a. Mean RMSD heatmap
    ax = axes2[0, 0]
    heatmap_data = []
    for pdb_name in structures:
        results = all_results[pdb_name]
        row = []
        for n in all_n_samples:
            if 'sampling_results' in results and n in results['sampling_results']:
                row.append(results['sampling_results'][n]['mean_pairwise_rmsd'])
            else:
                row.append(np.nan)
        heatmap_data.append(row)
    
    heatmap_data = np.array(heatmap_data)
    im = ax.imshow(heatmap_data, aspect='auto', cmap='YlOrRd')
    ax.set_xticks(range(len(all_n_samples)))
    ax.set_xticklabels([str(n) for n in all_n_samples], rotation=45)
    ax.set_yticks(range(len(structures)))
    ax.set_yticklabels(structures)
    ax.set_xlabel('Number of Samples', fontweight='bold')
    ax.set_ylabel('Structure', fontweight='bold')
    ax.set_title('A. Mean Pairwise RMSD (Å)', fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.8)
    
    for i in range(len(structures)):
        for j in range(len(all_n_samples)):
            if not np.isnan(heatmap_data[i, j]):
                ax.text(j, i, f'{heatmap_data[i, j]:.1f}', ha='center', va='center', 
                       fontsize=7, color='black' if heatmap_data[i, j] < 2 else 'white')
    
    # 2b. Radius of Gyration heatmap
    ax = axes2[0, 1]
    heatmap_data = []
    for pdb_name in structures:
        results = all_results[pdb_name]
        row = []
        for n in all_n_samples:
            if 'sampling_results' in results and n in results['sampling_results']:
                row.append(results['sampling_results'][n]['mean_rg'])
            else:
                row.append(np.nan)
        heatmap_data.append(row)
    
    heatmap_data = np.array(heatmap_data)
    im = ax.imshow(heatmap_data, aspect='auto', cmap='YlGnBu')
    ax.set_xticks(range(len(all_n_samples)))
    ax.set_xticklabels([str(n) for n in all_n_samples], rotation=45)
    ax.set_yticks(range(len(structures)))
    ax.set_yticklabels(structures)
    ax.set_xlabel('Number of Samples', fontweight='bold')
    ax.set_ylabel('Structure', fontweight='bold')
    ax.set_title('B. Mean Radius of Gyration (Å)', fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.8)
    
    for i in range(len(structures)):
        for j in range(len(all_n_samples)):
            if not np.isnan(heatmap_data[i, j]):
                ax.text(j, i, f'{heatmap_data[i, j]:.1f}', ha='center', va='center', 
                       fontsize=7, color='black' if heatmap_data[i, j] < 6 else 'white')
    
    # 2c. Number of clusters heatmap
    ax = axes2[1, 0]
    heatmap_data = []
    for pdb_name in structures:
        results = all_results[pdb_name]
        row = []
        for n in all_n_samples:
            if 'sampling_results' in results and n in results['sampling_results']:
                row.append(results['sampling_results'][n]['n_clusters'])
            else:
                row.append(np.nan)
        heatmap_data.append(row)
    
    heatmap_data = np.array(heatmap_data)
    im = ax.imshow(heatmap_data, aspect='auto', cmap='Purples')
    ax.set_xticks(range(len(all_n_samples)))
    ax.set_xticklabels([str(n) for n in all_n_samples], rotation=45)
    ax.set_yticks(range(len(structures)))
    ax.set_yticklabels(structures)
    ax.set_xlabel('Number of Samples', fontweight='bold')
    ax.set_ylabel('Structure', fontweight='bold')
    ax.set_title('C. Number of Clusters', fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.8)
    
    for i in range(len(structures)):
        for j in range(len(all_n_samples)):
            if not np.isnan(heatmap_data[i, j]):
                ax.text(j, i, f'{int(heatmap_data[i, j])}', ha='center', va='center', 
                       fontsize=7, color='black' if heatmap_data[i, j] < 5 else 'white')
    
    # 2d. Conformational Entropy heatmap
    ax = axes2[1, 1]
    heatmap_data = []
    for pdb_name in structures:
        results = all_results[pdb_name]
        row = []
        for n in all_n_samples:
            if 'sampling_results' in results and n in results['sampling_results']:
                row.append(results['sampling_results'][n]['conf_entropy'])
            else:
                row.append(np.nan)
        heatmap_data.append(row)
    
    heatmap_data = np.array(heatmap_data)
    im = ax.imshow(heatmap_data, aspect='auto', cmap='viridis')
    ax.set_xticks(range(len(all_n_samples)))
    ax.set_xticklabels([str(n) for n in all_n_samples], rotation=45)
    ax.set_yticks(range(len(structures)))
    ax.set_yticklabels(structures)
    ax.set_xlabel('Number of Samples', fontweight='bold')
    ax.set_ylabel('Structure', fontweight='bold')
    ax.set_title('D. Conformational Entropy', fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.8)
    
    for i in range(len(structures)):
        for j in range(len(all_n_samples)):
            if not np.isnan(heatmap_data[i, j]):
                ax.text(j, i, f'{heatmap_data[i, j]:.2f}', ha='center', va='center', 
                       fontsize=7, color='black' if heatmap_data[i, j] > 1.5 else 'white')
    
    plt.suptitle('G4 Loop Modeler: Flexibility Metrics Heatmaps', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    output_file = os.path.join(output_dir, 'all_structures_heatmaps.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(output_file.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_file}")
    
    # Figure 3: Violin plots and summary
    fig3, axes3 = plt.subplots(2, 2, figsize=(16, 12))
    
    # 3a. Violin plot for best sampling (n=1000)
    ax = axes3[0, 0]
    violin_data = []
    violin_labels = []
    violin_colors = []
    
    target_n = 1000
    for pdb_name in structures:
        results = all_results[pdb_name]
        if 'sampling_results' not in results:
            continue
        sampling_data = results['sampling_results']
        
        # Find closest to target_n
        if sampling_data:
            closest_n = min(sampling_data.keys(), key=lambda x: abs(x - target_n))
            rmsds = sampling_data[closest_n]['all_pairwise_rmsds']
            if rmsds:
                violin_data.append(rmsds)
                violin_labels.append(pdb_name)
                violin_colors.append(STRUCTURE_COLORS.get(pdb_name, '#666666'))
    
    if violin_data:
        parts = ax.violinplot(violin_data, showmeans=True, showmedians=True)
        for i, pc in enumerate(parts['bodies']):
            pc.set_facecolor(violin_colors[i])
            pc.set_alpha(0.7)
        ax.set_xticks(range(1, len(violin_labels) + 1))
        ax.set_xticklabels(violin_labels, rotation=45, ha='right')
    
    ax.set_xlabel('Structure', fontsize=12, fontweight='bold')
    ax.set_ylabel('Pairwise RMSD (Å)', fontsize=12, fontweight='bold')
    ax.set_title(f'A. RMSD Distribution (n≈{target_n})', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # 3b. Bar chart summary (at n=1000)
    ax = axes3[0, 1]
    summary_metrics = ['mean_pairwise_rmsd', 'mean_rg', 'n_clusters']
    metric_labels = ['Mean RMSD (Å)', 'Mean Rg (Å)', 'N Clusters']
    
    x = np.arange(len(structures))
    width = 0.25
    
    for i, (metric, label) in enumerate(zip(summary_metrics, metric_labels)):
        values = []
        for pdb_name in structures:
            results = all_results[pdb_name]
            if 'sampling_results' in results and results['sampling_results']:
                closest_n = min(results['sampling_results'].keys(), key=lambda n: abs(n - target_n))
                values.append(results['sampling_results'][closest_n].get(metric, 0))
            else:
                values.append(0)
        
        # Normalize for plotting
        if metric == 'n_clusters':
            values = [v / 2 for v in values]  # Scale down for visualization
        
        ax.bar(x + i * width, values, width, label=label)
    
    ax.set_xticks(x + width)
    ax.set_xticklabels(structures, rotation=45, ha='right')
    ax.set_ylabel('Value', fontsize=12, fontweight='bold')
    ax.set_title(f'B. Summary Metrics (n≈{target_n})', fontsize=14, fontweight='bold')
    ax.legend()
    
    # 3c. Box plot of Rg variation
    ax = axes3[1, 0]
    box_data = []
    box_labels = []
    
    for pdb_name in structures:
        results = all_results[pdb_name]
        if 'sampling_results' not in results:
            continue
        
        # Collect Rg from all samplings
        rg_values = []
        for sampling_data in results['sampling_results'].values():
            rg_values.append(sampling_data['mean_rg'])
        
        if rg_values:
            box_data.append(rg_values)
            box_labels.append(pdb_name)
    
    if box_data:
        bp = ax.boxplot(box_data, patch_artist=True)
        for i, (patch, label) in enumerate(zip(bp['boxes'], box_labels)):
            patch.set_facecolor(STRUCTURE_COLORS.get(label, '#666666'))
            patch.set_alpha(0.7)
        ax.set_xticklabels(box_labels, rotation=45, ha='right')
    
    ax.set_xlabel('Structure', fontsize=12, fontweight='bold')
    ax.set_ylabel('Radius of Gyration (Å)', fontsize=12, fontweight='bold')
    ax.set_title('C. Loop Compactness Variation', fontsize=14, fontweight='bold')
    
    # 3d. Scatter plot: RMSD vs Entropy
    ax = axes3[1, 1]
    for pdb_name in structures:
        results = all_results[pdb_name]
        if 'sampling_results' not in results:
            continue
        
        rmsds = []
        entropies = []
        for data in results['sampling_results'].values():
            rmsds.append(data['mean_pairwise_rmsd'])
            entropies.append(data['conf_entropy'])
        
        color = STRUCTURE_COLORS.get(pdb_name, '#666666')
        ax.scatter(rmsds, entropies, c=color, s=80, alpha=0.7, label=pdb_name, edgecolor='white')
    
    ax.set_xlabel('Mean Pairwise RMSD (Å)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Conformational Entropy', fontsize=12, fontweight='bold')
    ax.set_title('D. Diversity vs Entropy Correlation', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    
    plt.suptitle('G4 Loop Modeler: Summary Statistics', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    output_file = os.path.join(output_dir, 'all_structures_summary.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(output_file.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_file}")


def generate_summary_table(all_results: Dict, output_dir: str):
    """Generate summary CSV and LaTeX tables."""
    
    # CSV table
    csv_lines = ['Structure,Best_N,Mean_RMSD,Std_RMSD,Mean_Rg,N_Clusters,Conf_Entropy,N_Conformations']
    
    for pdb_name, results in sorted(all_results.items()):
        if 'sampling_results' not in results or not results['sampling_results']:
            continue
        
        # Get best sampling (highest diversity)
        best_n = max(results['sampling_results'].keys(), 
                     key=lambda n: results['sampling_results'][n]['mean_pairwise_rmsd'])
        data = results['sampling_results'][best_n]
        
        csv_lines.append(f"{pdb_name},{best_n},{data['mean_pairwise_rmsd']:.3f},"
                        f"{data['std_pairwise_rmsd']:.3f},{data['mean_rg']:.3f},"
                        f"{data['n_clusters']},{data['conf_entropy']:.3f},"
                        f"{data['n_conformations']}")
    
    csv_file = os.path.join(output_dir, 'benchmark_summary.csv')
    with open(csv_file, 'w') as f:
        f.write('\n'.join(csv_lines))
    print(f"Saved: {csv_file}")
    
    # LaTeX table
    latex_lines = [
        "\\begin{table}[ht]",
        "\\centering",
        "\\caption{G4 Loop Modeler Benchmark Summary}",
        "\\label{tab:benchmark}",
        "\\begin{tabular}{lcccccc}",
        "\\hline",
        "Structure & Mean RMSD & Std RMSD & Mean Rg & Clusters & Entropy & N \\\\",
        " & (Å) & (Å) & (Å) & & & \\\\",
        "\\hline"
    ]
    
    for pdb_name, results in sorted(all_results.items()):
        if 'sampling_results' not in results or not results['sampling_results']:
            continue
        
        best_n = max(results['sampling_results'].keys(), 
                     key=lambda n: results['sampling_results'][n]['mean_pairwise_rmsd'])
        data = results['sampling_results'][best_n]
        
        latex_lines.append(f"{pdb_name} & {data['mean_pairwise_rmsd']:.2f} & "
                          f"{data['std_pairwise_rmsd']:.2f} & {data['mean_rg']:.2f} & "
                          f"{data['n_clusters']} & {data['conf_entropy']:.2f} & "
                          f"{data['n_conformations']} \\\\")
    
    latex_lines.extend([
        "\\hline",
        "\\end{tabular}",
        "\\end{table}"
    ])
    
    latex_file = os.path.join(output_dir, 'benchmark_summary.tex')
    with open(latex_file, 'w') as f:
        f.write('\n'.join(latex_lines))
    print(f"Saved: {latex_file}")


def main():
    print("="*70)
    print("G4 Loop Modeler: Comprehensive Multi-Structure Benchmark")
    print("="*70)
    print(f"Started: {datetime.now()}")
    
    OUTPUT_DIR = os.path.join(BASE_DIR, "benchmark_results")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Find all PDB files
    pdb_files = sorted(glob.glob("*.pdb"))
    # Filter out test files and problematic structures
    pdb_files = [f for f in pdb_files if not any(x in f.lower() for x in ['test', 'clean'])]
    
    print(f"\nFound {len(pdb_files)} PDB files to benchmark:")
    for f in pdb_files:
        print(f"  - {f}")
    
    # Benchmark parameters
    SAMPLING_NUMBERS = [100, 500, 1000, 2000, 3000, 5000]
    
    # Run benchmarks
    all_results = {}
    
    for pdb_file in pdb_files:
        pdb_name = os.path.basename(pdb_file).replace('.pdb', '')
        print(f"\n{'='*60}")
        print(f"Processing: {pdb_name}")
        print(f"{'='*60}")
        
        try:
            results = run_comprehensive_benchmark(
                pdb_file, SAMPLING_NUMBERS, OUTPUT_DIR, n_output=10
            )
            all_results[pdb_name] = results
            
            # Save individual results
            with open(os.path.join(OUTPUT_DIR, f'{pdb_name}_benchmark.json'), 'w') as f:
                # Convert to serializable format
                serializable = {k: v for k, v in results.items() if k != 'best_conformations'}
                json.dump(serializable, f, indent=2)
            
            # Generate individual plots
            plot_individual_benchmark(results, OUTPUT_DIR)
            
        except Exception as e:
            print(f"Error processing {pdb_name}: {e}")
            import traceback
            traceback.print_exc()
    
    # Save combined results
    combined_results = {k: {kk: vv for kk, vv in v.items() if kk != 'best_conformations'} 
                       for k, v in all_results.items()}
    with open(os.path.join(OUTPUT_DIR, 'all_results.json'), 'w') as f:
        json.dump(combined_results, f, indent=2)
    
    # Generate comprehensive visualizations
    print("\n" + "="*60)
    print("Generating Comprehensive Figures")
    print("="*60)
    
    plot_comprehensive_comparison(all_results, OUTPUT_DIR)
    generate_summary_table(all_results, OUTPUT_DIR)
    
    # Print summary
    print("\n" + "="*70)
    print("BENCHMARK COMPLETE")
    print("="*70)
    print(f"\nResults saved to: {os.path.abspath(OUTPUT_DIR)}/")
    print("\nGenerated files:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        if not os.path.isdir(os.path.join(OUTPUT_DIR, f)):
            print(f"  - {f}")
    
    # List ensemble directories
    ensembles_dir = os.path.join(OUTPUT_DIR, 'ensembles')
    if os.path.exists(ensembles_dir):
        print(f"\nEnsemble PDB files saved to: {ensembles_dir}/")
        for d in sorted(os.listdir(ensembles_dir)):
            n_files = len(glob.glob(os.path.join(ensembles_dir, d, '*.pdb')))
            print(f"  - {d}/: {n_files} PDB files")
    
    print(f"\nCompleted: {datetime.now()}")


if __name__ == "__main__":
    main()
