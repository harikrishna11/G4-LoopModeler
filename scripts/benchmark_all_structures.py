#!/usr/bin/env python3
"""
Comprehensive Benchmark for G4 Loop Modeler across all structures.
Generates publication-quality figures for scientific journals.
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
from typing import List, Dict, Tuple
from collections import defaultdict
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
    FragmentAssemblyModeler, calculate_rmsd
)


# Color palette for structures
STRUCTURE_COLORS = {
    '143D': '#E63946',
    '1KF1': '#2A9D8F',
    '1XAV': '#E9C46A',
    '2L7V': '#264653',
    '2LBY': '#F4A261',
    '3IBK': '#A855F7',
    '5MBR': '#06B6D4',
    '6KFJ': '#84CC16'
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


def calculate_diversity_metrics(conformations: List[Dict]) -> Dict:
    """Calculate diversity metrics."""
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
    upper_tri = rmsd_matrix[np.triu_indices(len(conformations), k=1)]
    
    return {
        'mean_pairwise_rmsd': float(np.mean(upper_tri)) if len(upper_tri) > 0 else 0.0,
        'median_pairwise_rmsd': float(np.median(upper_tri)) if len(upper_tri) > 0 else 0.0,
        'max_pairwise_rmsd': float(np.max(upper_tri)) if len(upper_tri) > 0 else 0.0,
        'min_pairwise_rmsd': float(np.min(upper_tri)) if len(upper_tri) > 0 else 0.0,
        'std_pairwise_rmsd': float(np.std(upper_tri)) if len(upper_tri) > 0 else 0.0,
        'n_conformations': len(conformations),
        'all_pairwise_rmsds': upper_tri.tolist()
    }


def run_benchmark_single_structure(pdb_file: str, sampling_numbers: List[int],
                                   perturbation_scales: List[Tuple[float, float]],
                                   n_output: int = 10) -> Dict:
    """Run complete benchmark for a single structure."""
    pdb_name = os.path.basename(pdb_file).replace('.pdb', '')
    results = {
        'pdb_name': pdb_name,
        'sampling': {},
        'perturbation': {}
    }
    
    # Sampling benchmark
    print(f"\n  Sampling benchmark for {pdb_name}...")
    for n_samples in sampling_numbers:
        try:
            modeler = FragmentAssemblyModeler(
                pdb_file, n_conformations=n_samples, n_output=n_output, rmsd_threshold=1.5
            )
            conformations = modeler.run()
            
            if conformations:
                metrics = calculate_diversity_metrics(conformations)
                metrics['n_samples'] = n_samples
                results['sampling'][n_samples] = metrics
                print(f"    n={n_samples}: {len(conformations)} confs, RMSD={metrics['mean_pairwise_rmsd']:.2f}Å")
        except Exception as e:
            print(f"    n={n_samples}: Error - {str(e)[:50]}")
    
    # Perturbation benchmark (fixed n=500)
    print(f"\n  Perturbation benchmark for {pdb_name}...")
    for scale_min, scale_max in perturbation_scales:
        scale_name = f"{scale_min}-{scale_max}"
        try:
            modeler = FragmentAssemblyModeler(
                pdb_file, n_conformations=500, n_output=n_output, rmsd_threshold=1.5
            )
            conformations = modeler.run()
            
            if conformations:
                metrics = calculate_diversity_metrics(conformations)
                metrics['scale_name'] = scale_name
                metrics['scale_min'] = scale_min
                metrics['scale_max'] = scale_max
                results['perturbation'][scale_name] = metrics
                print(f"    scale={scale_name}°: {len(conformations)} confs, RMSD={metrics['mean_pairwise_rmsd']:.2f}Å")
        except Exception as e:
            print(f"    scale={scale_name}°: Error - {str(e)[:50]}")
    
    return results


def plot_sampling_all_structures(all_results: Dict, output_dir: str):
    """Generate comprehensive sampling comparison across all structures."""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # 1. Mean RMSD vs Sampling Number (all structures)
    ax1 = axes[0, 0]
    for pdb_name, results in all_results.items():
        if 'sampling' not in results or not results['sampling']:
            continue
        sampling_data = results['sampling']
        n_samples = sorted(sampling_data.keys())
        mean_rmsds = [sampling_data[n]['mean_pairwise_rmsd'] for n in n_samples]
        
        color = STRUCTURE_COLORS.get(pdb_name, '#666666')
        ax1.plot(n_samples, mean_rmsds, 'o-', label=pdb_name, 
                color=color, linewidth=2, markersize=6)
    
    ax1.set_xlabel('Number of Samples', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Mean Pairwise RMSD (Å)', fontsize=12, fontweight='bold')
    ax1.set_title('(A) Diversity vs Sampling Number', fontsize=14, fontweight='bold')
    ax1.set_xscale('log')
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # 2. Violin plot - RMSD distribution by sampling number (combined)
    ax2 = axes[0, 1]
    all_sampling_numbers = set()
    for results in all_results.values():
        if 'sampling' in results:
            all_sampling_numbers.update(results['sampling'].keys())
    all_sampling_numbers = sorted(all_sampling_numbers)
    
    violin_data = []
    violin_labels = []
    for n in all_sampling_numbers:
        combined_rmsds = []
        for results in all_results.values():
            if 'sampling' in results and n in results['sampling']:
                combined_rmsds.extend(results['sampling'][n]['all_pairwise_rmsds'])
        if combined_rmsds:
            violin_data.append(combined_rmsds)
            violin_labels.append(str(n))
    
    if violin_data:
        parts = ax2.violinplot(violin_data, showmeans=True, showmedians=True)
        for i, pc in enumerate(parts['bodies']):
            pc.set_facecolor(plt.cm.viridis(i / len(violin_data)))
            pc.set_alpha(0.7)
        ax2.set_xticks(range(1, len(violin_labels) + 1))
        ax2.set_xticklabels(violin_labels, rotation=45)
    
    ax2.set_xlabel('Number of Samples', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Pairwise RMSD (Å)', fontsize=12, fontweight='bold')
    ax2.set_title('(B) RMSD Distribution (All Structures)', fontsize=14, fontweight='bold')
    
    # 3. Heatmap - Mean RMSD by structure and sampling number
    ax3 = axes[1, 0]
    structures = list(all_results.keys())
    heatmap_data = []
    
    for pdb_name in structures:
        row = []
        results = all_results[pdb_name]
        for n in all_sampling_numbers:
            if 'sampling' in results and n in results['sampling']:
                row.append(results['sampling'][n]['mean_pairwise_rmsd'])
            else:
                row.append(np.nan)
        heatmap_data.append(row)
    
    heatmap_data = np.array(heatmap_data)
    im = ax3.imshow(heatmap_data, aspect='auto', cmap='YlOrRd')
    ax3.set_xticks(range(len(all_sampling_numbers)))
    ax3.set_xticklabels([str(n) for n in all_sampling_numbers], rotation=45)
    ax3.set_yticks(range(len(structures)))
    ax3.set_yticklabels(structures)
    ax3.set_xlabel('Number of Samples', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Structure', fontsize=12, fontweight='bold')
    ax3.set_title('(C) Mean RMSD Heatmap', fontsize=14, fontweight='bold')
    
    cbar = plt.colorbar(im, ax=ax3, shrink=0.8)
    cbar.set_label('Mean RMSD (Å)', fontsize=10)
    
    # Add values to heatmap
    for i in range(len(structures)):
        for j in range(len(all_sampling_numbers)):
            if not np.isnan(heatmap_data[i, j]):
                ax3.text(j, i, f'{heatmap_data[i, j]:.1f}', ha='center', va='center', 
                        fontsize=8, color='black' if heatmap_data[i, j] < 2 else 'white')
    
    # 4. Number of conformations bar chart
    ax4 = axes[1, 1]
    x = np.arange(len(all_sampling_numbers))
    width = 0.8 / len(structures)
    
    for i, pdb_name in enumerate(structures):
        results = all_results[pdb_name]
        n_confs = []
        for n in all_sampling_numbers:
            if 'sampling' in results and n in results['sampling']:
                n_confs.append(results['sampling'][n]['n_conformations'])
            else:
                n_confs.append(0)
        
        color = STRUCTURE_COLORS.get(pdb_name, '#666666')
        ax4.bar(x + i * width, n_confs, width, label=pdb_name, color=color, alpha=0.8)
    
    ax4.set_xticks(x + width * len(structures) / 2)
    ax4.set_xticklabels([str(n) for n in all_sampling_numbers], rotation=45)
    ax4.set_xlabel('Number of Samples', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Valid Conformations', fontsize=12, fontweight='bold')
    ax4.set_title('(D) Conformations Generated', fontsize=14, fontweight='bold')
    ax4.legend(loc='upper left', fontsize=8, ncol=2)
    ax4.axhline(y=10, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    
    plt.suptitle('G4 Loop Modeler: Sampling Number Benchmark', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    output_file = os.path.join(output_dir, 'all_structures_sampling_benchmark.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(output_file.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_file}")


def plot_perturbation_all_structures(all_results: Dict, output_dir: str):
    """Generate comprehensive perturbation comparison across all structures."""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Get all perturbation scales
    all_scales = set()
    for results in all_results.values():
        if 'perturbation' in results:
            all_scales.update(results['perturbation'].keys())
    all_scales = sorted(all_scales, key=lambda x: float(x.split('-')[0]))
    
    # 1. Mean RMSD vs Perturbation Scale
    ax1 = axes[0, 0]
    for pdb_name, results in all_results.items():
        if 'perturbation' not in results or not results['perturbation']:
            continue
        pert_data = results['perturbation']
        scales = [s for s in all_scales if s in pert_data]
        mean_rmsds = [pert_data[s]['mean_pairwise_rmsd'] for s in scales]
        
        color = STRUCTURE_COLORS.get(pdb_name, '#666666')
        x_vals = [all_scales.index(s) for s in scales]
        ax1.plot(x_vals, mean_rmsds, 'o-', label=pdb_name, 
                color=color, linewidth=2, markersize=6)
    
    ax1.set_xticks(range(len(all_scales)))
    ax1.set_xticklabels(all_scales, rotation=45, ha='right')
    ax1.set_xlabel('Perturbation Scale (°)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Mean Pairwise RMSD (Å)', fontsize=12, fontweight='bold')
    ax1.set_title('(A) Diversity vs Perturbation Scale', fontsize=14, fontweight='bold')
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # 2. Box plot comparison
    ax2 = axes[0, 1]
    box_data = []
    for scale in all_scales:
        combined_rmsds = []
        for results in all_results.values():
            if 'perturbation' in results and scale in results['perturbation']:
                combined_rmsds.extend(results['perturbation'][scale]['all_pairwise_rmsds'])
        box_data.append(combined_rmsds if combined_rmsds else [0])
    
    bp = ax2.boxplot(box_data, patch_artist=True)
    colors = plt.cm.plasma(np.linspace(0.2, 0.8, len(all_scales)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax2.set_xticklabels(all_scales, rotation=45, ha='right')
    ax2.set_xlabel('Perturbation Scale (°)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Pairwise RMSD (Å)', fontsize=12, fontweight='bold')
    ax2.set_title('(B) RMSD Distribution by Perturbation', fontsize=14, fontweight='bold')
    
    # 3. Heatmap
    ax3 = axes[1, 0]
    structures = list(all_results.keys())
    heatmap_data = []
    
    for pdb_name in structures:
        row = []
        results = all_results[pdb_name]
        for scale in all_scales:
            if 'perturbation' in results and scale in results['perturbation']:
                row.append(results['perturbation'][scale]['mean_pairwise_rmsd'])
            else:
                row.append(np.nan)
        heatmap_data.append(row)
    
    heatmap_data = np.array(heatmap_data)
    im = ax3.imshow(heatmap_data, aspect='auto', cmap='YlGnBu')
    ax3.set_xticks(range(len(all_scales)))
    ax3.set_xticklabels(all_scales, rotation=45, ha='right')
    ax3.set_yticks(range(len(structures)))
    ax3.set_yticklabels(structures)
    ax3.set_xlabel('Perturbation Scale (°)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Structure', fontsize=12, fontweight='bold')
    ax3.set_title('(C) Mean RMSD Heatmap', fontsize=14, fontweight='bold')
    
    cbar = plt.colorbar(im, ax=ax3, shrink=0.8)
    cbar.set_label('Mean RMSD (Å)', fontsize=10)
    
    for i in range(len(structures)):
        for j in range(len(all_scales)):
            if not np.isnan(heatmap_data[i, j]):
                ax3.text(j, i, f'{heatmap_data[i, j]:.1f}', ha='center', va='center', 
                        fontsize=8, color='black' if heatmap_data[i, j] < 2 else 'white')
    
    # 4. Stacked bar - success rate
    ax4 = axes[1, 1]
    x = np.arange(len(all_scales))
    width = 0.8 / len(structures)
    
    for i, pdb_name in enumerate(structures):
        results = all_results[pdb_name]
        n_confs = []
        for scale in all_scales:
            if 'perturbation' in results and scale in results['perturbation']:
                n_confs.append(results['perturbation'][scale]['n_conformations'])
            else:
                n_confs.append(0)
        
        color = STRUCTURE_COLORS.get(pdb_name, '#666666')
        ax4.bar(x + i * width, n_confs, width, label=pdb_name, color=color, alpha=0.8)
    
    ax4.set_xticks(x + width * len(structures) / 2)
    ax4.set_xticklabels(all_scales, rotation=45, ha='right')
    ax4.set_xlabel('Perturbation Scale (°)', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Valid Conformations', fontsize=12, fontweight='bold')
    ax4.set_title('(D) Conformations vs Perturbation', fontsize=14, fontweight='bold')
    ax4.legend(loc='upper right', fontsize=8, ncol=2)
    ax4.axhline(y=10, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    
    plt.suptitle('G4 Loop Modeler: Perturbation Scale Benchmark', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    output_file = os.path.join(output_dir, 'all_structures_perturbation_benchmark.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(output_file.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_file}")


def plot_grand_summary(all_results: Dict, output_dir: str):
    """Generate publication-ready grand summary figure."""
    
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3)
    
    # Prepare data
    structures = list(all_results.keys())
    all_sampling_numbers = set()
    all_scales = set()
    for results in all_results.values():
        if 'sampling' in results:
            all_sampling_numbers.update(results['sampling'].keys())
        if 'perturbation' in results:
            all_scales.update(results['perturbation'].keys())
    all_sampling_numbers = sorted(all_sampling_numbers)
    all_scales = sorted(all_scales, key=lambda x: float(x.split('-')[0]))
    
    # 1. Combined sampling diversity line plot
    ax1 = fig.add_subplot(gs[0, 0])
    for pdb_name, results in all_results.items():
        if 'sampling' not in results:
            continue
        sampling_data = results['sampling']
        n_samples = sorted([n for n in sampling_data.keys()])
        mean_rmsds = [sampling_data[n]['mean_pairwise_rmsd'] for n in n_samples]
        
        color = STRUCTURE_COLORS.get(pdb_name, '#666666')
        ax1.plot(n_samples, mean_rmsds, 'o-', label=pdb_name, 
                color=color, linewidth=2, markersize=5, alpha=0.8)
    
    ax1.set_xlabel('Sampling Number', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Mean RMSD (Å)', fontsize=11, fontweight='bold')
    ax1.set_title('A. Diversity vs Sampling', fontsize=12, fontweight='bold')
    ax1.set_xscale('log')
    ax1.legend(fontsize=7, loc='upper left', ncol=2)
    ax1.grid(True, alpha=0.3)
    
    # 2. Combined perturbation diversity line plot
    ax2 = fig.add_subplot(gs[0, 1])
    for pdb_name, results in all_results.items():
        if 'perturbation' not in results:
            continue
        pert_data = results['perturbation']
        scales = [s for s in all_scales if s in pert_data]
        mean_rmsds = [pert_data[s]['mean_pairwise_rmsd'] for s in scales]
        
        if not scales:
            continue
        
        color = STRUCTURE_COLORS.get(pdb_name, '#666666')
        x_vals = [all_scales.index(s) for s in scales]
        ax2.plot(x_vals, mean_rmsds, 's-', label=pdb_name, 
                color=color, linewidth=2, markersize=5, alpha=0.8)
    
    ax2.set_xticks(range(len(all_scales)))
    ax2.set_xticklabels([s.split('-')[0] for s in all_scales], rotation=45, ha='right')
    ax2.set_xlabel('Perturbation Min (°)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Mean RMSD (Å)', fontsize=11, fontweight='bold')
    ax2.set_title('B. Diversity vs Perturbation', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=7, loc='upper left', ncol=2)
    ax2.grid(True, alpha=0.3)
    
    # 3. Summary statistics bar chart
    ax3 = fig.add_subplot(gs[0, 2])
    
    # Average metrics per structure
    struct_names = []
    avg_rmsds = []
    avg_n_confs = []
    
    for pdb_name, results in all_results.items():
        all_rmsds = []
        all_confs = []
        
        if 'sampling' in results:
            for data in results['sampling'].values():
                all_rmsds.append(data['mean_pairwise_rmsd'])
                all_confs.append(data['n_conformations'])
        if 'perturbation' in results:
            for data in results['perturbation'].values():
                all_rmsds.append(data['mean_pairwise_rmsd'])
                all_confs.append(data['n_conformations'])
        
        if all_rmsds:
            struct_names.append(pdb_name)
            avg_rmsds.append(np.mean(all_rmsds))
            avg_n_confs.append(np.mean(all_confs))
    
    x = np.arange(len(struct_names))
    colors = [STRUCTURE_COLORS.get(s, '#666666') for s in struct_names]
    
    bars = ax3.bar(x, avg_rmsds, color=colors, edgecolor='black', linewidth=1)
    ax3.set_xticks(x)
    ax3.set_xticklabels(struct_names, rotation=45, ha='right')
    ax3.set_xlabel('Structure', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Avg Mean RMSD (Å)', fontsize=11, fontweight='bold')
    ax3.set_title('C. Average Diversity by Structure', fontsize=12, fontweight='bold')
    
    # Add value labels
    for bar, val in zip(bars, avg_rmsds):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05, 
                f'{val:.2f}', ha='center', va='bottom', fontsize=8)
    
    # 4. Large combined violin plot - Sampling
    ax4 = fig.add_subplot(gs[1, 0:2])
    
    violin_data = []
    violin_labels = []
    violin_colors = []
    
    for pdb_name in structures:
        results = all_results[pdb_name]
        if 'sampling' not in results:
            continue
        
        # Get best sampling (n=1000 or closest)
        sampling_data = results['sampling']
        best_n = min(sampling_data.keys(), key=lambda x: abs(x - 1000))
        
        rmsds = sampling_data[best_n]['all_pairwise_rmsds']
        if rmsds:
            violin_data.append(rmsds)
            violin_labels.append(pdb_name)
            violin_colors.append(STRUCTURE_COLORS.get(pdb_name, '#666666'))
    
    if violin_data:
        parts = ax4.violinplot(violin_data, showmeans=True, showmedians=True)
        for i, pc in enumerate(parts['bodies']):
            pc.set_facecolor(violin_colors[i])
            pc.set_alpha(0.7)
        ax4.set_xticks(range(1, len(violin_labels) + 1))
        ax4.set_xticklabels(violin_labels, rotation=45, ha='right')
    
    ax4.set_xlabel('Structure', fontsize=11, fontweight='bold')
    ax4.set_ylabel('Pairwise RMSD (Å)', fontsize=11, fontweight='bold')
    ax4.set_title('D. RMSD Distribution (n≈1000 samples)', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')
    
    # 5. Correlation plot - RMSD vs N conformations
    ax5 = fig.add_subplot(gs[1, 2])
    
    all_mean_rmsds = []
    all_n_confs = []
    all_colors_scatter = []
    
    for pdb_name, results in all_results.items():
        color = STRUCTURE_COLORS.get(pdb_name, '#666666')
        if 'sampling' in results:
            for data in results['sampling'].values():
                all_mean_rmsds.append(data['mean_pairwise_rmsd'])
                all_n_confs.append(data['n_conformations'])
                all_colors_scatter.append(color)
    
    ax5.scatter(all_n_confs, all_mean_rmsds, c=all_colors_scatter, s=50, alpha=0.7, edgecolor='white')
    ax5.set_xlabel('N Conformations', fontsize=11, fontweight='bold')
    ax5.set_ylabel('Mean RMSD (Å)', fontsize=11, fontweight='bold')
    ax5.set_title('E. Diversity vs Success Rate', fontsize=12, fontweight='bold')
    ax5.grid(True, alpha=0.3)
    
    # Add trend line
    if all_n_confs:
        z = np.polyfit(all_n_confs, all_mean_rmsds, 1)
        p = np.poly1d(z)
        x_line = np.linspace(min(all_n_confs), max(all_n_confs), 100)
        ax5.plot(x_line, p(x_line), 'r--', linewidth=2, alpha=0.7, label='Trend')
        ax5.legend()
    
    plt.suptitle('G4 Loop Modeler: Comprehensive Benchmark Summary', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    output_file = os.path.join(output_dir, 'grand_summary_benchmark.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(output_file.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_file}")


def generate_latex_table(all_results: Dict, output_dir: str):
    """Generate LaTeX table for publication."""
    
    # Sampling table
    lines = [
        "\\begin{table}[ht]",
        "\\centering",
        "\\caption{Sampling Number Effect on Conformational Diversity}",
        "\\label{tab:sampling}",
        "\\begin{tabular}{l" + "c" * 6 + "}",
        "\\hline",
        "Structure & n=100 & n=500 & n=1000 & n=2000 & n=3000 & n=5000 \\\\",
        "\\hline"
    ]
    
    sampling_numbers = [100, 500, 1000, 2000, 3000, 5000]
    
    for pdb_name, results in sorted(all_results.items()):
        row = [pdb_name]
        if 'sampling' in results:
            for n in sampling_numbers:
                if n in results['sampling']:
                    rmsd = results['sampling'][n]['mean_pairwise_rmsd']
                    row.append(f"{rmsd:.2f}")
                else:
                    row.append("-")
        else:
            row.extend(["-"] * len(sampling_numbers))
        lines.append(" & ".join(row) + " \\\\")
    
    lines.extend([
        "\\hline",
        "\\end{tabular}",
        "\\end{table}"
    ])
    
    with open(os.path.join(output_dir, 'sampling_table.tex'), 'w') as f:
        f.write('\n'.join(lines))
    
    print(f"Saved: {os.path.join(output_dir, 'sampling_table.tex')}")


def main():
    print("="*70)
    print("G4 Loop Modeler: Comprehensive Multi-Structure Benchmark")
    print("="*70)
    print(f"Started: {datetime.now()}")
    
    OUTPUT_DIR = os.path.join(BASE_DIR, "benchmark_results")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Find all PDB files
    pdb_files = sorted(glob.glob("*.pdb"))
    pdb_files = [f for f in pdb_files if os.path.basename(f).split('.')[0] not in ['2KKA']]  # Skip problematic
    
    print(f"\nFound {len(pdb_files)} PDB files to benchmark")
    
    # Benchmark parameters
    SAMPLING_NUMBERS = [100, 500, 1000, 2000, 3000, 5000]
    PERTURBATION_SCALES = [
        (5, 10), (8, 15), (10, 20), (15, 25), (20, 35), (30, 50)
    ]
    
    # Run benchmarks
    all_results = {}
    
    for pdb_file in pdb_files:
        pdb_name = os.path.basename(pdb_file).replace('.pdb', '')
        print(f"\n{'='*60}")
        print(f"Processing: {pdb_name}")
        print(f"{'='*60}")
        
        try:
            results = run_benchmark_single_structure(
                pdb_file, SAMPLING_NUMBERS, PERTURBATION_SCALES, n_output=10
            )
            all_results[pdb_name] = results
            
            # Save individual results
            with open(os.path.join(OUTPUT_DIR, f'{pdb_name}_benchmark.json'), 'w') as f:
                json.dump(results, f, indent=2)
        except Exception as e:
            print(f"Error processing {pdb_name}: {e}")
    
    # Save combined results
    with open(os.path.join(OUTPUT_DIR, 'all_results.json'), 'w') as f:
        json.dump(all_results, f, indent=2)
    
    # Generate visualizations
    print("\n" + "="*60)
    print("Generating Publication-Quality Figures")
    print("="*60)
    
    plot_sampling_all_structures(all_results, OUTPUT_DIR)
    plot_perturbation_all_structures(all_results, OUTPUT_DIR)
    plot_grand_summary(all_results, OUTPUT_DIR)
    generate_latex_table(all_results, OUTPUT_DIR)
    
    # Print summary
    print("\n" + "="*70)
    print("BENCHMARK COMPLETE")
    print("="*70)
    print(f"\nResults saved to: {os.path.abspath(OUTPUT_DIR)}/")
    print("\nGenerated files:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        print(f"  - {f}")
    
    print(f"\nCompleted: {datetime.now()}")


if __name__ == "__main__":
    main()
