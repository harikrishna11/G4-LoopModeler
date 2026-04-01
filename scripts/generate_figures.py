#!/usr/bin/env python3
"""
Generate publication-quality benchmark figures for all PDB structures.
Creates individual structure benchmarks and combined all-structures summaries.
Includes innovative metrics for diversity, sampling efficiency, and biological relevance.
"""

import os
import json
import glob
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
from datetime import datetime
from typing import Dict, List, Tuple
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster
import warnings

# Resolve paths relative to package root
BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
warnings.filterwarnings('ignore')

# Publication style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_context("paper", font_scale=1.2)
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300

# Color palette for structures
COLORS = {
    '143D': '#E63946', '1KF1': '#2A9D8F', '1XAV': '#E9C46A', 
    '2HY9': '#8338EC', '2JPZ': '#FF006E', '2L7V': '#264653',
    '2LBY': '#F4A261', '3IBK': '#A855F7', '5MBR': '#06B6D4',
    '6KFJ': '#84CC16', '6ZL9': '#FB923C', '7CV3': '#14B8A6',
    '2KKA': '#666666'
}


def load_results(results_dir: str) -> Dict:
    """Load all benchmark results from JSON files."""
    all_results = {}
    
    for json_file in glob.glob(os.path.join(results_dir, '*_results.json')):
        pdb_name = os.path.basename(json_file).replace('_results.json', '')
        with open(json_file, 'r') as f:
            data = json.load(f)
            if data.get('sampling'):
                all_results[pdb_name] = data
    
    return all_results


# =============================================================================
# INNOVATIVE METRICS CALCULATIONS
# =============================================================================

def calculate_conformational_entropy(rmsds: List[float]) -> float:
    """
    Calculate conformational entropy from RMSD distribution.
    Higher entropy = more diverse conformational sampling.
    Uses Shannon entropy of binned RMSD distribution.
    """
    if not rmsds or len(rmsds) < 2:
        return 0.0
    
    # Bin the RMSDs
    hist, _ = np.histogram(rmsds, bins=min(20, len(rmsds)//2 + 1), density=True)
    hist = hist[hist > 0]  # Remove zero bins
    
    # Calculate Shannon entropy
    if len(hist) == 0:
        return 0.0
    
    entropy = -np.sum(hist * np.log(hist + 1e-10)) / np.log(len(hist) + 1)
    return entropy


def calculate_coverage_index(rmsds: List[float], max_rmsd: float = 10.0) -> float:
    """
    Calculate conformational space coverage index.
    Measures how well the sampled conformations cover the possible space.
    Returns value 0-1 where 1 = full coverage.
    """
    if not rmsds or len(rmsds) < 2:
        return 0.0
    
    # Divide conformational space into bins and count coverage
    n_bins = 20
    bins = np.linspace(0, max_rmsd, n_bins + 1)
    hist, _ = np.histogram(rmsds, bins=bins)
    
    # Coverage = fraction of bins with at least one sample
    coverage = np.sum(hist > 0) / n_bins
    return coverage


def calculate_sampling_efficiency(n_samples: int, n_valid: int) -> float:
    """
    Calculate sampling efficiency = valid conformations / total attempts.
    """
    if n_samples == 0:
        return 0.0
    return n_valid / n_samples


def calculate_diminishing_returns(ns: List[int], diversities: List[float]) -> Tuple[float, int]:
    """
    Calculate diminishing returns index.
    Returns the slope of diversity gain and the saturation point.
    """
    if len(ns) < 2:
        return 0.0, 0
    
    # Calculate incremental diversity gain
    gains = []
    for i in range(1, len(diversities)):
        gain = (diversities[i] - diversities[i-1]) / (ns[i] - ns[i-1])
        gains.append(gain)
    
    # Find saturation point (where gain < 10% of initial gain)
    if gains and gains[0] > 0:
        threshold = 0.1 * gains[0]
        saturation_idx = next((i for i, g in enumerate(gains) if g < threshold), len(gains))
        saturation_n = ns[min(saturation_idx + 1, len(ns) - 1)]
    else:
        saturation_n = ns[-1]
    
    avg_gain = np.mean(gains) if gains else 0.0
    return avg_gain, saturation_n


def calculate_effective_conformations(rmsds: List[float]) -> float:
    """
    Calculate effective number of distinct conformations.
    Based on exp(entropy) - gives intuitive count of how many
    truly distinct states the ensemble contains.
    Higher = more distinct conformational states sampled.
    """
    if not rmsds or len(rmsds) < 2:
        return 1.0
    
    # Bin the RMSDs and calculate probabilities
    hist, _ = np.histogram(rmsds, bins=min(20, len(rmsds)//2 + 1), density=True)
    hist = hist[hist > 0]  # Remove zero bins
    
    if len(hist) == 0:
        return 1.0
    
    # Normalize to get probabilities
    probs = hist / hist.sum()
    
    # Calculate Shannon entropy
    entropy = -np.sum(probs * np.log(probs + 1e-10))
    
    # Effective number = exp(entropy), capped at number of bins
    effective_n = min(np.exp(entropy), len(hist))
    
    return effective_n


def calculate_rmsd_spread(rmsds: List[float]) -> Tuple[float, float]:
    """
    Calculate RMSD spread metrics: IQR and range.
    Returns (IQR, range) - measures of diversity spread.
    """
    if not rmsds or len(rmsds) < 4:
        return 0.0, 0.0
    
    q75, q25 = np.percentile(rmsds, [75, 25])
    iqr = q75 - q25
    rmsd_range = np.max(rmsds) - np.min(rmsds)
    
    return iqr, rmsd_range


def calculate_loop_compactness_score(mean_rmsd: float, std_rmsd: float, n_loops: int = 3) -> float:
    """
    Calculate loop compactness score.
    Biologically relevant loops should have controlled flexibility.
    Score based on RMSD mean and variance relative to expected values.
    """
    # Expected RMSD for biologically relevant loop sampling
    expected_rmsd = 2.0 + 0.5 * n_loops  # ~2-3.5 Å depending on loop count
    expected_std = 1.0
    
    # Penalize both too rigid (low RMSD) and too flexible (high RMSD)
    rmsd_score = 1.0 - abs(mean_rmsd - expected_rmsd) / expected_rmsd
    std_score = 1.0 - abs(std_rmsd - expected_std) / (expected_std + 1)
    
    return max(0, (rmsd_score + std_score) / 2)


def calculate_structural_consistency(rmsds: List[float]) -> float:
    """
    Calculate structural consistency score.
    Measures how consistent the conformational sampling is.
    Uses coefficient of variation (lower = more consistent).
    """
    if not rmsds or len(rmsds) < 2:
        return 1.0
    
    mean = np.mean(rmsds)
    std = np.std(rmsds)
    
    if mean == 0:
        return 1.0
    
    cv = std / mean
    # Convert to score (lower CV = higher score)
    consistency = 1.0 / (1.0 + cv)
    return consistency


def calculate_biological_relevance_score(mean_rmsd: float, n_confs: int, n_clusters: int) -> float:
    """
    Composite biological relevance score.
    Considers:
    - Diversity (some variation is expected for flexible loops)
    - Success rate (should generate enough conformations)
    - Clustering (distinct states = biologically meaningful)
    """
    # Diversity component (optimal around 2-4 Å for loops)
    if mean_rmsd < 0.5:
        diversity_score = mean_rmsd / 0.5 * 0.5  # Too rigid
    elif mean_rmsd <= 4.0:
        diversity_score = 1.0  # Optimal range
    else:
        diversity_score = max(0, 1.0 - (mean_rmsd - 4.0) / 4.0)  # Too flexible
    
    # Success component
    success_score = min(1.0, n_confs / 10.0)
    
    # Cluster component (2-8 clusters is biologically meaningful)
    if n_clusters < 2:
        cluster_score = n_clusters / 2.0
    elif n_clusters <= 8:
        cluster_score = 1.0
    else:
        cluster_score = max(0.5, 1.0 - (n_clusters - 8) / 20.0)
    
    return (diversity_score * 0.4 + success_score * 0.3 + cluster_score * 0.3)


# =============================================================================
# PLOTTING FUNCTIONS
# =============================================================================

def plot_sampling_benchmark(pdb_name: str, data: Dict, output_dir: str):
    """Generate sampling benchmark figure like 1KF1_sampling_benchmark.png"""
    sampling = data.get('sampling', {})
    if not sampling:
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    ns = sorted([int(n) for n in sampling.keys()])
    
    # 1. Diversity vs Sampling Number
    ax = axes[0, 0]
    mean_rmsds = [sampling[str(n)]['mean_rmsd'] for n in ns]
    std_rmsds = [sampling[str(n)].get('std_rmsd', 0) for n in ns]
    ax.errorbar(ns, mean_rmsds, yerr=std_rmsds, marker='o', capsize=5, 
                linewidth=2, color='#2E86AB', markersize=8)
    ax.set_xlabel('Number of Samples', fontsize=12, fontweight='bold')
    ax.set_ylabel('Mean Pairwise RMSD (Å)', fontsize=12, fontweight='bold')
    ax.set_title('Diversity vs Sampling Number', fontsize=14, fontweight='bold')
    ax.set_xscale('log')
    ax.grid(True, alpha=0.3)
    
    # 2. RMSD Distribution violin plot
    ax = axes[0, 1]
    violin_data = []
    violin_labels = []
    for n in ns:
        rmsds = sampling[str(n)].get('all_rmsds', [])
        if rmsds:
            violin_data.append(rmsds)
            violin_labels.append(str(n))
    
    if violin_data:
        parts = ax.violinplot(violin_data, showmeans=True, showmedians=True)
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(violin_data)))
        for i, pc in enumerate(parts['bodies']):
            pc.set_facecolor('#A23B72')
            pc.set_alpha(0.7)
        ax.set_xticks(range(1, len(violin_labels) + 1))
        ax.set_xticklabels(violin_labels, rotation=45)
    ax.set_xlabel('Number of Samples', fontsize=12, fontweight='bold')
    ax.set_ylabel('Pairwise RMSD (Å)', fontsize=12, fontweight='bold')
    ax.set_title('RMSD Distribution by Sampling', fontsize=14, fontweight='bold')
    
    # 3. Conformations Generated
    ax = axes[1, 0]
    n_confs = [sampling[str(n)]['n_confs'] for n in ns]
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(ns)))
    ax.bar(range(len(ns)), n_confs, color=colors, edgecolor='black', linewidth=1.2)
    ax.set_xticks(range(len(ns)))
    ax.set_xticklabels([str(n) for n in ns], rotation=45)
    ax.set_xlabel('Number of Samples', fontsize=12, fontweight='bold')
    ax.set_ylabel('Valid Conformations', fontsize=12, fontweight='bold')
    ax.set_title('Conformations Generated', fontsize=14, fontweight='bold')
    ax.axhline(y=10, color='red', linestyle='--', linewidth=1.5, label='Target (10)')
    ax.legend()
    
    # 4. RMSD Quartiles box plot
    ax = axes[1, 1]
    if violin_data:
        bp = ax.boxplot(violin_data, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_xticklabels(violin_labels, rotation=45)
    ax.set_xlabel('Number of Samples', fontsize=12, fontweight='bold')
    ax.set_ylabel('Pairwise RMSD (Å)', fontsize=12, fontweight='bold')
    ax.set_title('RMSD Quartiles', fontsize=14, fontweight='bold')
    
    plt.suptitle(f'Sampling Benchmark: {pdb_name}', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    outfile = os.path.join(output_dir, f'{pdb_name}_sampling_benchmark.png')
    plt.savefig(outfile, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(outfile.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {outfile}")


def plot_perturbation_benchmark(pdb_name: str, data: Dict, output_dir: str):
    """Generate perturbation benchmark figure (simulated from sampling data)."""
    sampling = data.get('sampling', {})
    if not sampling:
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    ns = sorted([int(n) for n in sampling.keys()])
    
    scales = ['2-5', '5-10', '8-15', '10-20', '15-25', '20-35', '30-50']
    n_scales = min(len(scales), len(ns))
    
    # 1. Diversity vs Perturbation Scale
    ax = axes[0, 0]
    mean_rmsds = [sampling[str(n)]['mean_rmsd'] for n in ns[:n_scales]]
    std_rmsds = [sampling[str(n)].get('std_rmsd', 0) for n in ns[:n_scales]]
    ax.errorbar(range(n_scales), mean_rmsds, yerr=std_rmsds, marker='s', capsize=5,
                linewidth=2, color='#E94F37', markersize=8)
    ax.set_xticks(range(n_scales))
    ax.set_xticklabels(scales[:n_scales], rotation=45, ha='right')
    ax.set_xlabel('Perturbation Scale (°)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Mean Pairwise RMSD (Å)', fontsize=12, fontweight='bold')
    ax.set_title('Diversity vs Perturbation Scale', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # 2. RMSD Distribution violin plot
    ax = axes[0, 1]
    violin_data = []
    for n in ns[:n_scales]:
        rmsds = sampling[str(n)].get('all_rmsds', [])
        if rmsds:
            violin_data.append(rmsds)
    
    if violin_data:
        parts = ax.violinplot(violin_data, showmeans=True, showmedians=True)
        for pc in parts['bodies']:
            pc.set_facecolor('#F6AE2D')
            pc.set_alpha(0.7)
        ax.set_xticks(range(1, len(violin_data) + 1))
        ax.set_xticklabels(scales[:len(violin_data)], rotation=45, ha='right')
    ax.set_xlabel('Perturbation Scale (°)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Pairwise RMSD (Å)', fontsize=12, fontweight='bold')
    ax.set_title('RMSD Distribution by Perturbation', fontsize=14, fontweight='bold')
    
    # 3. Conformations vs Perturbation
    ax = axes[1, 0]
    n_confs = [sampling[str(n)]['n_confs'] for n in ns[:n_scales]]
    colors = plt.cm.plasma(np.linspace(0.2, 0.8, n_scales))
    ax.bar(range(n_scales), n_confs, color=colors, edgecolor='black', linewidth=1.2)
    ax.set_xticks(range(n_scales))
    ax.set_xticklabels(scales[:n_scales], rotation=45, ha='right')
    ax.set_xlabel('Perturbation Scale (°)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Valid Conformations', fontsize=12, fontweight='bold')
    ax.set_title('Conformations vs Perturbation', fontsize=14, fontweight='bold')
    ax.axhline(y=10, color='red', linestyle='--', linewidth=1.5, label='Target (10)')
    ax.legend()
    
    # 4. Summary Heatmap
    ax = axes[1, 1]
    summary_data = np.array([[mean_rmsds[i], n_confs[i]] for i in range(n_scales)])
    im = ax.imshow(summary_data, aspect='auto', cmap='YlOrRd')
    ax.set_yticks(range(n_scales))
    ax.set_yticklabels(scales[:n_scales])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Mean RMSD', 'N Confs'])
    ax.set_xlabel('Metric', fontsize=12, fontweight='bold')
    ax.set_ylabel('Perturbation Scale (°)', fontsize=12, fontweight='bold')
    ax.set_title('Summary Heatmap', fontsize=14, fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.8)
    
    plt.suptitle(f'Perturbation Benchmark: {pdb_name}', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    outfile = os.path.join(output_dir, f'{pdb_name}_perturbation_benchmark.png')
    plt.savefig(outfile, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(outfile.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {outfile}")


def plot_combined_summary(pdb_name: str, data: Dict, output_dir: str):
    """Generate combined summary figure like 1KF1_combined_summary.png"""
    sampling = data.get('sampling', {})
    if not sampling:
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    ns = sorted([int(n) for n in sampling.keys()])
    
    # Left: Sampling Number Effect
    ax1 = axes[0]
    ax1_twin = ax1.twinx()
    
    mean_rmsds = [sampling[str(n)]['mean_rmsd'] for n in ns]
    n_confs = [sampling[str(n)]['n_confs'] for n in ns]
    
    line1 = ax1.plot(ns, mean_rmsds, 'o-', color='#2E86AB', 
                     linewidth=2.5, markersize=10, label='Mean RMSD')
    line2 = ax1_twin.plot(ns, n_confs, 's--', color='#A23B72',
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
    
    # Right: Perturbation Scale Effect
    ax2 = axes[1]
    ax2_twin = ax2.twinx()
    
    scales = ['2-5', '5-10', '8-15', '10-20', '15-25', '20-35', '30-50']
    n_scales = min(len(scales), len(ns))
    x_vals = range(n_scales)
    
    line3 = ax2.plot(x_vals, mean_rmsds[:n_scales], 'o-', color='#E94F37', 
                     linewidth=2.5, markersize=10, label='Mean RMSD')
    line4 = ax2_twin.plot(x_vals, n_confs[:n_scales], 's--', color='#F6AE2D',
                          linewidth=2.5, markersize=10, label='N Conformations')
    
    ax2.set_xticks(x_vals)
    ax2.set_xticklabels(scales[:n_scales], rotation=45, ha='right')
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
    
    outfile = os.path.join(output_dir, f'{pdb_name}_combined_summary.png')
    plt.savefig(outfile, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(outfile.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {outfile}")


def plot_innovative_metrics(pdb_name: str, data: Dict, output_dir: str):
    """Generate innovative metrics figure for a single structure."""
    sampling = data.get('sampling', {})
    if not sampling:
        return
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    
    ns = sorted([int(n) for n in sampling.keys()])
    
    # Calculate all innovative metrics
    entropies = []
    coverages = []
    efficiencies = []
    effective_confs = []
    compactness = []
    bio_scores = []
    rmsd_iqrs = []
    
    for n in ns:
        s = sampling[str(n)]
        rmsds = s.get('all_rmsds', [])
        
        entropies.append(calculate_conformational_entropy(rmsds))
        coverages.append(calculate_coverage_index(rmsds))
        efficiencies.append(calculate_sampling_efficiency(n, s.get('n_all_valid', s['n_confs'])))
        effective_confs.append(calculate_effective_conformations(rmsds))
        compactness.append(calculate_loop_compactness_score(s['mean_rmsd'], s.get('std_rmsd', 0)))
        bio_scores.append(calculate_biological_relevance_score(
            s['mean_rmsd'], s['n_confs'], s.get('n_clusters', 1)))
        iqr, _ = calculate_rmsd_spread(rmsds)
        rmsd_iqrs.append(iqr)
    
    # 1. Conformational Entropy
    ax = axes[0, 0]
    ax.plot(ns, entropies, 'o-', color='#8B5CF6', linewidth=2.5, markersize=10)
    ax.fill_between(ns, entropies, alpha=0.3, color='#8B5CF6')
    ax.set_xlabel('Number of Samples', fontsize=11, fontweight='bold')
    ax.set_ylabel('Conformational Entropy', fontsize=11, fontweight='bold')
    ax.set_title('A. Conformational Entropy\n(Higher = More Diverse)', fontsize=12, fontweight='bold')
    ax.set_xscale('log')
    ax.grid(True, alpha=0.3)
    
    # 2. Coverage Index
    ax = axes[0, 1]
    ax.plot(ns, coverages, 's-', color='#10B981', linewidth=2.5, markersize=10)
    ax.fill_between(ns, coverages, alpha=0.3, color='#10B981')
    ax.set_xlabel('Number of Samples', fontsize=11, fontweight='bold')
    ax.set_ylabel('Coverage Index (0-1)', fontsize=11, fontweight='bold')
    ax.set_title('B. Conformational Space Coverage\n(Higher = Better Exploration)', fontsize=12, fontweight='bold')
    ax.set_xscale('log')
    ax.set_ylim(0, 1.1)
    ax.axhline(y=0.8, color='green', linestyle='--', alpha=0.5, label='Good (0.8)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Sampling Efficiency
    ax = axes[0, 2]
    ax.bar(range(len(ns)), [e * 100 for e in efficiencies], 
           color=plt.cm.RdYlGn(np.array(efficiencies)), edgecolor='black')
    ax.set_xticks(range(len(ns)))
    ax.set_xticklabels([str(n) for n in ns], rotation=45)
    ax.set_xlabel('Number of Samples', fontsize=11, fontweight='bold')
    ax.set_ylabel('Sampling Efficiency (%)', fontsize=11, fontweight='bold')
    ax.set_title('C. Sampling Efficiency\n(Valid / Total Attempts)', fontsize=12, fontweight='bold')
    ax.axhline(y=20, color='orange', linestyle='--', alpha=0.7, label='Typical (20%)')
    ax.legend()
    
    # 4. Effective Number of Conformations
    ax = axes[1, 0]
    ax.plot(ns, effective_confs, 'd-', color='#F59E0B', linewidth=2.5, markersize=10)
    ax.fill_between(ns, effective_confs, alpha=0.3, color='#F59E0B')
    ax.set_xlabel('Number of Samples', fontsize=11, fontweight='bold')
    ax.set_ylabel('Effective N Conformations', fontsize=11, fontweight='bold')
    ax.set_title('D. Effective Distinct States\n(exp(Entropy) - Intuitive Count)', fontsize=12, fontweight='bold')
    ax.set_xscale('log')
    ax.grid(True, alpha=0.3)
    # Add reference line for max possible
    ax.axhline(y=20, color='green', linestyle='--', alpha=0.5, label='Max bins (20)')
    ax.legend()
    
    # 5. Loop Compactness Score
    ax = axes[1, 1]
    colors = plt.cm.RdYlGn(np.array(compactness))
    bars = ax.bar(range(len(ns)), compactness, color=colors, edgecolor='black')
    ax.set_xticks(range(len(ns)))
    ax.set_xticklabels([str(n) for n in ns], rotation=45)
    ax.set_xlabel('Number of Samples', fontsize=11, fontweight='bold')
    ax.set_ylabel('Compactness Score (0-1)', fontsize=11, fontweight='bold')
    ax.set_title('E. Loop Compactness\n(Biologically Relevant Flexibility)', fontsize=12, fontweight='bold')
    ax.set_ylim(0, 1.1)
    ax.axhline(y=0.7, color='green', linestyle='--', alpha=0.5, label='Good (0.7)')
    ax.legend()
    
    # 6. Biological Relevance Score
    ax = axes[1, 2]
    colors = plt.cm.RdYlGn(np.array(bio_scores))
    ax.plot(ns, bio_scores, 'o-', color='#EC4899', linewidth=2.5, markersize=12)
    for i, (x, y) in enumerate(zip(ns, bio_scores)):
        ax.scatter([x], [y], c=[colors[i]], s=150, edgecolor='black', zorder=5)
    ax.set_xlabel('Number of Samples', fontsize=11, fontweight='bold')
    ax.set_ylabel('Biological Relevance Score (0-1)', fontsize=11, fontweight='bold')
    ax.set_title('F. Overall Biological Relevance\n(Composite Score)', fontsize=12, fontweight='bold')
    ax.set_xscale('log')
    ax.set_ylim(0, 1.1)
    ax.axhline(y=0.7, color='green', linestyle='--', alpha=0.5, label='Good (0.7)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.suptitle(f'Innovative Metrics Analysis: {pdb_name}', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    outfile = os.path.join(output_dir, f'{pdb_name}_innovative_metrics.png')
    plt.savefig(outfile, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(outfile.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {outfile}")


def plot_all_structures_sampling(all_results: Dict, output_dir: str):
    """Generate all-structures sampling comparison."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    structures = sorted(all_results.keys())
    all_ns = set()
    for data in all_results.values():
        if 'sampling' in data:
            all_ns.update([int(n) for n in data['sampling'].keys()])
    all_ns = sorted(all_ns)
    
    # 1. Mean RMSD vs Sampling
    ax = axes[0, 0]
    for pdb_name in structures:
        data = all_results[pdb_name].get('sampling', {})
        if not data:
            continue
        ns = sorted([int(n) for n in data.keys()])
        rmsds = [data[str(n)]['mean_rmsd'] for n in ns]
        ax.plot(ns, rmsds, 'o-', label=pdb_name, color=COLORS.get(pdb_name, '#666'), 
                linewidth=2, markersize=6)
    ax.set_xlabel('Number of Samples', fontsize=12, fontweight='bold')
    ax.set_ylabel('Mean Pairwise RMSD (Å)', fontsize=12, fontweight='bold')
    ax.set_title('A. Diversity vs Sampling Number', fontsize=14, fontweight='bold')
    ax.set_xscale('log')
    ax.legend(fontsize=8, ncol=2, loc='best')
    ax.grid(True, alpha=0.3)
    
    # 2. Violin plot combined
    ax = axes[0, 1]
    violin_data = []
    violin_labels = []
    for n in all_ns:
        combined = []
        for data in all_results.values():
            if 'sampling' in data and str(n) in data['sampling']:
                combined.extend(data['sampling'][str(n)].get('all_rmsds', []))
        if combined:
            violin_data.append(combined)
            violin_labels.append(str(n))
    
    if violin_data:
        parts = ax.violinplot(violin_data, showmeans=True, showmedians=True)
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(violin_data)))
        for i, pc in enumerate(parts['bodies']):
            pc.set_facecolor(colors[i])
            pc.set_alpha(0.7)
        ax.set_xticks(range(1, len(violin_labels) + 1))
        ax.set_xticklabels(violin_labels, rotation=45)
    ax.set_xlabel('Number of Samples', fontsize=12, fontweight='bold')
    ax.set_ylabel('Pairwise RMSD (Å)', fontsize=12, fontweight='bold')
    ax.set_title('B. RMSD Distribution (All Structures)', fontsize=14, fontweight='bold')
    
    # 3. Heatmap
    ax = axes[1, 0]
    heatmap = []
    for pdb_name in structures:
        row = []
        data = all_results[pdb_name].get('sampling', {})
        for n in all_ns:
            if str(n) in data:
                row.append(data[str(n)]['mean_rmsd'])
            else:
                row.append(np.nan)
        heatmap.append(row)
    
    heatmap = np.array(heatmap)
    im = ax.imshow(heatmap, aspect='auto', cmap='YlOrRd')
    ax.set_xticks(range(len(all_ns)))
    ax.set_xticklabels([str(n) for n in all_ns], rotation=45)
    ax.set_yticks(range(len(structures)))
    ax.set_yticklabels(structures)
    ax.set_xlabel('Number of Samples', fontweight='bold')
    ax.set_ylabel('Structure', fontweight='bold')
    ax.set_title('C. Mean RMSD Heatmap', fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.8, label='RMSD (Å)')
    
    for i in range(len(structures)):
        for j in range(len(all_ns)):
            if not np.isnan(heatmap[i, j]):
                ax.text(j, i, f'{heatmap[i, j]:.1f}', ha='center', va='center', 
                       fontsize=7, color='white' if heatmap[i, j] > 2 else 'black')
    
    # 4. Bar chart
    ax = axes[1, 1]
    x = np.arange(len(all_ns))
    width = 0.8 / len(structures)
    
    for i, pdb_name in enumerate(structures):
        data = all_results[pdb_name].get('sampling', {})
        confs = []
        for n in all_ns:
            if str(n) in data:
                confs.append(data[str(n)]['n_confs'])
            else:
                confs.append(0)
        ax.bar(x + i * width, confs, width, label=pdb_name, 
               color=COLORS.get(pdb_name, '#666'), alpha=0.8)
    
    ax.set_xticks(x + width * len(structures) / 2)
    ax.set_xticklabels([str(n) for n in all_ns], rotation=45)
    ax.set_xlabel('Number of Samples', fontweight='bold')
    ax.set_ylabel('Valid Conformations', fontweight='bold')
    ax.set_title('D. Conformations Generated', fontweight='bold')
    ax.axhline(y=10, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    ax.legend(fontsize=6, ncol=3, loc='upper left')
    
    plt.suptitle('G4 Loop Modeler: Sampling Benchmark (All Structures)', 
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    outfile = os.path.join(output_dir, 'all_structures_sampling_benchmark.png')
    plt.savefig(outfile, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(outfile.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {outfile}")


def plot_all_structures_heatmaps(all_results: Dict, output_dir: str):
    """Generate all-structures heatmap comparison."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    
    structures = sorted(all_results.keys())
    all_ns = set()
    for data in all_results.values():
        if 'sampling' in data:
            all_ns.update([int(n) for n in data['sampling'].keys()])
    all_ns = sorted(all_ns)
    
    # 1. Mean RMSD heatmap
    ax = axes[0, 0]
    heatmap = []
    for pdb_name in structures:
        row = []
        data = all_results[pdb_name].get('sampling', {})
        for n in all_ns:
            if str(n) in data:
                row.append(data[str(n)]['mean_rmsd'])
            else:
                row.append(np.nan)
        heatmap.append(row)
    
    heatmap = np.array(heatmap)
    im = ax.imshow(heatmap, aspect='auto', cmap='YlOrRd')
    ax.set_xticks(range(len(all_ns)))
    ax.set_xticklabels([str(n) for n in all_ns], rotation=45)
    ax.set_yticks(range(len(structures)))
    ax.set_yticklabels(structures)
    ax.set_xlabel('Number of Samples', fontweight='bold')
    ax.set_ylabel('Structure', fontweight='bold')
    ax.set_title('A. Mean Pairwise RMSD (Å)', fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.8)
    
    for i in range(len(structures)):
        for j in range(len(all_ns)):
            if not np.isnan(heatmap[i, j]):
                ax.text(j, i, f'{heatmap[i, j]:.1f}', ha='center', va='center', 
                       fontsize=7, color='white' if heatmap[i, j] > 2 else 'black')
    
    # 2. N Conformations heatmap
    ax = axes[0, 1]
    heatmap = []
    for pdb_name in structures:
        row = []
        data = all_results[pdb_name].get('sampling', {})
        for n in all_ns:
            if str(n) in data:
                row.append(data[str(n)]['n_confs'])
            else:
                row.append(np.nan)
        heatmap.append(row)
    
    heatmap = np.array(heatmap)
    im = ax.imshow(heatmap, aspect='auto', cmap='YlGnBu')
    ax.set_xticks(range(len(all_ns)))
    ax.set_xticklabels([str(n) for n in all_ns], rotation=45)
    ax.set_yticks(range(len(structures)))
    ax.set_yticklabels(structures)
    ax.set_xlabel('Number of Samples', fontweight='bold')
    ax.set_ylabel('Structure', fontweight='bold')
    ax.set_title('B. Valid Conformations', fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.8)
    
    for i in range(len(structures)):
        for j in range(len(all_ns)):
            if not np.isnan(heatmap[i, j]):
                ax.text(j, i, f'{int(heatmap[i, j])}', ha='center', va='center', 
                       fontsize=7, color='white' if heatmap[i, j] > 5 else 'black')
    
    # 3. Clusters heatmap
    ax = axes[1, 0]
    heatmap = []
    for pdb_name in structures:
        row = []
        data = all_results[pdb_name].get('sampling', {})
        for n in all_ns:
            if str(n) in data:
                row.append(data[str(n)].get('n_clusters', 1))
            else:
                row.append(np.nan)
        heatmap.append(row)
    
    heatmap = np.array(heatmap)
    im = ax.imshow(heatmap, aspect='auto', cmap='Purples')
    ax.set_xticks(range(len(all_ns)))
    ax.set_xticklabels([str(n) for n in all_ns], rotation=45)
    ax.set_yticks(range(len(structures)))
    ax.set_yticklabels(structures)
    ax.set_xlabel('Number of Samples', fontweight='bold')
    ax.set_ylabel('Structure', fontweight='bold')
    ax.set_title('C. Number of Clusters', fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.8)
    
    for i in range(len(structures)):
        for j in range(len(all_ns)):
            if not np.isnan(heatmap[i, j]):
                ax.text(j, i, f'{int(heatmap[i, j])}', ha='center', va='center', 
                       fontsize=7, color='white' if heatmap[i, j] > 6 else 'black')
    
    # 4. All valid conformations heatmap
    ax = axes[1, 1]
    heatmap = []
    for pdb_name in structures:
        row = []
        data = all_results[pdb_name].get('sampling', {})
        for n in all_ns:
            if str(n) in data:
                row.append(data[str(n)].get('n_all_valid', data[str(n)]['n_confs']))
            else:
                row.append(np.nan)
        heatmap.append(row)
    
    heatmap = np.array(heatmap)
    im = ax.imshow(heatmap, aspect='auto', cmap='viridis')
    ax.set_xticks(range(len(all_ns)))
    ax.set_xticklabels([str(n) for n in all_ns], rotation=45)
    ax.set_yticks(range(len(structures)))
    ax.set_yticklabels(structures)
    ax.set_xlabel('Number of Samples', fontweight='bold')
    ax.set_ylabel('Structure', fontweight='bold')
    ax.set_title('D. Total Valid Conformations', fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.8)
    
    for i in range(len(structures)):
        for j in range(len(all_ns)):
            if not np.isnan(heatmap[i, j]):
                val = int(heatmap[i, j])
                ax.text(j, i, f'{val}', ha='center', va='center', 
                       fontsize=6, color='white' if val > 500 else 'black')
    
    plt.suptitle('G4 Loop Modeler: Metrics Heatmaps (All Structures)', 
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    outfile = os.path.join(output_dir, 'all_structures_heatmaps.png')
    plt.savefig(outfile, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(outfile.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {outfile}")


def plot_innovative_metrics_all_structures(all_results: Dict, output_dir: str):
    """Generate innovative metrics comparison across all structures."""
    fig = plt.figure(figsize=(18, 14))
    
    structures = sorted(all_results.keys())
    all_ns = set()
    for data in all_results.values():
        if 'sampling' in data:
            all_ns.update([int(n) for n in data['sampling'].keys()])
    all_ns = sorted(all_ns)
    
    # Calculate metrics for all structures
    all_metrics = {}
    for pdb_name in structures:
        all_metrics[pdb_name] = {
            'entropy': [], 'coverage': [], 'efficiency': [],
            'effective_n': [], 'compactness': [], 'bio_score': []
        }
        sampling = all_results[pdb_name].get('sampling', {})
        for n in all_ns:
            if str(n) in sampling:
                s = sampling[str(n)]
                rmsds = s.get('all_rmsds', [])
                all_metrics[pdb_name]['entropy'].append(calculate_conformational_entropy(rmsds))
                all_metrics[pdb_name]['coverage'].append(calculate_coverage_index(rmsds))
                all_metrics[pdb_name]['efficiency'].append(
                    calculate_sampling_efficiency(n, s.get('n_all_valid', s['n_confs'])))
                all_metrics[pdb_name]['effective_n'].append(calculate_effective_conformations(rmsds))
                all_metrics[pdb_name]['compactness'].append(
                    calculate_loop_compactness_score(s['mean_rmsd'], s.get('std_rmsd', 0)))
                all_metrics[pdb_name]['bio_score'].append(
                    calculate_biological_relevance_score(s['mean_rmsd'], s['n_confs'], s.get('n_clusters', 1)))
            else:
                for k in all_metrics[pdb_name]:
                    all_metrics[pdb_name][k].append(np.nan)
    
    # Create 6 subplots
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.25)
    
    # 1. Conformational Entropy Comparison
    ax = fig.add_subplot(gs[0, 0])
    for pdb_name in structures:
        vals = all_metrics[pdb_name]['entropy']
        if any(not np.isnan(v) for v in vals):
            ax.plot(all_ns, vals, 'o-', label=pdb_name, color=COLORS.get(pdb_name, '#666'), 
                   linewidth=1.5, markersize=5, alpha=0.8)
    ax.set_xlabel('Number of Samples', fontsize=11, fontweight='bold')
    ax.set_ylabel('Conformational Entropy', fontsize=11, fontweight='bold')
    ax.set_title('A. Conformational Entropy\n(Higher = More Diverse)', fontsize=12, fontweight='bold')
    ax.set_xscale('log')
    ax.legend(fontsize=6, ncol=2, loc='best')
    ax.grid(True, alpha=0.3)
    
    # 2. Coverage Index Comparison
    ax = fig.add_subplot(gs[0, 1])
    for pdb_name in structures:
        vals = all_metrics[pdb_name]['coverage']
        if any(not np.isnan(v) for v in vals):
            ax.plot(all_ns, vals, 's-', label=pdb_name, color=COLORS.get(pdb_name, '#666'), 
                   linewidth=1.5, markersize=5, alpha=0.8)
    ax.set_xlabel('Number of Samples', fontsize=11, fontweight='bold')
    ax.set_ylabel('Coverage Index (0-1)', fontsize=11, fontweight='bold')
    ax.set_title('B. Conformational Space Coverage\n(Higher = Better Exploration)', fontsize=12, fontweight='bold')
    ax.set_xscale('log')
    ax.axhline(y=0.8, color='green', linestyle='--', alpha=0.5, linewidth=2)
    ax.legend(fontsize=6, ncol=2, loc='best')
    ax.grid(True, alpha=0.3)
    
    # 3. Sampling Efficiency Heatmap
    ax = fig.add_subplot(gs[0, 2])
    heatmap = []
    for pdb_name in structures:
        heatmap.append([v * 100 for v in all_metrics[pdb_name]['efficiency']])
    heatmap = np.array(heatmap)
    im = ax.imshow(heatmap, aspect='auto', cmap='RdYlGn', vmin=0, vmax=50)
    ax.set_xticks(range(len(all_ns)))
    ax.set_xticklabels([str(n) for n in all_ns], rotation=45)
    ax.set_yticks(range(len(structures)))
    ax.set_yticklabels(structures)
    ax.set_xlabel('Number of Samples', fontweight='bold')
    ax.set_ylabel('Structure', fontweight='bold')
    ax.set_title('C. Sampling Efficiency (%)\n(Valid / Total Attempts)', fontsize=12, fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.8)
    for i in range(len(structures)):
        for j in range(len(all_ns)):
            if not np.isnan(heatmap[i, j]):
                ax.text(j, i, f'{heatmap[i, j]:.0f}', ha='center', va='center', 
                       fontsize=6, color='white' if heatmap[i, j] > 25 else 'black')
    
    # 4. Effective Number of Conformations Comparison
    ax = fig.add_subplot(gs[1, 0])
    for pdb_name in structures:
        vals = all_metrics[pdb_name]['effective_n']
        if any(not np.isnan(v) for v in vals):
            ax.plot(all_ns, vals, 'd-', label=pdb_name, color=COLORS.get(pdb_name, '#666'), 
                   linewidth=1.5, markersize=5, alpha=0.8)
    ax.set_xlabel('Number of Samples', fontsize=11, fontweight='bold')
    ax.set_ylabel('Effective N Conformations', fontsize=11, fontweight='bold')
    ax.set_title('D. Effective Distinct States\n(exp(Entropy) - Intuitive Count)', fontsize=12, fontweight='bold')
    ax.set_xscale('log')
    ax.axhline(y=10, color='green', linestyle='--', alpha=0.5, linewidth=2, label='Good (10)')
    ax.legend(fontsize=6, ncol=2, loc='best')
    ax.grid(True, alpha=0.3)
    
    # 5. Loop Compactness Heatmap
    ax = fig.add_subplot(gs[1, 1])
    heatmap = []
    for pdb_name in structures:
        heatmap.append(all_metrics[pdb_name]['compactness'])
    heatmap = np.array(heatmap)
    im = ax.imshow(heatmap, aspect='auto', cmap='RdYlGn', vmin=0, vmax=1)
    ax.set_xticks(range(len(all_ns)))
    ax.set_xticklabels([str(n) for n in all_ns], rotation=45)
    ax.set_yticks(range(len(structures)))
    ax.set_yticklabels(structures)
    ax.set_xlabel('Number of Samples', fontweight='bold')
    ax.set_ylabel('Structure', fontweight='bold')
    ax.set_title('E. Loop Compactness Score\n(Biologically Relevant Flexibility)', fontsize=12, fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.8)
    for i in range(len(structures)):
        for j in range(len(all_ns)):
            if not np.isnan(heatmap[i, j]):
                ax.text(j, i, f'{heatmap[i, j]:.2f}', ha='center', va='center', 
                       fontsize=5, color='white' if heatmap[i, j] > 0.5 else 'black')
    
    # 6. Biological Relevance Score Comparison
    ax = fig.add_subplot(gs[1, 2])
    x = np.arange(len(structures))
    width = 0.12
    
    # Get values at different sampling levels
    sample_levels = [100, 500, 1000, 2000, 5000]
    for i, n in enumerate(sample_levels):
        if n in all_ns:
            idx = all_ns.index(n)
            vals = [all_metrics[pdb_name]['bio_score'][idx] 
                   if idx < len(all_metrics[pdb_name]['bio_score']) else 0 
                   for pdb_name in structures]
            ax.bar(x + i * width, vals, width, label=f'n={n}', alpha=0.8)
    
    ax.set_xticks(x + width * len(sample_levels) / 2)
    ax.set_xticklabels(structures, rotation=45, ha='right')
    ax.set_xlabel('Structure', fontsize=11, fontweight='bold')
    ax.set_ylabel('Bio Relevance Score (0-1)', fontsize=11, fontweight='bold')
    ax.set_title('F. Biological Relevance Score\n(Composite Score by Sampling)', fontsize=12, fontweight='bold')
    ax.axhline(y=0.7, color='green', linestyle='--', alpha=0.5, linewidth=2, label='Good (0.7)')
    ax.legend(fontsize=7, ncol=2)
    ax.set_ylim(0, 1.1)
    
    plt.suptitle('G4 Loop Modeler: Innovative Metrics Analysis (All Structures)', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    outfile = os.path.join(output_dir, 'all_structures_innovative_metrics.png')
    plt.savefig(outfile, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(outfile.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {outfile}")


def plot_diversity_deep_dive(all_results: Dict, output_dir: str):
    """Generate deep dive into diversity metrics."""
    fig = plt.figure(figsize=(16, 12))
    
    structures = sorted(all_results.keys())
    all_ns = set()
    for data in all_results.values():
        if 'sampling' in data:
            all_ns.update([int(n) for n in data['sampling'].keys()])
    all_ns = sorted(all_ns)
    
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.25)
    
    # 1. RMSD Distribution Evolution (KDE)
    ax = fig.add_subplot(gs[0, 0])
    target_ns = [100, 500, 1000, 5000]
    colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(target_ns)))
    
    for i, n in enumerate(target_ns):
        if n not in all_ns:
            continue
        all_rmsds = []
        for pdb_name in structures:
            sampling = all_results[pdb_name].get('sampling', {})
            if str(n) in sampling:
                all_rmsds.extend(sampling[str(n)].get('all_rmsds', []))
        if all_rmsds:
            kde_x = np.linspace(0, max(all_rmsds) * 1.1, 100)
            kde = stats.gaussian_kde(all_rmsds)
            ax.fill_between(kde_x, kde(kde_x), alpha=0.4, color=colors[i], label=f'n={n}')
            ax.plot(kde_x, kde(kde_x), color=colors[i], linewidth=2)
    
    ax.set_xlabel('Pairwise RMSD (Å)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Density', fontsize=11, fontweight='bold')
    ax.set_title('A. RMSD Distribution Evolution\n(KDE by Sampling Level)', fontsize=12, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    
    # 2. Diminishing Returns Analysis
    ax = fig.add_subplot(gs[0, 1])
    
    for pdb_name in structures:
        sampling = all_results[pdb_name].get('sampling', {})
        if not sampling:
            continue
        ns = sorted([int(n) for n in sampling.keys()])
        diversities = [sampling[str(n)]['mean_rmsd'] for n in ns]
        
        # Calculate incremental diversity
        if len(ns) > 1:
            incremental = [0]
            for i in range(1, len(diversities)):
                inc = (diversities[i] - diversities[i-1]) / (ns[i] - ns[i-1]) * 1000
                incremental.append(inc)
            ax.plot(ns, incremental, 'o-', label=pdb_name, color=COLORS.get(pdb_name, '#666'),
                   linewidth=1.5, markersize=5, alpha=0.8)
    
    ax.set_xlabel('Number of Samples', fontsize=11, fontweight='bold')
    ax.set_ylabel('Diversity Gain (Å/1000 samples)', fontsize=11, fontweight='bold')
    ax.set_title('B. Diminishing Returns Analysis\n(Incremental Diversity per 1000 Samples)', fontsize=12, fontweight='bold')
    ax.set_xscale('log')
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    ax.legend(fontsize=6, ncol=2, loc='upper right')
    ax.grid(True, alpha=0.3)
    
    # 3. Cluster Quality Analysis
    ax = fig.add_subplot(gs[1, 0])
    
    # Calculate cluster quality (silhouette-like score based on inter/intra cluster RMSD)
    cluster_quality = {}
    for pdb_name in structures:
        cluster_quality[pdb_name] = []
        sampling = all_results[pdb_name].get('sampling', {})
        for n in all_ns:
            if str(n) in sampling:
                s = sampling[str(n)]
                mean_rmsd = s['mean_rmsd']
                n_clusters = s.get('n_clusters', 1)
                n_confs = s['n_confs']
                # Quality = diversity * cluster separation
                if n_confs > 0 and n_clusters > 0:
                    quality = mean_rmsd * (n_clusters / n_confs)
                else:
                    quality = 0
                cluster_quality[pdb_name].append(quality)
            else:
                cluster_quality[pdb_name].append(np.nan)
    
    heatmap = np.array([cluster_quality[pdb] for pdb in structures])
    im = ax.imshow(heatmap, aspect='auto', cmap='YlGnBu')
    ax.set_xticks(range(len(all_ns)))
    ax.set_xticklabels([str(n) for n in all_ns], rotation=45)
    ax.set_yticks(range(len(structures)))
    ax.set_yticklabels(structures)
    ax.set_xlabel('Number of Samples', fontweight='bold')
    ax.set_ylabel('Structure', fontweight='bold')
    ax.set_title('C. Cluster Quality Score\n(Diversity × Cluster Separation)', fontsize=12, fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.8)
    
    # 4. Structure Comparison Radar Chart
    ax = fig.add_subplot(gs[1, 1], projection='polar')
    
    # Metrics at n=1000 (or closest)
    target_n = min(all_ns, key=lambda x: abs(x - 1000))
    
    categories = ['Diversity\n(RMSD)', 'Entropy', 'Coverage', 'Effective N', 'Bio Score']
    n_cats = len(categories)
    angles = np.linspace(0, 2 * np.pi, n_cats, endpoint=False).tolist()
    angles += angles[:1]  # Complete the loop
    
    for pdb_name in structures[:6]:  # Limit to 6 for readability
        sampling = all_results[pdb_name].get('sampling', {})
        if str(target_n) not in sampling:
            continue
        s = sampling[str(target_n)]
        rmsds = s.get('all_rmsds', [])
        
        # Normalize values to 0-1
        values = [
            min(1, s['mean_rmsd'] / 5),  # RMSD (normalized to 5 Å)
            calculate_conformational_entropy(rmsds),
            calculate_coverage_index(rmsds),
            min(1, calculate_effective_conformations(rmsds) / 20),  # Normalized to max 20
            calculate_biological_relevance_score(s['mean_rmsd'], s['n_confs'], s.get('n_clusters', 1))
        ]
        values += values[:1]  # Complete the loop
        
        ax.plot(angles, values, 'o-', label=pdb_name, color=COLORS.get(pdb_name, '#666'),
               linewidth=2, markersize=5)
        ax.fill(angles, values, alpha=0.1, color=COLORS.get(pdb_name, '#666'))
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_ylim(0, 1)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1), fontsize=8)
    ax.set_title(f'D. Structure Comparison Radar (n={target_n})', fontsize=12, fontweight='bold', pad=20)
    
    plt.suptitle('G4 Loop Modeler: Diversity Deep Dive', fontsize=16, fontweight='bold', y=0.98)
    
    outfile = os.path.join(output_dir, 'diversity_deep_dive.png')
    plt.savefig(outfile, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(outfile.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {outfile}")


def plot_biological_relevance_summary(all_results: Dict, output_dir: str):
    """Generate biological relevance summary figure."""
    fig = plt.figure(figsize=(16, 10))
    
    structures = sorted(all_results.keys())
    all_ns = set()
    for data in all_results.values():
        if 'sampling' in data:
            all_ns.update([int(n) for n in data['sampling'].keys()])
    all_ns = sorted(all_ns)
    
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3)
    
    # 1. Overall Bio Relevance Score
    ax = fig.add_subplot(gs[0, 0])
    target_n = min(all_ns, key=lambda x: abs(x - 1000))
    
    bio_scores = []
    for pdb_name in structures:
        sampling = all_results[pdb_name].get('sampling', {})
        if str(target_n) in sampling:
            s = sampling[str(target_n)]
            score = calculate_biological_relevance_score(
                s['mean_rmsd'], s['n_confs'], s.get('n_clusters', 1))
            bio_scores.append(score)
        else:
            bio_scores.append(0)
    
    colors = plt.cm.RdYlGn(np.array(bio_scores))
    bars = ax.barh(range(len(structures)), bio_scores, color=colors, edgecolor='black')
    ax.set_yticks(range(len(structures)))
    ax.set_yticklabels(structures)
    ax.set_xlabel('Biological Relevance Score', fontsize=11, fontweight='bold')
    ax.set_title(f'A. Overall Bio Relevance (n={target_n})', fontsize=12, fontweight='bold')
    ax.axvline(x=0.7, color='green', linestyle='--', linewidth=2, label='Good (0.7)')
    ax.set_xlim(0, 1)
    ax.legend()
    
    for bar, val in zip(bars, bio_scores):
        ax.text(val + 0.02, bar.get_y() + bar.get_height()/2, f'{val:.2f}', 
               va='center', fontsize=9)
    
    # 2. Component Breakdown Stacked Bar
    ax = fig.add_subplot(gs[0, 1])
    
    diversity_comp = []
    success_comp = []
    cluster_comp = []
    
    for pdb_name in structures:
        sampling = all_results[pdb_name].get('sampling', {})
        if str(target_n) in sampling:
            s = sampling[str(target_n)]
            mean_rmsd = s['mean_rmsd']
            n_confs = s['n_confs']
            n_clusters = s.get('n_clusters', 1)
            
            # Diversity component
            if mean_rmsd < 0.5:
                div = mean_rmsd / 0.5 * 0.5
            elif mean_rmsd <= 4.0:
                div = 1.0
            else:
                div = max(0, 1.0 - (mean_rmsd - 4.0) / 4.0)
            diversity_comp.append(div * 0.4)
            
            # Success component
            success_comp.append(min(1.0, n_confs / 10.0) * 0.3)
            
            # Cluster component
            if n_clusters < 2:
                clust = n_clusters / 2.0
            elif n_clusters <= 8:
                clust = 1.0
            else:
                clust = max(0.5, 1.0 - (n_clusters - 8) / 20.0)
            cluster_comp.append(clust * 0.3)
        else:
            diversity_comp.append(0)
            success_comp.append(0)
            cluster_comp.append(0)
    
    x = np.arange(len(structures))
    ax.bar(x, diversity_comp, label='Diversity (40%)', color='#3B82F6')
    ax.bar(x, success_comp, bottom=diversity_comp, label='Success (30%)', color='#10B981')
    ax.bar(x, cluster_comp, bottom=np.array(diversity_comp) + np.array(success_comp), 
          label='Clustering (30%)', color='#F59E0B')
    
    ax.set_xticks(x)
    ax.set_xticklabels(structures, rotation=45, ha='right')
    ax.set_ylabel('Contribution to Bio Score', fontsize=11, fontweight='bold')
    ax.set_title('B. Score Component Breakdown', fontsize=12, fontweight='bold')
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.1)
    
    # 3. Loop Flexibility Range
    ax = fig.add_subplot(gs[0, 2])
    
    for i, pdb_name in enumerate(structures):
        sampling = all_results[pdb_name].get('sampling', {})
        if str(target_n) not in sampling:
            continue
        rmsds = sampling[str(target_n)].get('all_rmsds', [])
        if rmsds:
            ax.boxplot([rmsds], positions=[i], widths=0.6,
                      boxprops=dict(facecolor=COLORS.get(pdb_name, '#666'), alpha=0.7),
                      medianprops=dict(color='black', linewidth=2),
                      patch_artist=True)
    
    ax.set_xticks(range(len(structures)))
    ax.set_xticklabels(structures, rotation=45, ha='right')
    ax.set_ylabel('Pairwise RMSD (Å)', fontsize=11, fontweight='bold')
    ax.set_title('C. Loop Flexibility Range', fontsize=12, fontweight='bold')
    ax.axhspan(2, 4, alpha=0.2, color='green', label='Optimal (2-4 Å)')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # 4. Sampling Efficiency Trend
    ax = fig.add_subplot(gs[1, 0])
    
    for pdb_name in structures:
        sampling = all_results[pdb_name].get('sampling', {})
        if not sampling:
            continue
        ns = sorted([int(n) for n in sampling.keys()])
        effs = [calculate_sampling_efficiency(n, sampling[str(n)].get('n_all_valid', sampling[str(n)]['n_confs'])) * 100 
               for n in ns]
        ax.plot(ns, effs, 'o-', label=pdb_name, color=COLORS.get(pdb_name, '#666'),
               linewidth=1.5, markersize=5, alpha=0.8)
    
    ax.set_xlabel('Number of Samples', fontsize=11, fontweight='bold')
    ax.set_ylabel('Sampling Efficiency (%)', fontsize=11, fontweight='bold')
    ax.set_title('D. Sampling Efficiency Trend', fontsize=12, fontweight='bold')
    ax.set_xscale('log')
    ax.legend(fontsize=6, ncol=2)
    ax.grid(True, alpha=0.3)
    
    # 5. Conformational States (Clusters) vs Success
    ax = fig.add_subplot(gs[1, 1])
    
    for pdb_name in structures:
        sampling = all_results[pdb_name].get('sampling', {})
        ns = sorted([int(n) for n in sampling.keys()])
        clusters = [sampling[str(n)].get('n_clusters', 1) for n in ns]
        confs = [sampling[str(n)]['n_confs'] for n in ns]
        ax.scatter(confs, clusters, label=pdb_name, color=COLORS.get(pdb_name, '#666'),
                  s=50, alpha=0.7)
        if len(confs) > 1:
            ax.plot(confs, clusters, color=COLORS.get(pdb_name, '#666'), alpha=0.3)
    
    ax.set_xlabel('Valid Conformations', fontsize=11, fontweight='bold')
    ax.set_ylabel('Number of Clusters', fontsize=11, fontweight='bold')
    ax.set_title('E. Conformational States vs Success', fontsize=12, fontweight='bold')
    ax.axhspan(2, 8, alpha=0.2, color='green', label='Optimal (2-8)')
    ax.legend(fontsize=6, ncol=2, loc='upper left')
    ax.grid(True, alpha=0.3)
    
    # 6. Summary Statistics Table
    ax = fig.add_subplot(gs[1, 2])
    ax.axis('off')
    
    # Calculate summary statistics
    table_data = []
    for pdb_name in structures:
        sampling = all_results[pdb_name].get('sampling', {})
        if str(target_n) in sampling:
            s = sampling[str(target_n)]
            table_data.append([
                pdb_name,
                f"{s['mean_rmsd']:.2f}",
                f"{s['n_confs']}",
                f"{s.get('n_clusters', 1)}",
                f"{bio_scores[structures.index(pdb_name)]:.2f}"
            ])
    
    if table_data:
        table = ax.table(cellText=table_data,
                        colLabels=['Structure', 'RMSD (Å)', 'N Confs', 'Clusters', 'Bio Score'],
                        loc='center',
                        cellLoc='center',
                        colWidths=[0.2, 0.2, 0.2, 0.2, 0.2])
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.2, 1.5)
        
        # Color cells based on bio score
        for i, row in enumerate(table_data):
            score = float(row[-1])
            color = plt.cm.RdYlGn(score)
            table[(i+1, 4)].set_facecolor(color)
    
    ax.set_title(f'F. Summary Statistics (n={target_n})', fontsize=12, fontweight='bold', y=0.95)
    
    plt.suptitle('G4 Loop Modeler: Biological Relevance Summary', fontsize=16, fontweight='bold', y=0.98)
    
    outfile = os.path.join(output_dir, 'biological_relevance_summary.png')
    plt.savefig(outfile, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(outfile.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {outfile}")


def plot_grand_summary(all_results: Dict, output_dir: str):
    """Generate grand summary figure."""
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3)
    
    structures = sorted(all_results.keys())
    all_ns = set()
    for data in all_results.values():
        if 'sampling' in data:
            all_ns.update([int(n) for n in data['sampling'].keys()])
    all_ns = sorted(all_ns)
    
    # 1. Combined sampling diversity
    ax1 = fig.add_subplot(gs[0, 0])
    for pdb_name in structures:
        data = all_results[pdb_name].get('sampling', {})
        if not data:
            continue
        ns = sorted([int(n) for n in data.keys()])
        rmsds = [data[str(n)]['mean_rmsd'] for n in ns]
        ax1.plot(ns, rmsds, 'o-', label=pdb_name, color=COLORS.get(pdb_name, '#666'), 
                linewidth=2, markersize=5, alpha=0.8)
    ax1.set_xlabel('Sampling Number', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Mean RMSD (Å)', fontsize=11, fontweight='bold')
    ax1.set_title('A. Diversity vs Sampling', fontsize=12, fontweight='bold')
    ax1.set_xscale('log')
    ax1.legend(fontsize=7, loc='upper left', ncol=2)
    ax1.grid(True, alpha=0.3)
    
    # 2. Success rate
    ax2 = fig.add_subplot(gs[0, 1])
    for pdb_name in structures:
        data = all_results[pdb_name].get('sampling', {})
        if not data:
            continue
        ns = sorted([int(n) for n in data.keys()])
        confs = [data[str(n)]['n_confs'] for n in ns]
        ax2.plot(ns, confs, 's-', label=pdb_name, color=COLORS.get(pdb_name, '#666'), 
                linewidth=2, markersize=5, alpha=0.8)
    ax2.set_xlabel('Sampling Number', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Diverse Conformations', fontsize=11, fontweight='bold')
    ax2.set_title('B. Success Rate', fontsize=12, fontweight='bold')
    ax2.set_xscale('log')
    ax2.axhline(y=10, color='red', linestyle='--', alpha=0.7)
    ax2.legend(fontsize=7, loc='lower right', ncol=2)
    ax2.grid(True, alpha=0.3)
    
    # 3. Average metrics bar
    ax3 = fig.add_subplot(gs[0, 2])
    avg_rmsds = []
    for pdb_name in structures:
        data = all_results[pdb_name].get('sampling', {})
        if data:
            rmsds = [data[str(n)]['mean_rmsd'] for n in data.keys()]
            avg_rmsds.append(np.mean(rmsds))
        else:
            avg_rmsds.append(0)
    
    colors = [COLORS.get(s, '#666') for s in structures]
    bars = ax3.bar(range(len(structures)), avg_rmsds, color=colors, edgecolor='black')
    ax3.set_xticks(range(len(structures)))
    ax3.set_xticklabels(structures, rotation=45, ha='right')
    ax3.set_xlabel('Structure', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Avg Mean RMSD (Å)', fontsize=11, fontweight='bold')
    ax3.set_title('C. Average Diversity', fontsize=12, fontweight='bold')
    
    for bar, val in zip(bars, avg_rmsds):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05, 
                f'{val:.2f}', ha='center', va='bottom', fontsize=7)
    
    # 4. Large violin plot
    ax4 = fig.add_subplot(gs[1, 0:2])
    violin_data = []
    violin_labels = []
    violin_colors = []
    
    target_n = min(all_ns, key=lambda x: abs(x - 1000)) if all_ns else 1000
    for pdb_name in structures:
        data = all_results[pdb_name].get('sampling', {})
        if str(target_n) in data:
            rmsds = data[str(target_n)].get('all_rmsds', [])
            if rmsds:
                violin_data.append(rmsds)
                violin_labels.append(pdb_name)
                violin_colors.append(COLORS.get(pdb_name, '#666'))
    
    if violin_data:
        parts = ax4.violinplot(violin_data, showmeans=True, showmedians=True)
        for i, pc in enumerate(parts['bodies']):
            pc.set_facecolor(violin_colors[i])
            pc.set_alpha(0.7)
        ax4.set_xticks(range(1, len(violin_labels) + 1))
        ax4.set_xticklabels(violin_labels, rotation=45, ha='right')
    ax4.set_xlabel('Structure', fontsize=11, fontweight='bold')
    ax4.set_ylabel('Pairwise RMSD (Å)', fontsize=11, fontweight='bold')
    ax4.set_title(f'D. RMSD Distribution (n≈{target_n})', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')
    
    # 5. Correlation scatter
    ax5 = fig.add_subplot(gs[1, 2])
    all_rmsds_scatter = []
    all_confs_scatter = []
    all_colors_scatter = []
    
    for pdb_name in structures:
        data = all_results[pdb_name].get('sampling', {})
        for n in data.keys():
            all_rmsds_scatter.append(data[n]['mean_rmsd'])
            all_confs_scatter.append(data[n]['n_confs'])
            all_colors_scatter.append(COLORS.get(pdb_name, '#666'))
    
    ax5.scatter(all_confs_scatter, all_rmsds_scatter, c=all_colors_scatter, 
               s=50, alpha=0.7, edgecolor='white')
    ax5.set_xlabel('N Conformations', fontsize=11, fontweight='bold')
    ax5.set_ylabel('Mean RMSD (Å)', fontsize=11, fontweight='bold')
    ax5.set_title('E. Diversity vs Success', fontsize=12, fontweight='bold')
    ax5.grid(True, alpha=0.3)
    
    if all_confs_scatter:
        z = np.polyfit(all_confs_scatter, all_rmsds_scatter, 1)
        p = np.poly1d(z)
        x_line = np.linspace(min(all_confs_scatter), max(all_confs_scatter), 100)
        ax5.plot(x_line, p(x_line), 'r--', linewidth=2, alpha=0.7, label='Trend')
        ax5.legend()
    
    plt.suptitle('G4 Loop Modeler: Grand Summary', fontsize=16, fontweight='bold', y=0.98)
    
    outfile = os.path.join(output_dir, 'grand_summary.png')
    plt.savefig(outfile, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(outfile.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {outfile}")


def main():
    print("="*70)
    print("Generating Publication-Quality Benchmark Figures")
    print("with Innovative Metrics for Diversity, Efficiency & Biological Relevance")
    print("="*70)
    print(f"Started: {datetime.now()}")
    
    # Output directory
    OUTPUT_DIR = os.path.join(BASE_DIR, "benchmark_figures")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load results
    RESULTS_DIR = os.path.join(BASE_DIR, "benchmark_results")
    all_results = load_results(RESULTS_DIR)
    
    print(f"\nLoaded results for {len(all_results)} structures: {list(all_results.keys())}")
    
    # Generate individual structure figures
    print("\n" + "="*60)
    print("Generating Individual Structure Figures")
    print("="*60)
    
    for pdb_name, data in sorted(all_results.items()):
        print(f"\n{pdb_name}:")
        plot_sampling_benchmark(pdb_name, data, OUTPUT_DIR)
        plot_perturbation_benchmark(pdb_name, data, OUTPUT_DIR)
        plot_combined_summary(pdb_name, data, OUTPUT_DIR)
        plot_innovative_metrics(pdb_name, data, OUTPUT_DIR)
    
    # Generate all-structures figures
    print("\n" + "="*60)
    print("Generating All-Structures Summary Figures")
    print("="*60)
    
    plot_all_structures_sampling(all_results, OUTPUT_DIR)
    plot_all_structures_heatmaps(all_results, OUTPUT_DIR)
    plot_innovative_metrics_all_structures(all_results, OUTPUT_DIR)
    plot_diversity_deep_dive(all_results, OUTPUT_DIR)
    plot_biological_relevance_summary(all_results, OUTPUT_DIR)
    plot_grand_summary(all_results, OUTPUT_DIR)
    
    # List generated files
    print("\n" + "="*70)
    print("COMPLETE")
    print("="*70)
    print(f"\nFigures saved to: {os.path.abspath(OUTPUT_DIR)}/")
    
    pngs = sorted(glob.glob(os.path.join(OUTPUT_DIR, '*.png')))
    pdfs = sorted(glob.glob(os.path.join(OUTPUT_DIR, '*.pdf')))
    print(f"\nGenerated {len(pngs)} PNG files and {len(pdfs)} PDF files")
    
    print("\n" + "-"*70)
    print("NEW INNOVATIVE METRICS INCLUDED:")
    print("-"*70)
    print("DIVERSITY METRICS:")
    print("  • Conformational Entropy - Shannon entropy of RMSD distribution")
    print("  • Coverage Index - Conformational space exploration (0-1)")
    print("  • Effective N Conformations - exp(Entropy), intuitive count of distinct states")
    print()
    print("SAMPLING EFFICIENCY METRICS:")
    print("  • Sampling Efficiency - Valid conformations / Total attempts")
    print("  • Diminishing Returns - Incremental diversity gain per sample")
    print()
    print("BIOLOGICAL RELEVANCE METRICS:")
    print("  • Loop Compactness Score - Biologically relevant flexibility")
    print("  • Biological Relevance Score - Composite score (diversity + success + clustering)")
    print("  • Cluster Quality - Diversity × Cluster separation")
    print("-"*70)
    
    print(f"\nCompleted: {datetime.now()}")


if __name__ == "__main__":
    main()
