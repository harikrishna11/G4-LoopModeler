#!/usr/bin/env python3
"""
Streamlined benchmark for G4 Loop Modeler - saves all structures and metrics.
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
from typing import List, Dict
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.stats import entropy
import warnings
warnings.filterwarnings('ignore')

# Publication style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_context("paper", font_scale=1.2)
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.dpi'] = 150

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
from g4_loop_modeler import (
    FragmentAssemblyModeler, calculate_rmsd
)

# Color palette
COLORS = {
    '143D': '#E63946', '1KF1': '#2A9D8F', '1XAV': '#E9C46A', 
    '2HY9': '#8338EC', '2JPZ': '#FF006E', '2L7V': '#264653',
    '2LBY': '#F4A261', '3IBK': '#A855F7', '5MBR': '#06B6D4',
    '6KFJ': '#84CC16', '6ZL9': '#FB923C', '7CV3': '#14B8A6'
}


def calc_metrics(conformations):
    """Calculate diversity metrics."""
    if len(conformations) < 2:
        return {'mean_rmsd': 0, 'std_rmsd': 0, 'n_clusters': 1, 
                'conf_entropy': 0, 'n_confs': len(conformations), 'all_rmsds': []}
    
    n = len(conformations)
    rmsd_matrix = np.zeros((n, n))
    
    for i in range(n):
        for j in range(i+1, n):
            c1, c2 = conformations[i]['coords'], conformations[j]['coords']
            if c1.shape == c2.shape and len(c1) > 0:
                rmsd = calculate_rmsd(c1, c2)
                rmsd_matrix[i, j] = rmsd_matrix[j, i] = rmsd
    
    upper = rmsd_matrix[np.triu_indices(n, k=1)]
    
    # Clustering
    condensed = squareform(rmsd_matrix)
    Z = linkage(condensed, method='average')
    clusters = fcluster(Z, t=1.5, criterion='distance')
    
    # Entropy
    hist, _ = np.histogram(upper, bins=20, density=True)
    hist = hist[hist > 0]
    conf_entropy = entropy(hist) if len(hist) > 0 else 0
    
    # Radius of gyration
    rg_values = []
    for conf in conformations:
        coords = conf['coords']
        if len(coords) > 0:
            center = np.mean(coords, axis=0)
            rg = np.sqrt(np.mean(np.sum((coords - center)**2, axis=1)))
            rg_values.append(rg)
    
    return {
        'mean_rmsd': float(np.mean(upper)) if len(upper) > 0 else 0,
        'std_rmsd': float(np.std(upper)) if len(upper) > 0 else 0,
        'max_rmsd': float(np.max(upper)) if len(upper) > 0 else 0,
        'n_clusters': len(np.unique(clusters)),
        'conf_entropy': float(conf_entropy),
        'mean_rg': float(np.mean(rg_values)) if rg_values else 0,
        'std_rg': float(np.std(rg_values)) if rg_values else 0,
        'n_confs': len(conformations),
        'all_rmsds': upper.tolist() if len(upper) > 0 else []
    }


def save_single_pdb(outfile, conf, all_residues, pdb_name, source_n, idx):
    """Save a single conformation as PDB file."""
    # Build modified residue map
    mod_map = {}
    if 'loop_chains' in conf:
        for chain in conf['loop_chains']:
            for res in chain.residues:
                mod_map[res.num] = res
    
    with open(outfile, 'w') as f:
        f.write(f"REMARK   G4 Loop Modeler - {pdb_name} Conformation {idx}\n")
        f.write(f"REMARK   Energy: {conf.get('energy', 0):.2f}\n")
        f.write(f"REMARK   Source sampling: n={source_n}\n")
        f.write(f"MODEL     {idx:4d}\n")
        
        atom_num = 1
        for res in sorted(all_residues, key=lambda r: r.num):
            source = mod_map.get(res.num, res)
            bfactor = 50.0 if res.num in mod_map else 0.0
            
            for atom in source.atoms:
                if atom.name.strip().startswith('H'):
                    continue
                
                name = atom.name.strip()
                elem = atom.element.strip().upper() if atom.element else ''
                if not elem:
                    elem = name[0] if name[0] in 'CNOPS' else 'C'
                
                if len(name) == 1:
                    name_fmt = f" {name}  "
                elif len(name) == 2:
                    name_fmt = f" {name} "
                elif len(name) == 3:
                    name_fmt = f" {name}"
                else:
                    name_fmt = name[:4]
                
                f.write(f"ATOM  {atom_num:5d} {name_fmt:4s} {source.name:>3s} A{source.num:4d}    "
                       f"{atom.coords[0]:8.3f}{atom.coords[1]:8.3f}{atom.coords[2]:8.3f}"
                       f"  1.00{bfactor:6.2f}          {elem:>2s}\n")
                atom_num += 1
        
        f.write("TER\n")
        f.write("ENDMDL\n")


def save_pdbs(pdb_name, conformations, modeler, output_dir, prefix='ensemble'):
    """Save conformations as PDB files."""
    pdb_dir = os.path.join(output_dir, pdb_name)
    os.makedirs(pdb_dir, exist_ok=True)
    
    all_residues = list(modeler.all_residues)
    saved = []
    
    for i, conf in enumerate(conformations):
        outfile = os.path.join(pdb_dir, f'{pdb_name}_{prefix}_{i+1:04d}.pdb')
        
        # Build modified residue map
        mod_map = {}
        if 'loop_chains' in conf:
            for chain in conf['loop_chains']:
                for res in chain.residues:
                    mod_map[res.num] = res
        
        with open(outfile, 'w') as f:
            f.write(f"REMARK   G4 Loop Modeler - {pdb_name} Conformation {i+1}\n")
            f.write(f"REMARK   Energy: {conf.get('energy', 0):.2f}\n")
            if 'source_n' in conf:
                f.write(f"REMARK   Source sampling: n={conf['source_n']}\n")
            f.write(f"MODEL     {i+1:4d}\n")
            
            atom_num = 1
            for res in sorted(all_residues, key=lambda r: r.num):
                source = mod_map.get(res.num, res)
                bfactor = 50.0 if res.num in mod_map else 0.0
                
                for atom in source.atoms:
                    if atom.name.strip().startswith('H'):
                        continue
                    
                    name = atom.name.strip()
                    elem = atom.element.strip().upper() if atom.element else ''
                    if not elem:
                        elem = name[0] if name[0] in 'CNOPS' else 'C'
                    
                    # Format name
                    if len(name) == 1:
                        name_fmt = f" {name}  "
                    elif len(name) == 2:
                        name_fmt = f" {name} "
                    elif len(name) == 3:
                        name_fmt = f" {name}"
                    else:
                        name_fmt = name[:4]
                    
                    f.write(f"ATOM  {atom_num:5d} {name_fmt:4s} {source.name:>3s} A{source.num:4d}    "
                           f"{atom.coords[0]:8.3f}{atom.coords[1]:8.3f}{atom.coords[2]:8.3f}"
                           f"  1.00{bfactor:6.2f}          {elem:>2s}\n")
                    atom_num += 1
            
            f.write("TER\n")
            f.write("ENDMDL\n")
        
        saved.append(outfile)
    
    return saved


def run_benchmark(pdb_file, sampling_nums, output_dir, n_output=10, save_all=True):
    """Run benchmark for a single structure."""
    pdb_name = os.path.basename(pdb_file).replace('.pdb', '')
    print(f"\n{'='*60}")
    print(f"Processing: {pdb_name}")
    print(f"{'='*60}")
    
    results = {'pdb_name': pdb_name, 'sampling': {}, 'pdb_files': [], 'all_confs_files': []}
    best_confs = None
    best_modeler = None
    best_n = 0
    total_saved = 0
    
    # Create output directories upfront
    all_dir = os.path.join(output_dir, 'all_conformations', pdb_name)
    ens_dir = os.path.join(output_dir, 'ensembles', pdb_name)
    os.makedirs(all_dir, exist_ok=True)
    os.makedirs(ens_dir, exist_ok=True)
    
    for n in sampling_nums:
        print(f"  n={n}...", end=" ", flush=True)
        try:
            modeler = FragmentAssemblyModeler(pdb_file, n_conformations=n, 
                                              n_output=n_output, rmsd_threshold=1.5)
            # Get both diverse and all valid conformations in one call
            diverse_confs, all_confs = modeler.run(return_all=True)
            
            if diverse_confs:
                metrics = calc_metrics(diverse_confs)
                metrics['n_samples'] = n
                metrics['n_all_valid'] = len(all_confs)
                results['sampling'][n] = metrics
                print(f"{len(all_confs)} valid, {metrics['n_confs']} diverse, "
                      f"RMSD={metrics['mean_rmsd']:.2f}Å, clusters={metrics['n_clusters']}")
                
                # Save ALL valid conformations IMMEDIATELY for this sampling level
                if save_all and all_confs:
                    for i, conf in enumerate(all_confs):
                        conf['source_n'] = n
                        outfile = os.path.join(all_dir, f'{pdb_name}_n{n}_{i+1:04d}.pdb')
                        save_single_pdb(outfile, conf, modeler.all_residues, pdb_name, n, i+1)
                        total_saved += 1
                    results['all_confs_files'].append(f"n={n}: {len(all_confs)} files")
                
                if best_confs is None or metrics['mean_rmsd'] > \
                   results['sampling'].get(best_n, {}).get('mean_rmsd', 0):
                    best_confs = diverse_confs
                    best_modeler = modeler
                    best_n = n
            else:
                print("0 confs")
        except Exception as e:
            print(f"Error: {str(e)[:60]}")
            import traceback
            traceback.print_exc()
    
    # Save best diverse conformations
    if best_confs and best_modeler:
        saved = save_pdbs(pdb_name, best_confs, best_modeler, os.path.join(output_dir, 'ensembles'))
        results['pdb_files'] = saved
        results['best_n'] = best_n
        print(f"  ✓ Saved {len(saved)} diverse PDB files")
    
    print(f"  ✓ Total valid conformations saved: {total_saved}")
    
    return results


def plot_all(all_results, output_dir):
    """Generate publication figures."""
    structures = sorted(all_results.keys())
    all_n = sorted(set(n for r in all_results.values() for n in r.get('sampling', {}).keys()))
    
    if not all_n:
        print("No results to plot")
        return
    
    # Figure 1: Main comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # 1a. RMSD vs Sampling
    ax = axes[0, 0]
    for name in structures:
        data = all_results[name].get('sampling', {})
        if not data:
            continue
        ns = sorted(data.keys())
        rmsds = [data[n]['mean_rmsd'] for n in ns]
        ax.plot(ns, rmsds, 'o-', label=name, color=COLORS.get(name, '#666'), linewidth=2, markersize=6)
    ax.set_xlabel('Number of Samples', fontweight='bold')
    ax.set_ylabel('Mean Pairwise RMSD (Å)', fontweight='bold')
    ax.set_title('A. Conformational Diversity vs Sampling', fontweight='bold')
    ax.set_xscale('log')
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    
    # 1b. Number of clusters
    ax = axes[0, 1]
    for name in structures:
        data = all_results[name].get('sampling', {})
        if not data:
            continue
        ns = sorted(data.keys())
        clusters = [data[n]['n_clusters'] for n in ns]
        ax.plot(ns, clusters, 's-', label=name, color=COLORS.get(name, '#666'), linewidth=2, markersize=6)
    ax.set_xlabel('Number of Samples', fontweight='bold')
    ax.set_ylabel('Number of Clusters', fontweight='bold')
    ax.set_title('B. Conformational States vs Sampling', fontweight='bold')
    ax.set_xscale('log')
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    
    # 1c. Heatmap - Mean RMSD
    ax = axes[1, 0]
    heatmap = []
    for name in structures:
        row = []
        data = all_results[name].get('sampling', {})
        for n in all_n:
            row.append(data.get(n, {}).get('mean_rmsd', np.nan))
        heatmap.append(row)
    
    heatmap = np.array(heatmap)
    im = ax.imshow(heatmap, aspect='auto', cmap='YlOrRd')
    ax.set_xticks(range(len(all_n)))
    ax.set_xticklabels([str(n) for n in all_n], rotation=45)
    ax.set_yticks(range(len(structures)))
    ax.set_yticklabels(structures)
    ax.set_xlabel('Sampling Number', fontweight='bold')
    ax.set_ylabel('Structure', fontweight='bold')
    ax.set_title('C. Mean RMSD Heatmap (Å)', fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.8)
    
    for i in range(len(structures)):
        for j in range(len(all_n)):
            if not np.isnan(heatmap[i, j]):
                ax.text(j, i, f'{heatmap[i, j]:.1f}', ha='center', va='center', fontsize=7,
                       color='white' if heatmap[i, j] > 2 else 'black')
    
    # 1d. Violin plot at n=1000
    ax = axes[1, 1]
    target_n = min(all_n, key=lambda x: abs(x - 1000))
    violin_data = []
    violin_labels = []
    violin_colors = []
    
    for name in structures:
        data = all_results[name].get('sampling', {})
        if target_n in data and data[target_n]['all_rmsds']:
            violin_data.append(data[target_n]['all_rmsds'])
            violin_labels.append(name)
            violin_colors.append(COLORS.get(name, '#666'))
    
    if violin_data:
        parts = ax.violinplot(violin_data, showmeans=True, showmedians=True)
        for i, pc in enumerate(parts['bodies']):
            pc.set_facecolor(violin_colors[i])
            pc.set_alpha(0.7)
        ax.set_xticks(range(1, len(violin_labels) + 1))
        ax.set_xticklabels(violin_labels, rotation=45, ha='right')
    ax.set_xlabel('Structure', fontweight='bold')
    ax.set_ylabel('Pairwise RMSD (Å)', fontweight='bold')
    ax.set_title(f'D. RMSD Distribution (n={target_n})', fontweight='bold')
    
    plt.suptitle('G4 Loop Modeler: Comprehensive Benchmark', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'benchmark_comparison.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'benchmark_comparison.pdf'), bbox_inches='tight')
    plt.close()
    
    # Figure 2: Individual structure plots
    for name in structures:
        data = all_results[name].get('sampling', {})
        if not data:
            continue
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        ns = sorted(data.keys())
        
        # RMSD
        ax = axes[0, 0]
        rmsds = [data[n]['mean_rmsd'] for n in ns]
        stds = [data[n]['std_rmsd'] for n in ns]
        ax.errorbar(ns, rmsds, yerr=stds, marker='o', capsize=5, linewidth=2, color='#2E86AB')
        ax.set_xlabel('Samples', fontweight='bold')
        ax.set_ylabel('Mean RMSD (Å)', fontweight='bold')
        ax.set_title('A. Diversity', fontweight='bold')
        ax.set_xscale('log')
        ax.grid(True, alpha=0.3)
        
        # Rg
        ax = axes[0, 1]
        rgs = [data[n]['mean_rg'] for n in ns]
        rg_stds = [data[n]['std_rg'] for n in ns]
        ax.errorbar(ns, rgs, yerr=rg_stds, marker='s', capsize=5, linewidth=2, color='#E94F37')
        ax.set_xlabel('Samples', fontweight='bold')
        ax.set_ylabel('Radius of Gyration (Å)', fontweight='bold')
        ax.set_title('B. Compactness', fontweight='bold')
        ax.set_xscale('log')
        ax.grid(True, alpha=0.3)
        
        # Clusters
        ax = axes[0, 2]
        clusters = [data[n]['n_clusters'] for n in ns]
        ax.plot(ns, clusters, marker='D', linewidth=2, color='#A23B72')
        ax.set_xlabel('Samples', fontweight='bold')
        ax.set_ylabel('Clusters', fontweight='bold')
        ax.set_title('C. States', fontweight='bold')
        ax.set_xscale('log')
        ax.grid(True, alpha=0.3)
        
        # Conformations
        ax = axes[1, 0]
        nconfs = [data[n]['n_confs'] for n in ns]
        ax.bar(range(len(ns)), nconfs, color='#06B6D4')
        ax.set_xticks(range(len(ns)))
        ax.set_xticklabels([str(n) for n in ns], rotation=45)
        ax.set_xlabel('Samples', fontweight='bold')
        ax.set_ylabel('Valid Conformations', fontweight='bold')
        ax.set_title('D. Success Rate', fontweight='bold')
        ax.axhline(y=10, color='red', linestyle='--', alpha=0.7)
        
        # Entropy
        ax = axes[1, 1]
        entropies = [data[n]['conf_entropy'] for n in ns]
        ax.plot(ns, entropies, marker='^', linewidth=2, color='#F6AE2D')
        ax.set_xlabel('Samples', fontweight='bold')
        ax.set_ylabel('Conformational Entropy', fontweight='bold')
        ax.set_title('E. Sampling Quality', fontweight='bold')
        ax.set_xscale('log')
        ax.grid(True, alpha=0.3)
        
        # Violin
        ax = axes[1, 2]
        violin_data = [data[n]['all_rmsds'] for n in ns if data[n]['all_rmsds']]
        violin_labels = [str(n) for n in ns if data[n]['all_rmsds']]
        if violin_data:
            parts = ax.violinplot(violin_data, showmeans=True)
            ax.set_xticks(range(1, len(violin_labels) + 1))
            ax.set_xticklabels(violin_labels, rotation=45)
        ax.set_xlabel('Samples', fontweight='bold')
        ax.set_ylabel('RMSD (Å)', fontweight='bold')
        ax.set_title('F. Distribution', fontweight='bold')
        
        plt.suptitle(f'{name} Benchmark', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{name}_benchmark.png'), dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(output_dir, f'{name}_benchmark.pdf'), bbox_inches='tight')
        plt.close()
    
    print(f"\nSaved figures to {output_dir}/")


def main():
    print("="*70)
    print("G4 Loop Modeler Benchmark")
    print("="*70)
    print(f"Started: {datetime.now()}")
    
    OUTPUT_DIR = os.path.join(BASE_DIR, "benchmark_results")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Find PDBs
    pdb_files = sorted(glob.glob("*.pdb"))
    pdb_files = [f for f in pdb_files if 'test' not in f.lower() and 'clean' not in f.lower()]
    print(f"\nFound {len(pdb_files)} PDB files")
    
    # Sampling numbers
    SAMPLING = [100, 500, 1000, 2000, 3000, 5000]
    
    all_results = {}
    
    for pdb_file in pdb_files:
        try:
            results = run_benchmark(pdb_file, SAMPLING, OUTPUT_DIR, n_output=10)
            pdb_name = results['pdb_name']
            all_results[pdb_name] = results
            
            # Save individual JSON
            with open(os.path.join(OUTPUT_DIR, f'{pdb_name}_results.json'), 'w') as f:
                json.dump({k: v for k, v in results.items() if k != 'pdb_files'}, f, indent=2)
                
        except Exception as e:
            print(f"  Failed: {e}")
    
    # Save combined results
    combined = {k: {kk: vv for kk, vv in v.items() if kk != 'pdb_files'} 
                for k, v in all_results.items()}
    with open(os.path.join(OUTPUT_DIR, 'all_benchmark_results.json'), 'w') as f:
        json.dump(combined, f, indent=2)
    
    # Generate plots
    print("\n" + "="*60)
    print("Generating figures...")
    plot_all(all_results, OUTPUT_DIR)
    
    # Summary table
    print("\n" + "="*70)
    print("BENCHMARK SUMMARY")
    print("="*70)
    print(f"{'Structure':<10} {'Best n':>8} {'RMSD':>8} {'Clusters':>10} {'Diverse':>8} {'Total':>8}")
    print("-"*60)
    for name, results in sorted(all_results.items()):
        sampling = results.get('sampling', {})
        if sampling:
            best_n = max(sampling.keys(), key=lambda n: sampling[n]['mean_rmsd'])
            rmsd = sampling[best_n]['mean_rmsd']
            clusters = sampling[best_n]['n_clusters']
            n_diverse = len(results.get('pdb_files', []))
            n_all = len(results.get('all_confs_files', []))
            print(f"{name:<10} {best_n:>8} {rmsd:>8.2f} {clusters:>10} {n_diverse:>8} {n_all:>8}")
    
    # List saved files
    ens_dir = os.path.join(OUTPUT_DIR, 'ensembles')
    if os.path.exists(ens_dir):
        print(f"\nDiverse ensemble files saved to: {ens_dir}/")
        for d in sorted(os.listdir(ens_dir)):
            if os.path.isdir(os.path.join(ens_dir, d)):
                n = len(glob.glob(os.path.join(ens_dir, d, '*.pdb')))
                print(f"  {d}/: {n} PDB files")
    
    all_dir = os.path.join(OUTPUT_DIR, 'all_conformations')
    if os.path.exists(all_dir):
        print(f"\nAll valid conformations saved to: {all_dir}/")
        for d in sorted(os.listdir(all_dir)):
            if os.path.isdir(os.path.join(all_dir, d)):
                n = len(glob.glob(os.path.join(all_dir, d, '*.pdb')))
                print(f"  {d}/: {n} PDB files")
    
    print(f"\nCompleted: {datetime.now()}")


if __name__ == "__main__":
    main()
