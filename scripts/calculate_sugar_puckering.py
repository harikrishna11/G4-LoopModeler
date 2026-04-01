#!/usr/bin/env python3
"""
Calculate sugar puckering angles for G-quadruplex structures.

Sugar puckering is characterized by the pseudorotation phase angle (P) 
calculated from the five endocyclic torsion angles of the ribose/deoxyribose ring.

Pseudorotation angle interpretation:
- P ≈ 0-36° (C3'-endo, N-type) - typical of A-form RNA
- P ≈ 144-180° (C2'-endo, S-type) - typical of B-form DNA
"""

import os
import glob
import json
import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
import warnings

# Resolve paths relative to package root
BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
warnings.filterwarnings('ignore')

# Sugar atom names
SUGAR_ATOMS = ["C1'", "C2'", "C3'", "C4'", "O4'"]


def read_pdb_atoms(pdb_file: str) -> Dict[int, Dict[str, np.ndarray]]:
    """Read PDB file and extract atom coordinates by residue."""
    residues = defaultdict(dict)
    
    with open(pdb_file, 'r') as f:
        for line in f:
            if line.startswith('ATOM') or line.startswith('HETATM'):
                try:
                    atom_name = line[12:16].strip()
                    res_num = int(line[22:26])
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                    residues[res_num][atom_name] = np.array([x, y, z])
                except (ValueError, IndexError):
                    continue
            elif line.startswith('ENDMDL'):
                break  # Only read first model
    
    return dict(residues)


def calculate_dihedral(p1: np.ndarray, p2: np.ndarray, 
                       p3: np.ndarray, p4: np.ndarray) -> float:
    """Calculate dihedral angle between four points in degrees."""
    b1 = p2 - p1
    b2 = p3 - p2
    b3 = p4 - p3
    
    n1 = np.cross(b1, b2)
    n2 = np.cross(b2, b3)
    
    n1_norm = np.linalg.norm(n1)
    n2_norm = np.linalg.norm(n2)
    
    if n1_norm < 1e-8 or n2_norm < 1e-8:
        return 0.0
    
    n1 = n1 / n1_norm
    n2 = n2 / n2_norm
    
    m1 = np.cross(n1, b2 / np.linalg.norm(b2))
    
    x = np.dot(n1, n2)
    y = np.dot(m1, n2)
    
    return np.degrees(np.arctan2(y, x))


def calculate_pseudorotation(residue_atoms: Dict[str, np.ndarray]) -> Tuple[float, float]:
    """
    Calculate pseudorotation phase angle (P) and amplitude (tau_m) for a nucleotide.
    
    Returns:
        Tuple of (P, tau_m) in degrees
    """
    # Check if all sugar atoms are present
    required = ["C1'", "C2'", "C3'", "C4'", "O4'"]
    for atom in required:
        if atom not in residue_atoms:
            return None, None
    
    c1 = residue_atoms["C1'"]
    c2 = residue_atoms["C2'"]
    c3 = residue_atoms["C3'"]
    c4 = residue_atoms["C4'"]
    o4 = residue_atoms["O4'"]
    
    # Calculate the five endocyclic torsion angles (nu0 to nu4)
    # nu0: C4'-O4'-C1'-C2'
    nu0 = calculate_dihedral(c4, o4, c1, c2)
    # nu1: O4'-C1'-C2'-C3'
    nu1 = calculate_dihedral(o4, c1, c2, c3)
    # nu2: C1'-C2'-C3'-C4'
    nu2 = calculate_dihedral(c1, c2, c3, c4)
    # nu3: C2'-C3'-C4'-O4'
    nu3 = calculate_dihedral(c2, c3, c4, o4)
    # nu4: C3'-C4'-O4'-C1'
    nu4 = calculate_dihedral(c3, c4, o4, c1)
    
    # Calculate pseudorotation phase angle P using Altona-Sundaralingam formula
    sin36 = np.sin(np.radians(36))
    sin72 = np.sin(np.radians(72))
    
    # P = arctan2((nu4 + nu1) - (nu3 + nu0), 2*nu2*(sin36 + sin72))
    numerator = (nu4 + nu1) - (nu3 + nu0)
    denominator = 2 * nu2 * (sin36 + sin72)
    
    if abs(denominator) < 1e-8:
        P = 0.0
    else:
        P = np.degrees(np.arctan2(numerator, denominator))
    
    # Normalize P to 0-360 range
    if P < 0:
        P += 360
    
    # Calculate amplitude tau_m
    if abs(np.cos(np.radians(P))) > 0.1:
        tau_m = nu2 / np.cos(np.radians(P))
    else:
        # Use alternative formula when cos(P) is small
        tau_m = nu3 / np.cos(np.radians(P - 144))
    
    tau_m = abs(tau_m)
    
    return P, tau_m


def classify_pucker(P: float) -> str:
    """Classify sugar pucker based on pseudorotation angle."""
    if P is None:
        return "Unknown"
    
    # Standard ranges
    if 0 <= P < 36 or P >= 324:
        return "C3'-endo (N)"
    elif 36 <= P < 72:
        return "C4'-exo"
    elif 72 <= P < 108:
        return "O4'-endo"
    elif 108 <= P < 144:
        return "C1'-exo"
    elif 144 <= P < 180:
        return "C2'-endo (S)"
    elif 180 <= P < 216:
        return "C3'-exo"
    elif 216 <= P < 252:
        return "C4'-endo"
    elif 252 <= P < 288:
        return "O4'-exo"
    elif 288 <= P < 324:
        return "C1'-endo"
    return "Unknown"


def analyze_structure(pdb_file: str) -> Dict:
    """Analyze sugar puckering for all residues in a structure."""
    residues = read_pdb_atoms(pdb_file)
    
    results = {
        'file': pdb_file,
        'residues': {},
        'mean_P': None,
        'std_P': None,
        'pucker_distribution': defaultdict(int)
    }
    
    P_values = []
    tau_values = []
    
    for res_num, atoms in sorted(residues.items()):
        P, tau_m = calculate_pseudorotation(atoms)
        if P is not None:
            pucker_class = classify_pucker(P)
            results['residues'][res_num] = {
                'P': P,
                'tau_m': tau_m,
                'class': pucker_class
            }
            P_values.append(P)
            tau_values.append(tau_m)
            results['pucker_distribution'][pucker_class] += 1
    
    if P_values:
        # Handle circular mean for angles
        sin_sum = np.sum(np.sin(np.radians(P_values)))
        cos_sum = np.sum(np.cos(np.radians(P_values)))
        results['mean_P'] = np.degrees(np.arctan2(sin_sum, cos_sum)) % 360
        results['std_P'] = np.std(P_values)
        results['mean_tau'] = np.mean(tau_values)
        results['n_residues'] = len(P_values)
    
    return results


def compare_puckering(initial: Dict, sampled_list: List[Dict]) -> Dict:
    """Compare sugar puckering between initial and sampled structures."""
    comparison = {
        'initial_mean_P': initial['mean_P'],
        'initial_std_P': initial['std_P'],
        'sampled_mean_P': [],
        'sampled_std_P': [],
        'delta_P_per_residue': defaultdict(list),
        'pucker_changes': defaultdict(lambda: defaultdict(int))
    }
    
    for sampled in sampled_list:
        if sampled['mean_P'] is not None:
            comparison['sampled_mean_P'].append(sampled['mean_P'])
            comparison['sampled_std_P'].append(sampled['std_P'])
            
            # Per-residue comparison
            for res_num in initial['residues']:
                if res_num in sampled['residues']:
                    init_P = initial['residues'][res_num]['P']
                    samp_P = sampled['residues'][res_num]['P']
                    
                    # Calculate angular difference (handle wraparound)
                    delta = samp_P - init_P
                    if delta > 180:
                        delta -= 360
                    elif delta < -180:
                        delta += 360
                    
                    comparison['delta_P_per_residue'][res_num].append(delta)
                    
                    # Track pucker class changes
                    init_class = initial['residues'][res_num]['class']
                    samp_class = sampled['residues'][res_num]['class']
                    comparison['pucker_changes'][res_num][(init_class, samp_class)] += 1
    
    # Compute statistics
    if comparison['sampled_mean_P']:
        comparison['overall_sampled_mean_P'] = np.mean(comparison['sampled_mean_P'])
        comparison['overall_sampled_std_P'] = np.std(comparison['sampled_mean_P'])
        
        # Mean absolute change in P per residue
        mean_deltas = []
        for res_num, deltas in comparison['delta_P_per_residue'].items():
            mean_deltas.append(np.mean(np.abs(deltas)))
        comparison['mean_absolute_delta_P'] = np.mean(mean_deltas) if mean_deltas else 0
        comparison['max_delta_P'] = np.max([np.max(np.abs(d)) for d in comparison['delta_P_per_residue'].values()]) if comparison['delta_P_per_residue'] else 0
    
    return comparison


def main():
    print("="*80)
    print("SUGAR PUCKERING ANALYSIS FOR G-QUADRUPLEX BENCHMARK")
    print("="*80)
    
    # Find all original PDB files
    pdb_files = sorted(glob.glob("*.pdb"))
    pdb_files = [f for f in pdb_files if not any(x in f.lower() for x in ['test', 'clean', 'minimized'])]
    
    all_results = {}
    summary_data = []
    
    for pdb_file in pdb_files:
        pdb_name = os.path.basename(pdb_file).replace('.pdb', '')
        print(f"\n{'='*60}")
        print(f"Analyzing: {pdb_name}")
        print(f"{'='*60}")
        
        # Analyze initial structure
        initial = analyze_structure(pdb_file)
        
        if initial['mean_P'] is None:
            print(f"  Could not analyze initial structure")
            continue
        
        print(f"\nInitial Structure:")
        print(f"  Mean P: {initial['mean_P']:.1f}° ± {initial['std_P']:.1f}°")
        print(f"  Mean amplitude (τm): {initial.get('mean_tau', 0):.1f}°")
        print(f"  Residues analyzed: {initial['n_residues']}")
        print(f"  Pucker distribution:")
        for pucker, count in sorted(initial['pucker_distribution'].items()):
            print(f"    {pucker}: {count}")
        
        # Find and analyze sampled conformations
        conf_dir = fos.path.join(BASE_DIR, "benchmark_results") + "/all_conformations/{pdb_name}"
        if os.path.exists(conf_dir):
            conf_files = sorted(glob.glob(os.path.join(conf_dir, "*.pdb")))[:100]  # Sample up to 100
            
            if conf_files:
                print(f"\nAnalyzing {len(conf_files)} sampled conformations...")
                sampled_results = []
                for cf in conf_files:
                    try:
                        sampled = analyze_structure(cf)
                        if sampled['mean_P'] is not None:
                            sampled_results.append(sampled)
                    except Exception as e:
                        continue
                
                if sampled_results:
                    comparison = compare_puckering(initial, sampled_results)
                    
                    print(f"\nSampled Conformations Statistics:")
                    print(f"  Mean P: {comparison['overall_sampled_mean_P']:.1f}° ± {comparison['overall_sampled_std_P']:.1f}°")
                    print(f"  Mean absolute ΔP per residue: {comparison['mean_absolute_delta_P']:.1f}°")
                    print(f"  Maximum |ΔP| observed: {comparison['max_delta_P']:.1f}°")
                    
                    # Detailed per-residue changes
                    print(f"\nPer-Residue Sugar Puckering Changes:")
                    print(f"  {'Res':<6} {'Initial P':>12} {'Sampled P':>12} {'ΔP (mean)':>12} {'ΔP (max)':>12}")
                    print(f"  {'-'*54}")
                    
                    for res_num in sorted(initial['residues'].keys()):
                        if res_num in comparison['delta_P_per_residue']:
                            init_P = initial['residues'][res_num]['P']
                            deltas = comparison['delta_P_per_residue'][res_num]
                            mean_delta = np.mean(deltas)
                            max_delta = np.max(np.abs(deltas))
                            mean_sampled = init_P + mean_delta
                            print(f"  {res_num:<6} {init_P:>12.1f}° {mean_sampled:>12.1f}° {mean_delta:>+12.1f}° {max_delta:>12.1f}°")
                    
                    # Store results
                    all_results[pdb_name] = {
                        'initial': {
                            'mean_P': initial['mean_P'],
                            'std_P': initial['std_P'],
                            'mean_tau': initial.get('mean_tau', 0),
                            'n_residues': initial['n_residues'],
                            'pucker_distribution': dict(initial['pucker_distribution']),
                            'per_residue': {str(k): v for k, v in initial['residues'].items()}
                        },
                        'comparison': {
                            'n_conformations_analyzed': len(sampled_results),
                            'overall_sampled_mean_P': comparison['overall_sampled_mean_P'],
                            'overall_sampled_std_P': comparison['overall_sampled_std_P'],
                            'mean_absolute_delta_P': comparison['mean_absolute_delta_P'],
                            'max_delta_P': comparison['max_delta_P'],
                            'delta_P_per_residue': {str(k): {'mean': np.mean(v), 'std': np.std(v), 'max': np.max(np.abs(v))} 
                                                   for k, v in comparison['delta_P_per_residue'].items()}
                        }
                    }
                    
                    summary_data.append({
                        'PDB': pdb_name,
                        'Initial_P': initial['mean_P'],
                        'Initial_std': initial['std_P'],
                        'Sampled_P': comparison['overall_sampled_mean_P'],
                        'Sampled_std': comparison['overall_sampled_std_P'],
                        'Mean_Delta_P': comparison['mean_absolute_delta_P'],
                        'Max_Delta_P': comparison['max_delta_P'],
                        'N_residues': initial['n_residues']
                    })
    
    # Print summary table
    print("\n" + "="*100)
    print("SUMMARY TABLE: Sugar Puckering Analysis")
    print("="*100)
    print(f"{'PDB':<8} {'Init P (°)':<12} {'Init σ':<10} {'Samp P (°)':<12} {'Samp σ':<10} {'|ΔP| mean':<12} {'|ΔP| max':<12} {'N_res':<8}")
    print("-"*100)
    
    for row in summary_data:
        print(f"{row['PDB']:<8} {row['Initial_P']:<12.1f} {row['Initial_std']:<10.1f} "
              f"{row['Sampled_P']:<12.1f} {row['Sampled_std']:<10.1f} "
              f"{row['Mean_Delta_P']:<12.1f} {row['Max_Delta_P']:<12.1f} {row['N_residues']:<8}")
    
    print("="*100)
    
    # Calculate overall statistics
    if summary_data:
        mean_delta = np.mean([r['Mean_Delta_P'] for r in summary_data])
        max_delta = np.max([r['Max_Delta_P'] for r in summary_data])
        print(f"\nOverall Statistics:")
        print(f"  Average mean |ΔP| across all structures: {mean_delta:.1f}°")
        print(f"  Maximum |ΔP| observed across all structures: {max_delta:.1f}°")
    
    # Save results
    output_file = os.path.join(BASE_DIR, "benchmark_results") + "/sugar_puckering_analysis.json"
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nDetailed results saved to: {output_file}")
    
    return all_results, summary_data


if __name__ == "__main__":
    results, summary = main()
