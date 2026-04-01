#!/usr/bin/env python3
"""
Calculate advanced efficiency and biological relevance metrics from existing conformations.
This script reads the already-generated PDB conformations and computes additional metrics
without needing to re-run the benchmark.

New Metrics Added:
- Sampling Efficiency: Throughput, Unique Structure Ratio, Exploration/Exploitation, Convergence Rate
- Biological Relevance: End-to-End Distance, Backbone Torsions, H-bond Potential, SASA estimates
"""

import os
import json
import glob
import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
from scipy import stats
from scipy.optimize import curve_fit
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster
import warnings
warnings.filterwarnings('ignore')

# Base paths
BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RESULTS_DIR = os.path.join(BASE_DIR, "benchmark_results")
CONFORMATIONS_DIR = os.path.join(RESULTS_DIR, "all_conformations")


# =============================================================================
# PDB PARSING UTILITIES
# =============================================================================

def parse_pdb_atoms(pdb_file: str) -> Dict:
    """Parse PDB file and return atom coordinates organized by residue."""
    atoms = []
    residues = defaultdict(list)
    
    try:
        with open(pdb_file, 'r') as f:
            for line in f:
                if line.startswith('ATOM') or line.startswith('HETATM'):
                    try:
                        atom_name = line[12:16].strip()
                        res_name = line[17:20].strip()
                        chain = line[21] if len(line) > 21 else 'A'
                        res_num = int(line[22:26].strip())
                        x = float(line[30:38])
                        y = float(line[38:46])
                        z = float(line[46:54])
                        
                        atom_info = {
                            'name': atom_name,
                            'res_name': res_name,
                            'chain': chain,
                            'res_num': res_num,
                            'coords': np.array([x, y, z])
                        }
                        atoms.append(atom_info)
                        residues[(chain, res_num)].append(atom_info)
                    except (ValueError, IndexError):
                        continue
    except Exception as e:
        return {'atoms': [], 'residues': {}}
    
    return {'atoms': atoms, 'residues': dict(residues)}


def get_backbone_atoms(residues: Dict) -> List[np.ndarray]:
    """Extract backbone heavy atoms (P, C4', C1') for each residue."""
    backbone_coords = []
    for key in sorted(residues.keys()):
        res_atoms = residues[key]
        backbone = {}
        for atom in res_atoms:
            if atom['name'] in ["P", "C4'", "C1'", "O3'", "O5'"]:
                backbone[atom['name']] = atom['coords']
        if backbone:
            backbone_coords.append(backbone)
    return backbone_coords


def calculate_rmsd(coords1: np.ndarray, coords2: np.ndarray) -> float:
    """Calculate RMSD between two coordinate sets."""
    if len(coords1) != len(coords2) or len(coords1) == 0:
        return float('inf')
    diff = coords1 - coords2
    return np.sqrt(np.mean(np.sum(diff**2, axis=1)))


# =============================================================================
# SAMPLING EFFICIENCY METRICS
# =============================================================================

def calculate_sampling_throughput(n_valid: int, n_samples: int, time_estimate: float = None) -> float:
    """
    Calculate sampling throughput: valid conformations per unit time/samples.
    
    Θ = N_valid / t (or N_valid / N_samples if time not available)
    """
    if n_samples == 0:
        return 0.0
    return n_valid / n_samples


def calculate_unique_structure_ratio(all_rmsds: List[float], rmsd_threshold: float = 0.5) -> float:
    """
    Calculate Unique Structure Ratio (USR).
    
    USR = N_unique / N_valid
    
    Two structures are considered the same if their RMSD < threshold.
    """
    if not all_rmsds:
        return 0.0
    
    n_total = len(all_rmsds)
    # Estimate unique structures based on RMSD distribution
    # Structures with similar RMSDs to reference might be duplicates
    rmsd_array = np.array(all_rmsds)
    
    # Use pairwise differences - if RMSDs are very similar, structures may be similar
    # This is an approximation without full pairwise RMSD matrix
    n_unique = 1
    sorted_rmsds = np.sort(rmsd_array)
    for i in range(1, len(sorted_rmsds)):
        if abs(sorted_rmsds[i] - sorted_rmsds[i-1]) > rmsd_threshold:
            n_unique += 1
    
    return n_unique / n_total if n_total > 0 else 0.0


def calculate_exploration_exploitation_ratio(mean_rmsd: float, std_rmsd: float, 
                                              optimal_rmsd: float = 2.5) -> float:
    """
    Calculate Exploration vs Exploitation ratio (E²).
    
    E² = (Diversity achieved) / (Bias toward optimal region)
    
    High E² = more exploration (diverse sampling)
    Low E² = more exploitation (focused near optimal)
    """
    if std_rmsd == 0 or mean_rmsd == 0:
        return 1.0
    
    # Diversity component: std/mean (coefficient of variation)
    exploration = std_rmsd / mean_rmsd
    
    # Exploitation: how close mean is to optimal
    exploitation = 1.0 / (1.0 + abs(mean_rmsd - optimal_rmsd))
    
    if exploitation == 0:
        return float('inf')
    
    return exploration / exploitation


def calculate_convergence_rate(sampling_data: Dict) -> Tuple[float, float, float]:
    """
    Fit diversity vs samples to exponential model:
    D(N) = D_∞ * (1 - exp(-N/τ))
    
    Returns: (D_infinity, tau, r_squared)
    - D_∞: Maximum achievable diversity
    - τ: Number of samples to reach 63% of max
    - r²: Fit quality
    """
    ns = sorted([int(k) for k in sampling_data.keys()])
    diversities = [sampling_data[str(n)].get('mean_rmsd', 0) for n in ns]
    
    if len(ns) < 3:
        return (max(diversities) if diversities else 0, 100, 0)
    
    try:
        def exp_model(x, d_inf, tau):
            return d_inf * (1 - np.exp(-np.array(x) / tau))
        
        # Initial guess
        d_inf_guess = max(diversities) * 1.2
        tau_guess = ns[len(ns)//2]
        
        popt, pcov = curve_fit(exp_model, ns, diversities, 
                               p0=[d_inf_guess, tau_guess],
                               bounds=([0, 1], [10, 10000]),
                               maxfev=5000)
        
        d_inf, tau = popt
        
        # Calculate R²
        predicted = exp_model(ns, d_inf, tau)
        ss_res = np.sum((np.array(diversities) - predicted)**2)
        ss_tot = np.sum((np.array(diversities) - np.mean(diversities))**2)
        r_sq = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        return (d_inf, tau, max(0, r_sq))
    except Exception:
        return (max(diversities) if diversities else 0, 100, 0)


def calculate_sampling_efficiency_index(eta: float, n_eff: float, coverage: float,
                                         time_factor: float = 1.0) -> float:
    """
    Calculate Sampling Efficiency Index (SEI).
    
    SEI = (η * N_eff * C_coverage) / t_normalized
    """
    if time_factor == 0:
        return 0.0
    return (eta * n_eff * coverage) / time_factor


def calculate_diminishing_returns(sampling_data: Dict) -> Dict[str, float]:
    """
    Calculate diminishing returns: incremental diversity gain per additional sample.
    
    DR(N) = ΔDiversity / ΔN
    """
    ns = sorted([int(k) for k in sampling_data.keys()])
    diversities = [sampling_data[str(n)].get('mean_rmsd', 0) for n in ns]
    
    dr_values = {}
    for i in range(1, len(ns)):
        delta_d = diversities[i] - diversities[i-1]
        delta_n = ns[i] - ns[i-1]
        dr = delta_d / delta_n if delta_n > 0 else 0
        dr_values[str(ns[i])] = dr
    
    return dr_values


# =============================================================================
# BIOLOGICAL RELEVANCE METRICS
# =============================================================================

def calculate_end_to_end_distance(backbone_coords: List[Dict]) -> float:
    """
    Calculate end-to-end distance of the loop/structure.
    
    E2E = |r_first - r_last|
    """
    if len(backbone_coords) < 2:
        return 0.0
    
    # Get first and last residue coordinates
    first_res = backbone_coords[0]
    last_res = backbone_coords[-1]
    
    # Use C4' or P as reference
    first_coord = first_res.get("C4'", first_res.get("P", None))
    last_coord = last_res.get("C4'", last_res.get("P", None))
    
    if first_coord is None or last_coord is None:
        return 0.0
    
    return np.linalg.norm(first_coord - last_coord)


def calculate_backbone_torsions(backbone_coords: List[Dict]) -> Dict:
    """
    Calculate backbone torsion angle distributions for G-quadruplex loops.
    
    G-quadruplex loops are highly flexible and can adopt diverse conformations
    unlike standard A/B-form helical nucleic acids. The scoring reflects this:
    
    - G4 loops can have torsion angles across the full range (0-180°)
    - Only severely distorted geometries are penalized (near 0° or 180°)
    - Higher diversity in torsion angles is acceptable/expected
    
    Returns statistics for pseudo-torsions based on backbone geometry.
    """
    if len(backbone_coords) < 3:
        return {'mean_torsion': 0, 'std_torsion': 0, 'torsion_score': 1.0, 'torsion_diversity': 0}
    
    # Calculate pseudo-torsions based on C4' atoms
    c4_coords = []
    for res in backbone_coords:
        if "C4'" in res:
            c4_coords.append(res["C4'"])
    
    if len(c4_coords) < 4:
        return {'mean_torsion': 0, 'std_torsion': 0, 'torsion_score': 1.0, 'torsion_diversity': 0}
    
    torsions = []
    for i in range(len(c4_coords) - 3):
        # Calculate dihedral angle
        p1, p2, p3, p4 = c4_coords[i:i+4]
        
        b1 = p2 - p1
        b2 = p3 - p2
        b3 = p4 - p3
        
        n1 = np.cross(b1, b2)
        n2 = np.cross(b2, b3)
        
        n1_norm = np.linalg.norm(n1)
        n2_norm = np.linalg.norm(n2)
        
        if n1_norm > 0 and n2_norm > 0:
            n1 = n1 / n1_norm
            n2 = n2 / n2_norm
            
            cos_angle = np.clip(np.dot(n1, n2), -1, 1)
            angle = np.degrees(np.arccos(cos_angle))
            torsions.append(angle)
    
    if not torsions:
        return {'mean_torsion': 0, 'std_torsion': 0, 'torsion_score': 1.0, 'torsion_diversity': 0}
    
    mean_torsion = np.mean(torsions)
    std_torsion = np.std(torsions)
    
    # G-quadruplex loop torsion scoring:
    # - G4 loops are highly flexible and can adopt diverse conformations
    # - Only penalize severely distorted geometries:
    #   * Near 0° (cis configuration - very strained)
    #   * Near 180° (fully extended - often indicates problems)
    # - Angles from 15° to 165° are acceptable for flexible loops
    
    severe_violations = 0
    for t in torsions:
        if t < 10:  # Very severe: near cis (0°)
            severe_violations += 1.0
        elif t < 15:  # Moderate violation
            severe_violations += 0.5
        elif t > 175:  # Very severe: fully extended
            severe_violations += 1.0
        elif t > 165:  # Moderate violation
            severe_violations += 0.3
    
    # Base score: penalize only severe violations
    torsion_score = max(0, 1.0 - (severe_violations / len(torsions)))
    
    # Torsion diversity score: G4 loops should show diverse angles
    # Higher std indicates more conformational diversity (good for loops)
    # Normalize by expected range (std of ~40-60° is typical for diverse loops)
    torsion_diversity = min(1.0, std_torsion / 50.0) if std_torsion > 0 else 0
    
    # Combined score: base geometry (70%) + diversity bonus (30%)
    # Diverse loops with good geometry get higher scores
    combined_score = 0.7 * torsion_score + 0.3 * torsion_diversity
    
    return {
        'mean_torsion': mean_torsion,
        'std_torsion': std_torsion,
        'torsion_score': combined_score,
        'torsion_geometry_score': torsion_score,
        'torsion_diversity': torsion_diversity,
        'n_torsions': len(torsions)
    }


def estimate_hbond_potential(atoms: List[Dict]) -> float:
    """
    Estimate hydrogen bond potential based on donor-acceptor distances.
    
    H-bond potential donors (N, O with attached H) and acceptors (N, O).
    Score based on distances in optimal range (2.8-3.2 Å).
    """
    donors = []
    acceptors = []
    donor_names = []
    
    for atom in atoms:
        name = atom['name']
        coords = atom['coords']
        # Common H-bond donors in nucleotides
        if name in ['N1', 'N2', 'N3', 'N4', 'N6', 'N7', 'N9', "O2'", "O3'", "O4'"]:
            if 'N' in name:  # N atoms can be donors (if protonated) and acceptors
                acceptors.append(coords)
                donors.append(coords)
                donor_names.append(name)
            else:  # O atoms
                acceptors.append(coords)
        # O atoms are typically acceptors
        if 'O' in name and name not in donor_names:
            acceptors.append(coords)
    
    if not donors or not acceptors:
        return 0.0
    
    # Count potential H-bonds (donor-acceptor pairs in good distance range)
    n_potential = 0
    for d in donors:
        for a in acceptors:
            dist = np.linalg.norm(np.array(d) - np.array(a))
            if 2.5 <= dist <= 3.5:  # Typical H-bond distance
                n_potential += 1
    
    # Normalize by number of residues
    n_residues = len(set(atom['res_num'] for atom in atoms))
    if n_residues == 0:
        return 0.0
    
    return n_potential / n_residues


def estimate_sasa_deviation(atoms: List[Dict], ref_atoms: List[Dict] = None) -> Dict:
    """
    Estimate solvent accessible surface area based on atom exposure.
    
    Simplified calculation using neighbor counting.
    """
    if not atoms:
        return {'sasa_estimate': 0, 'sasa_deviation': 0}
    
    coords = np.array([a['coords'] for a in atoms])
    
    # Count neighbors within 5Å for each atom (buried atoms have more neighbors)
    exposure_scores = []
    for i, coord in enumerate(coords):
        distances = np.linalg.norm(coords - coord, axis=1)
        n_neighbors = np.sum((distances > 0) & (distances < 5.0))
        # More neighbors = more buried = lower exposure
        exposure = max(0, 1 - n_neighbors / 20)
        exposure_scores.append(exposure)
    
    sasa_estimate = np.mean(exposure_scores) if exposure_scores else 0
    
    # If reference provided, calculate deviation
    sasa_deviation = 0
    if ref_atoms:
        ref_coords = np.array([a['coords'] for a in ref_atoms])
        ref_exposure = []
        for coord in ref_coords:
            distances = np.linalg.norm(ref_coords - coord, axis=1)
            n_neighbors = np.sum((distances > 0) & (distances < 5.0))
            ref_exposure.append(max(0, 1 - n_neighbors / 20))
        ref_sasa = np.mean(ref_exposure) if ref_exposure else 0
        
        if ref_sasa > 0:
            sasa_deviation = abs(sasa_estimate - ref_sasa) / ref_sasa
    
    return {
        'sasa_estimate': sasa_estimate,
        'sasa_deviation': sasa_deviation
    }


def calculate_loop_compactness_score(mean_rmsd: float, std_rmsd: float,
                                      optimal_rmsd: float = 2.5,
                                      optimal_std: float = 1.0) -> float:
    """
    Calculate loop compactness score based on RMSD metrics.
    
    S_compact = 0.5 * (1 - |mean - optimal|/optimal) + 0.5 * (1 - |std - optimal_std|/(optimal_std + 1))
    """
    rmsd_term = max(0, 1 - abs(mean_rmsd - optimal_rmsd) / optimal_rmsd)
    std_term = max(0, 1 - abs(std_rmsd - optimal_std) / (optimal_std + 1))
    
    return 0.5 * rmsd_term + 0.5 * std_term


def calculate_biological_relevance_score(mean_rmsd: float, n_confs: int, n_clusters: int,
                                          geometry_score: float = 0.8,
                                          torsion_score: float = 0.8) -> float:
    """
    Calculate composite biological relevance score.
    
    S_bio = w1*S_diversity + w2*S_success + w3*S_cluster + w4*S_geometry + w5*S_torsion
    """
    # Diversity score: optimal in range 0.5-4.0 Å
    if mean_rmsd < 0.5:
        s_diversity = mean_rmsd / 0.5
    elif mean_rmsd <= 4.0:
        s_diversity = 1.0
    else:
        s_diversity = max(0, 1 - (mean_rmsd - 4.0) / 4.0)
    
    # Success score
    s_success = min(1.0, n_confs / 10.0)
    
    # Cluster score: optimal 2-8 clusters
    if n_clusters < 2:
        s_cluster = n_clusters / 2
    elif n_clusters <= 8:
        s_cluster = 1.0
    else:
        s_cluster = max(0, 1 - (n_clusters - 8) / 8)
    
    # Weights
    w1, w2, w3, w4, w5 = 0.25, 0.20, 0.20, 0.20, 0.15
    
    return (w1 * s_diversity + w2 * s_success + w3 * s_cluster + 
            w4 * geometry_score + w5 * torsion_score)


def calculate_ensemble_consistency(all_rmsds: List[float]) -> float:
    """
    Calculate ensemble consistency score based on RMSD distribution.
    
    Measures how consistently the ensemble samples conformational space.
    """
    if not all_rmsds or len(all_rmsds) < 2:
        return 0.0
    
    # Consistency is higher when:
    # 1. Distribution is not too narrow (good coverage)
    # 2. Distribution is not too broad (not chaotic)
    
    mean_rmsd = np.mean(all_rmsds)
    std_rmsd = np.std(all_rmsds)
    
    if mean_rmsd == 0:
        return 0.0
    
    cv = std_rmsd / mean_rmsd  # Coefficient of variation
    
    # Optimal CV around 0.2-0.4 for good ensemble
    if cv < 0.1:
        score = cv / 0.1  # Too narrow
    elif cv <= 0.4:
        score = 1.0  # Good range
    else:
        score = max(0, 1 - (cv - 0.4) / 0.6)  # Too broad
    
    return score


# =============================================================================
# PROCESS ALL STRUCTURES
# =============================================================================

def process_structure(pdb_name: str, results_file: str, conf_dir: str) -> Dict:
    """Process a single structure and calculate all advanced metrics."""
    
    print(f"\n{'='*60}")
    print(f"Processing: {pdb_name}")
    print(f"{'='*60}")
    
    # Load existing results
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    sampling_data = results.get('sampling', {})
    if not sampling_data:
        print(f"  No sampling data found!")
        return {}
    
    # Initialize advanced metrics
    advanced_metrics = {
        'pdb_name': pdb_name,
        'efficiency_metrics': {},
        'biological_metrics': {},
        'convergence': {},
        'per_sample_metrics': {}
    }
    
    # Calculate convergence metrics (across all sampling levels)
    d_inf, tau, r_sq = calculate_convergence_rate(sampling_data)
    advanced_metrics['convergence'] = {
        'd_infinity': d_inf,
        'tau': tau,
        'r_squared': r_sq
    }
    print(f"  Convergence: D_∞={d_inf:.2f}Å, τ={tau:.0f}, R²={r_sq:.3f}")
    
    # Calculate diminishing returns
    dr_values = calculate_diminishing_returns(sampling_data)
    advanced_metrics['diminishing_returns'] = dr_values
    
    # Process each sampling level
    for n_str, data in sampling_data.items():
        n = int(n_str)
        print(f"\n  Processing n={n}...")
        
        metrics = {}
        
        # Basic data from existing results
        mean_rmsd = data.get('mean_rmsd', 0)
        std_rmsd = data.get('std_rmsd', 0)
        n_confs = data.get('n_confs', 0)
        n_valid = data.get('n_all_valid', n_confs)
        n_clusters = data.get('n_clusters', 1)
        all_rmsds = data.get('all_rmsds', [])
        mean_rg = data.get('mean_rg', 0)
        std_rg = data.get('std_rg', 0)
        
        # ===== EFFICIENCY METRICS =====
        
        # Sampling throughput
        throughput = calculate_sampling_throughput(n_valid, n)
        metrics['sampling_throughput'] = throughput
        
        # Unique structure ratio
        usr = calculate_unique_structure_ratio(all_rmsds)
        metrics['unique_structure_ratio'] = usr
        
        # Exploration vs Exploitation
        e2_ratio = calculate_exploration_exploitation_ratio(mean_rmsd, std_rmsd)
        metrics['exploration_exploitation_ratio'] = e2_ratio
        
        # Sampling efficiency (acceptance rate)
        acceptance_rate = n_valid / n if n > 0 else 0
        metrics['acceptance_rate'] = acceptance_rate
        
        # Conformational entropy (from existing or calculate)
        conf_entropy = data.get('conf_entropy', 0)
        if conf_entropy <= 0 and all_rmsds:
            # Recalculate using histogram method
            hist, _ = np.histogram(all_rmsds, bins=min(20, len(all_rmsds)), density=True)
            hist = hist[hist > 0]
            conf_entropy = -np.sum(hist * np.log(hist + 1e-10)) if len(hist) > 0 else 0
        metrics['conformational_entropy'] = conf_entropy
        
        # Coverage index
        coverage = min(1.0, mean_rmsd / 5.0) if mean_rmsd > 0 else 0
        metrics['coverage_index'] = coverage
        
        # Effective N conformations
        effective_n = n_confs * (1 + std_rmsd/max(mean_rmsd, 0.1)) if n_confs > 0 else 0
        metrics['effective_n_conformations'] = effective_n
        
        # Sampling Efficiency Index
        sei = calculate_sampling_efficiency_index(acceptance_rate, effective_n, coverage)
        metrics['sampling_efficiency_index'] = sei
        
        # ===== BIOLOGICAL RELEVANCE METRICS =====
        
        # Loop compactness
        compactness = calculate_loop_compactness_score(mean_rmsd, std_rmsd)
        metrics['loop_compactness_score'] = compactness
        
        # Biological relevance score (basic)
        bio_score = calculate_biological_relevance_score(mean_rmsd, n_confs, n_clusters)
        metrics['biological_relevance_score'] = bio_score
        
        # Ensemble consistency
        consistency = calculate_ensemble_consistency(all_rmsds)
        metrics['ensemble_consistency'] = consistency
        
        # Cluster quality
        cluster_quality = (n_clusters / 10.0) * coverage if n_clusters <= 10 else coverage
        metrics['cluster_quality'] = cluster_quality
        
        # ===== METRICS FROM PDB FILES =====
        
        # Try to load some conformations to calculate detailed metrics
        conf_subdir = os.path.join(conf_dir, pdb_name)
        if os.path.exists(conf_subdir):
            pdb_files = sorted(glob.glob(os.path.join(conf_subdir, f"*_n{n}_*.pdb")))
            
            if pdb_files:
                # Sample up to 10 conformations for detailed analysis
                sample_files = pdb_files[:min(10, len(pdb_files))]
                
                e2e_distances = []
                torsion_scores = []
                hbond_potentials = []
                sasa_estimates = []
                
                for pf in sample_files:
                    pdb_data = parse_pdb_atoms(pf)
                    if pdb_data['atoms']:
                        # End-to-end distance
                        backbone = get_backbone_atoms(pdb_data['residues'])
                        e2e = calculate_end_to_end_distance(backbone)
                        if e2e > 0:
                            e2e_distances.append(e2e)
                        
                        # Backbone torsions
                        torsion_data = calculate_backbone_torsions(backbone)
                        torsion_scores.append(torsion_data['torsion_score'])
                        
                        # H-bond potential
                        hbond = estimate_hbond_potential(pdb_data['atoms'])
                        hbond_potentials.append(hbond)
                        
                        # SASA estimate
                        sasa = estimate_sasa_deviation(pdb_data['atoms'])
                        sasa_estimates.append(sasa['sasa_estimate'])
                
                # Store averaged values
                if e2e_distances:
                    metrics['mean_e2e_distance'] = np.mean(e2e_distances)
                    metrics['std_e2e_distance'] = np.std(e2e_distances)
                
                if torsion_scores:
                    metrics['mean_torsion_score'] = np.mean(torsion_scores)
                
                if hbond_potentials:
                    metrics['mean_hbond_potential'] = np.mean(hbond_potentials)
                
                if sasa_estimates:
                    metrics['mean_sasa_estimate'] = np.mean(sasa_estimates)
                
                # Recalculate bio score with geometry/torsion data
                geo_score = metrics.get('mean_torsion_score', 0.8)
                tor_score = metrics.get('mean_torsion_score', 0.8)
                bio_score_enhanced = calculate_biological_relevance_score(
                    mean_rmsd, n_confs, n_clusters, geo_score, tor_score
                )
                metrics['biological_relevance_score_enhanced'] = bio_score_enhanced
        
        # Store metrics for this sampling level
        advanced_metrics['per_sample_metrics'][n_str] = metrics
        
        print(f"    Throughput: {throughput:.4f}, USR: {usr:.3f}, E²: {e2_ratio:.3f}")
        print(f"    SEI: {sei:.3f}, Compactness: {compactness:.3f}, Bio-score: {bio_score:.3f}")
    
    return advanced_metrics


def main():
    """Process all structures and save advanced metrics."""
    
    print("="*70)
    print("CALCULATING ADVANCED METRICS FOR EXISTING CONFORMATIONS")
    print("="*70)
    
    # Find all result files
    result_files = glob.glob(os.path.join(RESULTS_DIR, "*_results.json"))
    
    all_advanced_metrics = {}
    
    for result_file in sorted(result_files):
        pdb_name = os.path.basename(result_file).replace("_results.json", "")
        
        # Skip aggregate files
        if pdb_name in ['all', 'sampling', 'perturbation']:
            continue
        
        try:
            metrics = process_structure(pdb_name, result_file, CONFORMATIONS_DIR)
            if metrics:
                all_advanced_metrics[pdb_name] = metrics
        except Exception as e:
            print(f"Error processing {pdb_name}: {e}")
            continue
    
    # Save all advanced metrics
    output_file = os.path.join(RESULTS_DIR, "advanced_metrics.json")
    with open(output_file, 'w') as f:
        json.dump(all_advanced_metrics, f, indent=2)
    
    print(f"\n{'='*70}")
    print(f"SUMMARY")
    print(f"{'='*70}")
    print(f"Processed {len(all_advanced_metrics)} structures")
    print(f"Results saved to: {output_file}")
    
    # Print summary table
    print("\n" + "-"*100)
    print(f"{'Structure':<10} {'n_samples':>10} {'Throughput':>12} {'USR':>8} {'E²':>8} {'SEI':>8} {'Bio-score':>10}")
    print("-"*100)
    
    for pdb_name, data in sorted(all_advanced_metrics.items()):
        metrics = data.get('per_sample_metrics', {})
        if '5000' in metrics:
            m = metrics['5000']
            print(f"{pdb_name:<10} {'5000':>10} {m.get('sampling_throughput', 0):>12.4f} "
                  f"{m.get('unique_structure_ratio', 0):>8.3f} "
                  f"{m.get('exploration_exploitation_ratio', 0):>8.3f} "
                  f"{m.get('sampling_efficiency_index', 0):>8.3f} "
                  f"{m.get('biological_relevance_score', 0):>10.3f}")
    
    print("-"*100)
    
    return all_advanced_metrics


if __name__ == "__main__":
    main()
