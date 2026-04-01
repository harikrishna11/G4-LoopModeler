"""
Comparison script for the three G4 loop modeling methods.
Tests all methods on PDB files and compares diversity of generated structures.
"""

import os
import sys
import numpy as np
from typing import List, Dict
import glob
from datetime import datetime

# Add parent directory to path for package imports
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

# Import the three methods
from g4_loop_modeler import FragmentAssemblyModeler
# Note: KinematicClosureModeler and KICModeler are legacy methods not included in this package
# from g4_loop_modeler_kinematic_closure import KinematicClosureModeler
# from g4_loop_modeler_kic import KICModeler
from g4_loop_modeler import calculate_rmsd


class MethodComparator:
    """Compare the three G4 loop modeling methods."""
    
    def __init__(self, pdb_files: List[str], output_dir: str = "results"):
        self.pdb_files = pdb_files
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        self.results = {
            'fragment_assembly': [],
            'kinematic_closure': [],
            'kic': []
        }
    
    def calculate_diversity_metrics(self, conformations: List[Dict]) -> Dict:
        """
        Calculate diversity metrics for a set of conformations.
        
        Metrics:
        - Number of unique conformations
        - Average pairwise RMSD
        - RMSD distribution
        - Cluster count (at different thresholds)
        """
        if len(conformations) < 2:
            return {
                'n_conformations': len(conformations),
                'avg_pairwise_rmsd': 0.0,
                'min_pairwise_rmsd': 0.0,
                'max_pairwise_rmsd': 0.0,
                'n_clusters_1A': len(conformations),
                'n_clusters_2A': len(conformations),
                'n_clusters_3A': len(conformations),
            }
        
        # Extract coordinates
        coords_list = []
        for conf in conformations:
            coords = conf.get('minimized_coords', conf.get('coords'))
            if coords is not None and len(coords) > 0:
                coords_list.append(coords)
        
        if len(coords_list) < 2:
            return {
                'n_conformations': len(coords_list),
                'avg_pairwise_rmsd': 0.0,
                'min_pairwise_rmsd': 0.0,
                'max_pairwise_rmsd': 0.0,
                'n_clusters_1A': len(coords_list),
                'n_clusters_2A': len(coords_list),
                'n_clusters_3A': len(coords_list),
            }
        
        # Calculate pairwise RMSDs
        pairwise_rmsds = []
        for i in range(len(coords_list)):
            for j in range(i + 1, len(coords_list)):
                try:
                    rmsd = calculate_rmsd(coords_list[i], coords_list[j])
                    pairwise_rmsds.append(rmsd)
                except:
                    continue
        
        if not pairwise_rmsds:
            return {
                'n_conformations': len(coords_list),
                'avg_pairwise_rmsd': 0.0,
                'min_pairwise_rmsd': 0.0,
                'max_pairwise_rmsd': 0.0,
                'n_clusters_1A': len(coords_list),
                'n_clusters_2A': len(coords_list),
                'n_clusters_3A': len(coords_list),
            }
        
        pairwise_rmsds = np.array(pairwise_rmsds)
        
        # Cluster at different thresholds
        n_clusters_1A = self._count_clusters(coords_list, threshold=1.0)
        n_clusters_2A = self._count_clusters(coords_list, threshold=2.0)
        n_clusters_3A = self._count_clusters(coords_list, threshold=3.0)
        
        return {
            'n_conformations': len(coords_list),
            'avg_pairwise_rmsd': float(np.mean(pairwise_rmsds)),
            'min_pairwise_rmsd': float(np.min(pairwise_rmsds)),
            'max_pairwise_rmsd': float(np.max(pairwise_rmsds)),
            'std_pairwise_rmsd': float(np.std(pairwise_rmsds)),
            'n_clusters_1A': n_clusters_1A,
            'n_clusters_2A': n_clusters_2A,
            'n_clusters_3A': n_clusters_3A,
        }
    
    def _count_clusters(self, coords_list: List[np.ndarray], threshold: float) -> int:
        """Count number of clusters at given RMSD threshold."""
        clusters = []
        cluster_centers = []
        
        for coords in coords_list:
            assigned = False
            
            for j, center in enumerate(cluster_centers):
                try:
                    rmsd = calculate_rmsd(coords, center)
                    if rmsd < threshold:
                        clusters[j].append(coords)
                        cluster_coords = clusters[j]
                        cluster_centers[j] = np.mean(cluster_coords, axis=0)
                        assigned = True
                        break
                except:
                    continue
            
            if not assigned:
                clusters.append([coords])
                cluster_centers.append(coords.copy())
        
        return len(clusters)
    
    def run_method(self, method_name: str, pdb_file: str) -> List[Dict]:
        """Run a specific method on a PDB file."""
        print(f"\n{'='*60}")
        print(f"Running {method_name} on {os.path.basename(pdb_file)}")
        print(f"{'='*60}")
        
        try:
            if method_name == 'fragment_assembly':
                modeler = FragmentAssemblyModeler(
                    pdb_file, n_conformations=50, n_output=10
                )
            elif method_name == 'kinematic_closure':
                modeler = KinematicClosureModeler(
                    pdb_file, n_conformations=50, n_output=10
                )
            elif method_name == 'kic':
                modeler = KICModeler(
                    pdb_file, n_conformations=50, n_output=10
                )
            else:
                raise ValueError(f"Unknown method: {method_name}")
            
            conformations = modeler.run()
            return conformations
        
        except ValueError as e:
            if "Modified nucleotides" in str(e):
                print(f"SKIPPED: {str(e)}")
                return []
            else:
                raise
        except Exception as e:
            print(f"ERROR: {str(e)}")
            import traceback
            traceback.print_exc()
            return []
    
    def compare_all_methods(self):
        """Run all three methods on all PDB files and compare results."""
        print(f"\n{'='*60}")
        print("G4 Loop Modeling Method Comparison")
        print(f"{'='*60}")
        print(f"Testing {len(self.pdb_files)} PDB files")
        print(f"Output directory: {self.output_dir}")
        print(f"Start time: {datetime.now()}\n")
        
        all_results = {
            'fragment_assembly': {},
            'kinematic_closure': {},
            'kic': {}
        }
        
        for pdb_file in self.pdb_files:
            pdb_name = os.path.basename(pdb_file).replace('.pdb', '')
            print(f"\n{'='*60}")
            print(f"Processing: {pdb_name}")
            print(f"{'='*60}")
            
            for method_name in ['fragment_assembly', 'kinematic_closure', 'kic']:
                conformations = self.run_method(method_name, pdb_file)
                
                if conformations:
                    metrics = self.calculate_diversity_metrics(conformations)
                    all_results[method_name][pdb_name] = {
                        'conformations': conformations,
                        'metrics': metrics
                    }
                    
                    print(f"\n{method_name.upper()} Results for {pdb_name}:")
                    print(f"  Conformations generated: {metrics['n_conformations']}")
                    print(f"  Average pairwise RMSD: {metrics['avg_pairwise_rmsd']:.2f} Å")
                    print(f"  Min pairwise RMSD: {metrics['min_pairwise_rmsd']:.2f} Å")
                    print(f"  Max pairwise RMSD: {metrics['max_pairwise_rmsd']:.2f} Å")
                    print(f"  Clusters (1.0 Å): {metrics['n_clusters_1A']}")
                    print(f"  Clusters (2.0 Å): {metrics['n_clusters_2A']}")
                    print(f"  Clusters (3.0 Å): {metrics['n_clusters_3A']}")
                else:
                    all_results[method_name][pdb_name] = {
                        'conformations': [],
                        'metrics': None
                    }
                    print(f"\n{method_name.upper()}: No conformations generated")
        
        # Generate summary report
        self.generate_summary_report(all_results)
        
        return all_results
    
    def generate_summary_report(self, all_results: Dict):
        """Generate a summary report comparing all methods."""
        report_file = os.path.join(self.output_dir, "comparison_report.txt")
        
        with open(report_file, 'w') as f:
            f.write("="*80 + "\n")
            f.write("G4 Loop Modeling Method Comparison Report\n")
            f.write("="*80 + "\n")
            f.write(f"Generated: {datetime.now()}\n\n")
            
            # Summary statistics
            f.write("SUMMARY STATISTICS\n")
            f.write("-"*80 + "\n\n")
            
            for method_name in ['fragment_assembly', 'kinematic_closure', 'kic']:
                f.write(f"{method_name.upper()}:\n")
                
                method_results = all_results[method_name]
                successful_files = [name for name, data in method_results.items() 
                                   if data['metrics'] is not None]
                
                if not successful_files:
                    f.write("  No successful runs\n\n")
                    continue
                
                # Aggregate metrics
                all_avg_rmsds = []
                all_n_confs = []
                all_n_clusters_1A = []
                all_n_clusters_2A = []
                
                for pdb_name, data in method_results.items():
                    if data['metrics']:
                        all_avg_rmsds.append(data['metrics']['avg_pairwise_rmsd'])
                        all_n_confs.append(data['metrics']['n_conformations'])
                        all_n_clusters_1A.append(data['metrics']['n_clusters_1A'])
                        all_n_clusters_2A.append(data['metrics']['n_clusters_2A'])
                
                if all_avg_rmsds:
                    f.write(f"  Successful runs: {len(successful_files)}/{len(method_results)}\n")
                    f.write(f"  Average pairwise RMSD: {np.mean(all_avg_rmsds):.2f} ± {np.std(all_avg_rmsds):.2f} Å\n")
                    f.write(f"  Average conformations per file: {np.mean(all_n_confs):.1f} ± {np.std(all_n_confs):.1f}\n")
                    f.write(f"  Average clusters (1.0 Å): {np.mean(all_n_clusters_1A):.1f} ± {np.std(all_n_clusters_1A):.1f}\n")
                    f.write(f"  Average clusters (2.0 Å): {np.mean(all_n_clusters_2A):.1f} ± {np.std(all_n_clusters_2A):.1f}\n")
                
                f.write("\n")
            
            # Per-file comparison
            f.write("\n" + "="*80 + "\n")
            f.write("PER-FILE COMPARISON\n")
            f.write("="*80 + "\n\n")
            
            all_pdb_names = set()
            for method_results in all_results.values():
                all_pdb_names.update(method_results.keys())
            
            for pdb_name in sorted(all_pdb_names):
                f.write(f"{pdb_name}:\n")
                f.write("-"*80 + "\n")
                
                for method_name in ['fragment_assembly', 'kinematic_closure', 'kic']:
                    data = all_results[method_name].get(pdb_name, {})
                    metrics = data.get('metrics')
                    
                    if metrics:
                        f.write(f"  {method_name.upper()}:\n")
                        f.write(f"    Conformations: {metrics['n_conformations']}\n")
                        f.write(f"    Avg pairwise RMSD: {metrics['avg_pairwise_rmsd']:.2f} Å\n")
                        f.write(f"    Clusters (1.0 Å): {metrics['n_clusters_1A']}\n")
                        f.write(f"    Clusters (2.0 Å): {metrics['n_clusters_2A']}\n")
                    else:
                        f.write(f"  {method_name.upper()}: No results\n")
                
                f.write("\n")
        
        print(f"\n{'='*60}")
        print(f"Summary report saved to: {report_file}")
        print(f"{'='*60}")


def main():
    """Main function to run the comparison."""
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Find all PDB files in the script directory
    pdb_files = glob.glob(os.path.join(script_dir, "*.pdb"))
    
    if not pdb_files:
        print("No PDB files found in current directory!")
        print(f"Looking in: {script_dir}")
        return
    
    print(f"Found {len(pdb_files)} PDB files:")
    for pdb_file in sorted(pdb_files):
        print(f"  - {os.path.basename(pdb_file)}")
    
    # Create comparator and run
    output_dir = os.path.join(script_dir, "comparison_results")
    comparator = MethodComparator(pdb_files, output_dir=output_dir)
    results = comparator.compare_all_methods()
    
    print("\n" + "="*60)
    print("Comparison complete!")
    print("="*60)


if __name__ == "__main__":
    main()
