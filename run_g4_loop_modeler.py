#!/usr/bin/env python3
"""
G4-LoopModeler: Conformational Sampling of G-Quadruplex Loop Regions
====================================================================

Main script to generate diverse loop conformational ensembles for
G-quadruplex structures using fragment assembly and CCD loop closure.

Usage:
    # Single structure:
    python run_g4_loop_modeler.py structure.pdb

    # Multiple structures:
    python run_g4_loop_modeler.py *.pdb

    # Custom parameters:
    python run_g4_loop_modeler.py structure.pdb --n_conformations 2000 --n_output 100 --rmsd_threshold 1.5

    # Specify output directory:
    python run_g4_loop_modeler.py structure.pdb -o my_results/
"""

import os
import sys
import glob
import argparse
import numpy as np
from datetime import datetime

# Add the package directory to path for standalone usage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from g4_loop_modeler import G4LoopModeler


def save_ensemble(pdb_name, conformations, output_dir, modeler):
    """
    Save complete G-quadruplex structures with all loops modified.
    Each output file contains the full structure (core + sampled loops).
    
    Args:
        pdb_name: Name of the input PDB (without extension)
        conformations: List of conformation dicts from modeler
        output_dir: Base output directory
        modeler: The G4LoopModeler instance
    
    Returns:
        List of saved file paths
    """
    saved_files = []
    pdb_output_dir = os.path.join(output_dir, pdb_name)
    os.makedirs(pdb_output_dir, exist_ok=True)
    
    all_residues = modeler.all_residues
    core_residue_nums = modeler.core_residue_nums
    
    all_loop_nums = set()
    for loop_info in modeler.loop_info:
        all_loop_nums.update(loop_info['residue_nums'])
    
    def format_atom_name(name, element):
        """Format atom name for PDB columns 13-16."""
        name = name.strip()
        if len(name) >= 4:
            return name[:4]
        elif len(name) == 1:
            return f" {name}  "
        elif len(name) == 2:
            return f" {name} "
        else:
            return f" {name}"
    
    for i, conf in enumerate(conformations):
        output_file = os.path.join(pdb_output_dir, f"{pdb_name}_ensemble_{i+1:03d}.pdb")
        
        loop_chains = conf.get('loop_chains', [])
        energy = conf.get('energy', 0.0)
        
        modified_map = {}
        for chain in loop_chains:
            for res in chain.residues:
                modified_map[res.num] = res
        
        with open(output_file, 'w') as f:
            f.write(f"REMARK  G4-LoopModeler v1.0\n")
            f.write(f"REMARK  Source: {pdb_name}.pdb\n")
            f.write(f"REMARK  Ensemble member: {i+1}\n")
            f.write(f"REMARK  Energy score: {energy:.1f}\n")
            f.write(f"REMARK  Loops modified: {len(loop_chains)}\n")
            f.write(f"REMARK  Core residues (fixed): {sorted(core_residue_nums)}\n")
            f.write(f"REMARK  Loop residues (sampled): {sorted(all_loop_nums)}\n")
            f.write(f"MODEL     {i+1:4d}\n")
            
            atom_num = 1
            
            for res in sorted(all_residues, key=lambda r: r.num):
                is_loop = res.num in modified_map
                source_res = modified_map.get(res.num, res)
                b_factor = 50.0 if is_loop else 0.0
                
                heavy_order = [
                    "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'",
                    "O3'", "C2'", "O2'", "C1'", "N9", "C8", "N7", "C5",
                    "C6", "O6", "N6", "N1", "C2", "N2", "O2", "N3", "C4",
                    "N4", "O4", "C5M", "C7"
                ]
                
                def atom_sort_key(a):
                    name = a.name.strip()
                    if name.startswith('H'):
                        return (1, name)
                    try:
                        return (0, heavy_order.index(name))
                    except ValueError:
                        return (0, 100)
                
                sorted_atoms = sorted(source_res.atoms, key=atom_sort_key)
                
                for atom in sorted_atoms:
                    atom_name_raw = atom.name.strip()
                    element = atom.element.strip().upper() if atom.element else ''
                    if not element:
                        if atom_name_raw.startswith('H'):
                            element = 'H'
                        elif atom_name_raw[0] in 'CNOPS':
                            element = atom_name_raw[0]
                        else:
                            element = 'C'
                    
                    # Skip hydrogens for clean output
                    if element == 'H':
                        continue
                    
                    atom_name_fmt = format_atom_name(atom_name_raw, element)
                    
                    line = (
                        f"ATOM  {atom_num:5d} {atom_name_fmt:4s}"
                        f" {source_res.name:>3s} A{source_res.num:4d}    "
                        f"{atom.coords[0]:8.3f}{atom.coords[1]:8.3f}{atom.coords[2]:8.3f}"
                        f"  1.00{b_factor:6.2f}          {element:>2s}\n"
                    )
                    f.write(line)
                    atom_num += 1
            
            f.write("TER\n")
            f.write("ENDMDL\n")
            f.write("END\n")
        
        saved_files.append(output_file)
    
    print(f"  Core: {len(core_residue_nums)} residues | "
          f"Loops: {len(all_loop_nums)} residues")
    
    return saved_files


def main():
    parser = argparse.ArgumentParser(
        description="G4-LoopModeler: Conformational Sampling of G-Quadruplex Loop Regions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_g4_loop_modeler.py 1XAV.pdb
  python run_g4_loop_modeler.py *.pdb --n_conformations 2000 --n_output 100
  python run_g4_loop_modeler.py examples/1XAV.pdb -o results/
        """
    )
    parser.add_argument(
        "pdb_files", nargs="+",
        help="PDB file(s) to process (supports glob patterns)"
    )
    parser.add_argument(
        "-n", "--n_conformations", type=int, default=1000,
        help="Number of conformations to sample (default: 1000)"
    )
    parser.add_argument(
        "--n_output", type=int, default=50,
        help="Maximum number of diverse output structures (default: 50)"
    )
    parser.add_argument(
        "--rmsd_threshold", type=float, default=2.0,
        help="RMSD threshold for clustering (Å, default: 2.0)"
    )
    parser.add_argument(
        "-o", "--output_dir", type=str, default="g4_loop_modeler_results",
        help="Output directory (default: g4_loop_modeler_results/)"
    )
    
    args = parser.parse_args()
    
    # Expand glob patterns
    pdb_files = []
    for pattern in args.pdb_files:
        expanded = glob.glob(pattern)
        if expanded:
            pdb_files.extend(expanded)
        else:
            pdb_files.append(pattern)
    
    pdb_files = sorted(set(pdb_files))
    
    if not pdb_files:
        print("Error: No PDB files specified.")
        sys.exit(1)
    
    # Verify files exist
    for f in pdb_files:
        if not os.path.isfile(f):
            print(f"Error: File not found: {f}")
            sys.exit(1)
    
    print("=" * 60)
    print("G4-LoopModeler v1.0")
    print("Conformational Sampling of G-Quadruplex Loop Regions")
    print("=" * 60)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Input files: {len(pdb_files)}")
    print(f"Sampling: {args.n_conformations} conformations → up to {args.n_output} diverse output")
    print(f"RMSD threshold: {args.rmsd_threshold} Å")
    print(f"Output: {args.output_dir}/")
    print()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    results = {}
    skipped = []
    
    for i, pdb_file in enumerate(pdb_files):
        pdb_name = os.path.basename(pdb_file).replace('.pdb', '')
        print(f"\n{'=' * 60}")
        print(f"[{i+1}/{len(pdb_files)}] Processing: {pdb_name}")
        print(f"{'=' * 60}")
        
        try:
            modeler = G4LoopModeler(
                pdb_file,
                n_conformations=args.n_conformations,
                n_output=args.n_output,
                rmsd_threshold=args.rmsd_threshold
            )
            
            conformations = modeler.run()
            
            if conformations:
                saved = save_ensemble(pdb_name, conformations, args.output_dir, modeler)
                
                energies = [c['energy'] for c in conformations]
                results[pdb_name] = {
                    'n_conformations': len(conformations),
                    'output_dir': os.path.join(args.output_dir, pdb_name),
                    'energies': energies
                }
                
                print(f"\n✓ Saved {len(conformations)} structures → "
                      f"{args.output_dir}/{pdb_name}/")
                print(f"  Energy range: {min(energies):.1f} – {max(energies):.1f}")
            else:
                skipped.append((pdb_name, "No valid conformations generated"))
        
        except ValueError as e:
            print(f"⚠ SKIPPED: {str(e)[:80]}")
            skipped.append((pdb_name, str(e)))
        except Exception as e:
            print(f"✗ ERROR: {str(e)}")
            import traceback
            traceback.print_exc()
            skipped.append((pdb_name, str(e)))
    
    # Summary
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    print(f"Processed: {len(results)} | Skipped: {len(skipped)}")
    
    if results:
        print("\nResults:")
        for name, data in results.items():
            print(f"  ✓ {name}: {data['n_conformations']} conformations "
                  f"(energy: {min(data['energies']):.1f} – {max(data['energies']):.1f})")
    
    if skipped:
        print("\nSkipped:")
        for name, reason in skipped:
            print(f"  ✗ {name}: {reason[:60]}")
    
    print(f"\nCompleted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Output directory: {os.path.abspath(args.output_dir)}/")


if __name__ == "__main__":
    main()
