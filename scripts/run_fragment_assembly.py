#!/usr/bin/env python3
"""
Run Fragment Assembly method on all PDB files.
Generates complete G-quadruplex structures with varied loop conformations.
Uses proper torsion perturbations and CCD loop closure.
"""

import os
import sys
import glob
import numpy as np
from datetime import datetime

# Add parent directory to path for package imports
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

def main():
    print(f"Starting Fragment Assembly at {datetime.now()}")
    print("="*60)
    
    # Create output directory
    OUTPUT_DIR = "fragment_assembly_results"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Output directory: {OUTPUT_DIR}/")
    
    # Import the Fragment Assembly modeler
    from g4_loop_modeler import FragmentAssemblyModeler
    
    # Find all PDB files in the examples directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    examples_dir = os.path.join(script_dir, '..', 'examples')
    pdb_files = sorted(glob.glob(os.path.join(examples_dir, "*.pdb")))
    print(f"Found {len(pdb_files)} PDB files\n")
    
    # Store results
    results = {}
    skipped_files = []
    
    def save_complete_structure(pdb_name, conformations, output_dir, modeler):
        """
        Save complete quadruplex structures with ALL loops modified.
        Each output file contains the core + all modified loops.
        Uses standard PDB format compatible with PyMOL and other tools.
        """
        saved_files = []
        pdb_output_dir = os.path.join(output_dir, pdb_name)
        os.makedirs(pdb_output_dir, exist_ok=True)
        
        # Get all residues from original structure
        all_residues = modeler.all_residues
        core_residue_nums = modeler.core_residue_nums
        
        # Get all loop residue numbers
        all_loop_nums = set()
        for loop_info in modeler.loop_info:
            all_loop_nums.update(loop_info['residue_nums'])
        
        def standardize_atom_name(name):
            """Keep atom names as-is - PDB format uses prime characters."""
            # Do NOT convert H2'' to H22 - PyMOL needs the prime characters
            # to correctly identify sugar hydrogens vs base hydrogens
            return name.strip()
        
        def format_atom_name(name, element):
            """Format atom name for PDB columns 13-16.
            
            PDB convention:
            - 1-char element atoms: start in column 14 (e.g., " C  ", " N  ")
            - 2-char element atoms: start in column 13 (e.g., "CA  ", "FE  ")
            - For hydrogens: if name is 4 chars (like H2''), left-justify
            """
            name = name.strip()
            
            # 4-character names (like H2'', H5'') - left justify
            if len(name) >= 4:
                return name[:4]
            # 1-character names
            elif len(name) == 1:
                return f" {name}  "
            # 2-character names  
            elif len(name) == 2:
                return f" {name} "
            # 3-character names (like H2', C5')
            else:
                return f" {name}"
        
        for i, conf in enumerate(conformations):
            output_file = os.path.join(pdb_output_dir, f"{pdb_name}_ensemble_{i+1:03d}.pdb")
            
            # Get modified loop residues from loop chains
            loop_chains = conf.get('loop_chains', [])
            energy = conf.get('energy', 0.0)
            
            # Build map: residue_num -> modified residue
            modified_map = {}
            for chain in loop_chains:
                for res in chain.residues:
                    modified_map[res.num] = res
            
            # Track atom serial numbers (for debugging)
            atom_serial_map = {}  # (res_num, atom_name) -> serial
            
            with open(output_file, 'w') as f:
                f.write(f"REMARK  G4 Loop Modeler - Fragment Assembly Method\n")
                f.write(f"REMARK  Source: {pdb_name}.pdb\n")
                f.write(f"REMARK  Ensemble member: {i+1}\n")
                f.write(f"REMARK  Energy score: {energy:.1f}\n")
                f.write(f"REMARK  Number of loops modified: {len(loop_chains)}\n")
                f.write(f"REMARK  Core residues (fixed): {sorted(core_residue_nums)}\n")
                f.write(f"REMARK  Loop residues (sampled): {sorted(all_loop_nums)}\n")
                f.write(f"MODEL     {i+1:4d}\n")
                
                atom_num = 1
                prev_res_o3_serial = None  # Track O3' from previous residue for P bond
                
                # Write all residues in order
                for res in sorted(all_residues, key=lambda r: r.num):
                    # Use modified residue if available, else original
                    is_loop = res.num in modified_map
                    source_res = modified_map.get(res.num, res)
                    b_factor = 50.0 if is_loop else 0.0
                    
                    # Sort atoms: heavy atoms first (standard order), then hydrogens
                    heavy_order = ["P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", 
                                   "O3'", "C2'", "O2'", "C1'", "N9", "C8", "N7", "C5", 
                                   "C6", "O6", "N6", "N1", "C2", "N2", "O2", "N3", "C4", 
                                   "N4", "O4", "C5M", "C7"]
                    
                    def atom_sort_key(a):
                        name = a.name.strip()
                        if name.startswith('H'):
                            return (1, name)  # Hydrogens last
                        try:
                            return (0, heavy_order.index(name))
                        except ValueError:
                            return (0, 100)
                    
                    sorted_atoms = sorted(source_res.atoms, key=atom_sort_key)
                    
                    res_atom_serials = {}  # atom_name -> serial for this residue
                    
                    for atom in sorted_atoms:
                        atom_name_raw = standardize_atom_name(atom.name)
                        element = atom.element.strip().upper() if atom.element else ''
                        if not element:
                            if atom_name_raw.startswith('H'):
                                element = 'H'
                            elif atom_name_raw[0] in 'CNOPS':
                                element = atom_name_raw[0]
                            else:
                                element = 'C'
                        
                        # Skip hydrogen atoms for clean output
                        if element == 'H':
                            continue
                        
                        atom_name_fmt = format_atom_name(atom_name_raw, element)
                        
                        # Write proper PDB format
                        line = (f"ATOM  {atom_num:5d} {atom_name_fmt:4s}"
                               f" {source_res.name:>3s} A{source_res.num:4d}    "
                               f"{atom.coords[0]:8.3f}{atom.coords[1]:8.3f}{atom.coords[2]:8.3f}"
                               f"  1.00{b_factor:6.2f}          {element:>2s}\n")
                        f.write(line)
                        
                        res_atom_serials[atom_name_raw] = atom_num
                        atom_serial_map[(source_res.num, atom_name_raw)] = atom_num
                        atom_num += 1
                    
                    # Track O3' for debugging
                    prev_res_o3_serial = res_atom_serials.get("O3'")
                
                f.write("TER\n")
                # Note: Not writing CONECT records - PyMOL auto-detects bonds
                # for standard nucleotide residues based on atom distances
                f.write("ENDMDL\n")
                f.write("END\n")
            
            saved_files.append(output_file)
        
        # Count residues
        print(f"  Core: {len(core_residue_nums)} residues | Loops: {len(all_loop_nums)} residues")
        
        return saved_files
    
    # Process each PDB file
    for i, pdb_file in enumerate(pdb_files):
        pdb_name = os.path.basename(pdb_file).replace('.pdb', '')
        print(f"\n{'='*60}")
        print(f"[{i+1}/{len(pdb_files)}] Processing: {pdb_name}")
        print(f"{'='*60}")
        
        try:
            # Create modeler
            modeler = FragmentAssemblyModeler(
                pdb_file, 
                n_conformations=200,  # Good balance of speed and diversity
                n_output=10,
                rmsd_threshold=1.5
            )
            
            # Run the modeler
            conformations = modeler.run()
            
            if conformations:
                # Save complete structures
                saved_files = save_complete_structure(
                    pdb_name, conformations, OUTPUT_DIR, modeler
                )
                
                results[pdb_name] = {
                    'n_conformations': len(conformations),
                    'output_dir': os.path.join(OUTPUT_DIR, pdb_name),
                    'energies': [c['energy'] for c in conformations]
                }
                
                print(f"\n✓ Saved {len(conformations)} complete structures to {OUTPUT_DIR}/{pdb_name}/")
                print(f"  Energy range: {min(results[pdb_name]['energies']):.1f} - {max(results[pdb_name]['energies']):.1f}")
            else:
                skipped_files.append((pdb_name, "No valid conformations"))
            
        except ValueError as e:
            print(f"⚠ SKIPPED: {str(e)[:80]}")
            skipped_files.append((pdb_name, str(e)))
        except Exception as e:
            print(f"✗ ERROR: {str(e)}")
            import traceback
            traceback.print_exc()
            skipped_files.append((pdb_name, str(e)))
    
    # Summary
    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    print(f"Processed: {len(results)} files | Skipped: {len(skipped_files)} files")
    print(f"Output: {os.path.abspath(OUTPUT_DIR)}/")
    
    if results:
        print("\nResults:")
        for pdb_name, data in results.items():
            print(f"  ✓ {pdb_name}: {data['n_conformations']} conformations "
                  f"(energy: {min(data['energies']):.1f} - {max(data['energies']):.1f})")
    
    if skipped_files:
        print("\nSkipped:")
        for pdb_name, reason in skipped_files:
            print(f"  ✗ {pdb_name}")
    
    print(f"\nCompleted at {datetime.now()}")


if __name__ == "__main__":
    main()
