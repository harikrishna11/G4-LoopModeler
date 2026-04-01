# G4-LoopModeler

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![DOI](https://img.shields.io/badge/DOI-10.1021%2Facs.jcim.XXXX-green.svg)](#citation)

**G4-LoopModeler: A Fragment Assembly and Cyclic Coordindate Descent Loop Closure Algorithm for Conformational Sampling of G-Quadruplex Loop Regions**

The biological function and specific ligand recognition of G-quadruplex (G4) nucleic acids are fundamentally dictated by the highly dynamic, polymorphic nature of their connecting loop regions. However, characterizing the full conformational landscape of G4 loops remains computationally prohibitive. Standard molecular dynamics (MD) simulations are severely bottlenecked by microsecond-to-millisecond transition timescales and well-documented force-field artifacts, notably the artificial penalization of the native γ-trans backbone conformation in parallel propeller loops. To overcome these critical limitations, we introduce G4-LoopModeler, a novel computational pipeline that integrates Fragment Assembly with a Cyclic Coordinate Descent inverse kinematics algorithm. By decoupling conformational generation from classical force-field energy evaluations, our method rapidly solves the geometric loop-closure problem across rugged free-energy landscapes. Comprehensive benchmarking across 12 structurally diverse DNA and RNA G4 topologies quantitatively establishes a structure-dynamics dichotomy: short propeller loops act as rigid straitjackets with restricted conformational entropy, whereas longer lateral and diagonal loops function as highly polymorphic entropic springs. Crucially, G4-LoopModeler successfully bypasses known MD artifacts, recovering experimentally valid γ-trans geometries while strictly conserving native sugar pucker phenotypes and high stereochemical fidelity. By generating thousands of physically realistic and biologically relevant structural decoys in minutes, this approach offers an orders-of-magnitude speedup over traditional sampling methods, providing a robust, high-throughput platform for ensemble-based virtual screening, MD refinements, dynamic docking, and the rational design of topology-specific G4 therapeutics.


<p align="center">
  <img src="benchmark_figures/grand_summary_benchmark.png" width="700" alt="G4-LoopModeler Benchmark Summary">
</p>

---

## Features

- **Fragment Assembly** with backbone torsion perturbations for conformational diversity
- **CCD Loop Closure** for geometrically valid loop reconnection
- **Multi-loop Sampling** with independent per-loop sampling and global validation
- **Clash Detection** (intra-loop, loop–core, inter-loop) with hard/soft thresholds
- **Composite Scoring** integrating bond geometry, steric clashes, and energy
- **RMSD-based Clustering** for selection of diverse representative conformations
- **Mix-and-Match** assembly for multi-loop structures
- Optional **OpenMM Energy Minimization** with restrained core
- Supports both **DNA** and **RNA** G-quadruplex structures

---

## Installation

### From Source (recommended)

```bash
git clone https://github.com/YOUR_USERNAME/G4-LoopModeler.git
cd G4-LoopModeler
pip install .
```

### Basic (NumPy only — geometry-based sampling)

```bash
pip install numpy>=1.20.0
```

### With OpenMM Minimization (recommended for production)

```bash
conda install -c conda-forge openmm pdbfixer
pip install numpy>=1.20.0
```

---

## Quick Start

### Command Line

```bash
# Single structure
python run_g4_loop_modeler.py examples/1XAV.pdb

# Multiple structures
python run_g4_loop_modeler.py examples/*.pdb

# Custom parameters
python run_g4_loop_modeler.py examples/1XAV.pdb \
    --n_conformations 2000 \
    --n_output 100 \
    --rmsd_threshold 1.5 \
    -o results/
```

### Python API

```python
from g4_loop_modeler import G4LoopModeler

# Initialize modeler
modeler = G4LoopModeler(
    "examples/1XAV.pdb",
    n_conformations=1000,   # Total conformations to sample
    n_output=50,            # Max diverse output structures
    rmsd_threshold=2.0      # RMSD clustering threshold (Å)
)

# Run sampling
conformations = modeler.run()

# Access results
for conf in conformations:
    energy = conf['energy']
    loop_chains = conf['loop_chains']
    coords = conf['coords']
    print(f"Energy: {energy:.1f}")
```

---

## Algorithm Overview

1. **Structure Parsing**: Read PDB, detect G-tetrad core via Hoogsteen hydrogen bonding geometry, identify loop regions and terminal overhangs.

2. **Conformational Sampling**: For each loop:
   - Apply stochastic backbone torsion perturbations (α, β angles) with Gaussian noise
   - Close the loop using Cyclic Coordinate Descent (CCD) targeting ideal O3ʹ–P bond geometry
   - Validate: reject severe clashes (<1.5 Å), penalize moderate clashes (1.5–2.0 Å)

3. **Composite Scoring**: Rank accepted conformations by:
   - Bond geometry deviations
   - Intra-loop steric clashes
   - Loop–core clashes
   - Inter-loop clashes (multi-loop systems)

4. **Multi-loop Assembly**: For structures with ≥2 loops, a mix-and-match step combines independently sampled loops, validated by inter-loop clash checking.

5. **Clustering & Selection**: Greedy leader-follower RMSD-based clustering selects diverse representative conformations.

---

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `n_conformations` | 1000 | Total conformations to sample |
| `n_output` | 50 | Maximum diverse output structures |
| `rmsd_threshold` | 2.0 Å | RMSD threshold for clustering |

---

## Output

Each output PDB file contains the **complete G-quadruplex structure** with:
- Fixed G-tetrad core (B-factor = 0.0)
- Modified loop conformations (B-factor = 50.0)
- Standard PDB format compatible with PyMOL, VMD, Chimera, etc.

Output files are named: `{PDB_ID}_ensemble_{001..N}.pdb`

---

## Benchmark Dataset

The `examples/` folder contains 13 representative G-quadruplex structures spanning all major topological families:

| PDB ID | Topology | Description | Loops |
|--------|----------|-------------|-------|
| 1XAV | Parallel | c-MYC promoter G4 | 3 propeller |
| 1KF1 | Parallel | Human telomeric (K⁺) | 3 propeller |
| 143D | Antiparallel | Human telomeric (Na⁺) | Lateral + diagonal |
| 2HY9 | Hybrid-1 | Human telomeric | Lateral + propeller |
| 2JPZ | Hybrid-2 | Human telomeric | Lateral + propeller |
| 2L7V | Hybrid | Modified telomeric | Mixed |
| 2LBY | Hybrid | Modified telomeric | Mixed |
| 3IBK | Antiparallel | Thrombin binding aptamer | Lateral |
| 5MBR | Parallel (RNA) | TERRA RNA G4 | 3 propeller |
| 6KFJ | Antiparallel | NOP56 | Lateral + diagonal |
| 6ZL9 | Antiparallel (chair) | Chair-type | Lateral |
| 7CV3 | Antiparallel | Modified aptamer | Mixed |
| 2KKA | Parallel | VEGF promoter | 3 propeller |

Pre-computed ensemble conformations for these structures are available in `benchmark_results/ensembles/`.

---

## Repository Structure

```
G4-LoopModeler/
├── g4_loop_modeler/           # Core Python package
│   ├── __init__.py
│   └── core/
│       ├── fragment_assembly.py   # Main modeler (CCD + fragment assembly)
│       └── g4_utils.py            # PDB parsing, G-tetrad detection, RMSD
├── run_g4_loop_modeler.py     # CLI entry point
├── examples/                  # 13 benchmark G4 PDB structures
├── benchmark_results/
│   └── ensembles/             # Pre-computed ensemble PDBs
├── benchmark_figures/         # Generated benchmark analysis figures
├── scripts/                   # Benchmark and analysis scripts
│   ├── benchmark_all_structures.py
│   ├── benchmark_sampling.py
│   ├── calculate_advanced_metrics.py
│   ├── calculate_sugar_puckering.py
│   ├── generate_figures.py
│   └── ...
├── setup.py
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Scripts

The `scripts/` directory contains analysis and benchmarking tools:

| Script | Description |
|--------|-------------|
| `benchmark_all_structures.py` | Run full benchmark across all 13 structures |
| `benchmark_sampling.py` | Sampling efficiency analysis |
| `calculate_advanced_metrics.py` | Compute advanced structural metrics |
| `calculate_sugar_puckering.py` | Sugar pucker (pseudorotation) analysis |
| `generate_figures.py` | Generate publication-quality benchmark figures |
| `run_perturbation_benchmark_all.py` | Perturbation scale optimization |
| `comprehensive_benchmark.py` | Comprehensive benchmark pipeline |

---

## Dependencies

- **Required**: `numpy >= 1.20.0`
- **Optional**:
  - `openmm >= 7.7.0` — energy minimization
  - `pdbfixer` — structure repair (requires OpenMM)
  - `scipy >= 1.7.0` — advanced analysis
  - `matplotlib >= 3.4.0` — figure generation

---

## Citation

If you use G4-LoopModeler in your research, please cite:

> Aravindhan, S.; Harikrishna, S. G4-LoopModeler: A Fragment Assembly and Cyclic Coordinate Descent Loop Closure Algorithm for Conformational Sampling of G-Quadruplex Loop Regions.* **2026**. *(submitted)*

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## Contact

For questions, bug reports, or feature requests, please [open an issue](https://github.com/YOUR_USERNAME/G4-LoopModeler/issues) on GitHub.
