# MRO Descriptors

## Overview

MRO Descriptors calculates structural features from periodic oxide and metallic glass structures. The outputs can be used as conditioning inputs for [ApolloX](https://github.com/FNC001/ApolloX).

## Features

- Element-pair counts (PDM), polyhedral coordination and connectivity, bond angles and rings
- Smooth overlap of atomic positions (SOAP), Voronoi motifs and bond-orientational order (BOO)
- Persistent homology (PH)
- Paired sampling with fixed-cell or volume control in ApolloX

## System Requirements

- Python 3.12
- CPU for descriptor calculations
- A separate ApolloX environment and a trained model for structure generation

# 1. Installation

```bash
conda create -n mro python=3.12 -y
conda activate mro

git clone https://github.com/LyuCindy/mro-descriptors.git
cd mro-descriptors
python -m pip install -r requirements.txt
```

# 2. Data Preparation

Place periodic structures in VASP or CIF format in a directory. Use one composition per directory and a unique filename for each structure. Run the commands below from the repository root.

The [examples](examples/) directory contains two niobate reference glasses and a synthetic Zr–Cu–Al structure.

# 3. Calculate Structural Descriptors

## 3.1 Oxides

```bash
python compute.py NT4 pdm examples/NT4.vasp -o work/pairs.csv
python compute.py NT4 poly examples/NT4.vasp -o work/NT4.csv
python compute.py NT8 poly examples/NT8.vasp -o work/NT8.csv
python compute.py NT4 angle examples/NT4.vasp --descriptor-only -o work/angles.csv
python compute.py NT8 angle examples/NT8.vasp --descriptor-only -o work/NT8_angles.csv
python compute.py NT8 ring examples/NT8.vasp -o work/rings.csv
```

Use `poly` for Poly in binary oxides and Motif in niobates. For NT4 and NT8, `angle` uses the 150 feature names selected for each system in [config](config/). Add `--full-angle` when loading an ApolloX checkpoint trained with the full angle block.

## 3.2 Metallic Glasses

```bash
python compute.py ZrCuAl soap examples/ZrCuAl_demo.vasp --descriptor-only -o work/soap.csv
python compute.py ZrCuAl vboo examples/ZrCuAl_demo.vasp --descriptor-only -o work/vboo.csv
```

## 3.3 Batch Calculation and Output

Replace the input file with a directory to process multiple structures. Specify a new output filename for each run.

```bash
python compute.py NT4 angle examples/NT4.vasp -o work/PDM_Angle.csv
```

Each row contains a filename followed by PDM and the requested descriptor. Use `--descriptor-only` to omit PDM. The table lists the dimensions of each block separately.

| System | PDM | Poly / Motif | Angle | Ring | SOAP | Voronoi + BOO | PH |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TiO2, Ta2O5 | 3 | 27 | 84 | 23 | — | — | — |
| NT4 | 15 | 131 | 150 | 23 | — | — | — |
| NT8 | 15 | 127 | 150 | 23 | — | — | — |
| ZrCuAl | 6 | — | — | — | 150 | 150 | 150 |

# 4. Calculate Persistent Homology

Run steps 1 and 2 to construct the persistence diagrams and feature vectors. Step 4 uses the supplied indices and feature names. Run step 3 only to fit a new feature selection on training data.

```bash
python ph/MRO_PH_step1.py --in_path examples/ZrCuAl_demo.vasp --out_dir work/ph1 --force_pbc --lattice_search_range 2 --seed 42
python ph/MRO_PH_step2.py --step1_root work/ph1 --out_root work/step2/step2_output --include_hierarchy
python ph/MRO_PH_step4.py --step2_parent work/step2 --outdir work/ph150
```

The file `work/ph150/global150_all_structures.csv` contains two identifiers and 150 PH features. Join the PH and PDM tables by structure identifier.

# 5. Paired Sampling with ApolloX

Load your trained model in the [ApolloX environment](https://github.com/FNC001/ApolloX). Prepare the ordered atomic numbers and normalised descriptor tensors using the feature order and scalers saved with the checkpoint.

```python
from analysis.paired_sampling import sample
from analysis.cell_protocol import late_rescale

outputs, records, cells = sample(
    model, props, numbers, system, target, attempts, mode, cell,
    lattice_params_to_matrix_torch
)
```

For 176-atom niobate cells, use the same target identifier and attempt IDs for paired draws.

| Mode | Cell during denoising |
| --- | --- |
| `reference` | Full reference cell for each separately trained model |
| `predicted` (A) | Predicted cell |
| `scaled` (B) | Predicted cell scaled to the target volume |

Use the same PDM weights for A and B. Before fixed-cell relaxation, apply `late_rescale(atoms_A, target_volume, cell_B)` with the final cell from the matching B attempt.

# 6. Calculate Yield

Replace the path below with the path to the Source Data archive.

```bash
python -m analysis.check_yields path/to/Source_Data.zip
```

The command prints the qualifying structure counts by model, screening criterion and volume-mismatch quartile.
