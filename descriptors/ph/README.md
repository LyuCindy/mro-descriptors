# Persistent homology

Install the [project dependencies](../../README.md#1-installation) and run the commands from the repository root.

## Calculate features for one structure

Step 1 computes persistence diagrams and their hierarchies. Step 2 converts them to a feature vector.

```bash
python descriptors/ph/MRO_PH_step1.py --in_path examples/ZrCuAl_demo.vasp --out_dir work/demo/ph1 --force_pbc --lattice_search_range 2 --seed 42
python descriptors/ph/MRO_PH_step2.py --step1_root work/demo/ph1 --out_root work/demo/step2/step2_output --include_hierarchy
```

The vector and its layout are in `work/demo/step2/step2_output/ZrCuAl_demo/` as `features.npy` and `features_meta.json`.

## Select 150 features on a training set

Place structures of one composition in `training/`. Use unique filename stems. Prepare `energies.csv` with columns `name` (input filename) and `energy` (energy per atom in consistent units). Step 3 uses the 500 lowest energies by default and requires at least 20 matching structures.

```bash
python descriptors/ph/MRO_PH_step1.py --in_dir training --out_dir work/train/ph1 --force_pbc --lattice_search_range 2 --seed 42
python descriptors/ph/MRO_PH_step2.py --step1_root work/train/ph1 --out_root work/train/step2/step2_output --include_hierarchy
python descriptors/ph/MRO_PH_step3.py --step2_parent work/train/step2 --sorted_energy_csv energies.csv --outdir work/selection
python descriptors/ph/MRO_PH_step4.py --step2_parent work/train/step2 --selection_dir work/selection --outdir work/train/ph150
```

Step 3 saves the selected indices and feature names in `work/selection/`. Step 4 writes `work/train/ph150/global150_all_structures.csv`. Match its `material_id` column to `structure` in the PDM table.

## Apply the same selection to new structures

Use the same composition and Step 2 settings. Reuse the training selection for validation, test and reference structures. For the ZrCuAl example above, run the following after fitting the selection on ZrCuAl.

```bash
python descriptors/ph/MRO_PH_step4.py --step2_parent work/demo/step2 --selection_dir work/selection --outdir work/demo/ph150
```
