"""Compute pair counts and an optional block in the configured feature order."""
import argparse
import csv
import json
from pathlib import Path

from ase.io import read
import numpy as np

from descriptors import common, oxide

CONFIG = Path(__file__).resolve().parent / 'config'
SYSTEMS = ('TiO2', 'Ta2O5', 'NT4', 'NT8', 'ZrCuAl')


def schema(system, *, full_angle=False):
    if system not in SYSTEMS:
        raise ValueError(f'Unsupported system {system}')
    fields = json.loads((CONFIG / f'{system}.json').read_text())
    if system in ('NT4', 'NT8') and not full_angle:
        names = json.loads((CONFIG / f'{system}_angle150.json').read_text())
        if len(names) != 150 or len(set(names)) != 150 or not set(names) <= set(fields['angle']):
            raise ValueError(f'Invalid Angle selection for {system}')
        fields['angle'] = names
    return fields


def vector(atoms, system, family='pdm', *, full_angle=False, descriptor_only=False):
    fields = schema(system, full_angle=full_angle)
    if family not in fields:
        raise ValueError(f'{system}: choose from {list(fields)}')
    if not atoms.pbc.all() or atoms.cell.rank != 3:
        raise ValueError('A periodic three-dimensional cell is required')
    if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell).all():
        raise ValueError('Non-finite coordinates or cell')
    pairs = common.pdm_features(atoms)
    if set(pairs) != set(fields['pdm']):
        raise ValueError(f'Element set differs from {system}')
    if family == 'pdm':
        return {name: pairs[name] for name in fields['pdm']}
    if system == 'ZrCuAl':
        from descriptors import alloy
        values = alloy.calculate(atoms, family)
    else:
        cutoffs = CONFIG / f'{system}_cutoffs.json'
        cations = sorted(set(atoms.get_chemical_symbols()) - {'O'})
        values = oxide.calculate(atoms, family, cations, cutoffs)
    # Rare coordination, sharing and Voronoi categories may be absent in one cell.
    out = {} if descriptor_only else {name: pairs[name] for name in fields['pdm']}
    for name in fields[family]:
        if name not in values and not any(tag in name for tag in
                ('|coord_frac|', '|pair_', '|frac|')):
            raise KeyError(f'Missing descriptor {name}')
        out[name] = float(values.get(name, 0.0))
    if not np.isfinite(list(out.values())).all():
        raise ValueError('Non-finite feature value')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('system', choices=SYSTEMS)
    parser.add_argument('family', choices=['pdm','poly','ring','angle','vboo','soap'])
    parser.add_argument('inputs', nargs='+', type=Path, help='Files or directories of VASP/CIF files')
    parser.add_argument('-o', '--output', type=Path, required=True)
    parser.add_argument('--descriptor-only', action='store_true', help='Omit the PDM columns from a combined output')
    parser.add_argument('--full-angle', action='store_true', help='Use all angles for checkpoints trained on the full block')
    args = parser.parse_args()
    if args.full_angle and (args.family != 'angle' or args.system not in ('NT4', 'NT8')):
        parser.error('--full-angle requires NT4 or NT8 and the angle family.')
    if args.descriptor_only and args.family == 'pdm':
        parser.error('Choose a descriptor family to use --descriptor-only.')
    if args.family not in schema(args.system):
        parser.error(f'Unsupported family {args.family} for {args.system}.')
    files = []
    for p in args.inputs:
        if p.is_dir():
            files.extend(sorted(f for f in p.iterdir() if f.suffix.lower() in
                                ('.vasp','.cif','.poscar','.extxyz') or f.name in ('POSCAR','CONTCAR')))
        else:
            files.append(p)
    if not files or len(set(f.name for f in files)) != len(files):
        parser.error('Supply at least one structure and use unique filenames.')
    if args.output.resolve() in {f.resolve() for f in files}:
        parser.error('Output must differ from input files.')
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open('x', newline='', encoding='utf-8') as handle:
        writer = None
        for path in files:
            values = vector(read(path), args.system, args.family,
                            full_angle=args.full_angle, descriptor_only=args.descriptor_only)
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=['structure', *values])
                writer.writeheader()
            writer.writerow({'structure':path.name, **values})
    print(f'{len(files)} structures, {len(values)} features, {args.output}')


if __name__ == '__main__':
    main()
