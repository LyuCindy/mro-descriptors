"""Compute pair counts and an optional block in the configured feature order."""
import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

from ase.io import read
import numpy as np

from descriptors import common, oxide
from descriptors.connectivity import LINKS, connectivity_rates

CONFIG = Path(__file__).resolve().parent / 'config'
SYSTEMS = ('TiO2', 'Ta2O5', 'NT4', 'NT8', 'ZrCuAl')


def schema(system):
    if system not in SYSTEMS:
        raise ValueError(f'Unsupported system {system}')
    fields = json.loads((CONFIG / f'{system}.json').read_text())
    if system in ('NT4', 'NT8'):
        fields['links'] = LINKS
    if system == 'Ta2O5':
        fields.update(angle=None, ring=None)
    return fields


def vector(atoms, system, family='pdm', *, descriptor_only=False):
    fields = schema(system)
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
    if family == 'soap':
        from descriptors.alloy import soap_features
        values = soap_features(atoms)
    elif system == 'ZrCuAl':
        from descriptors import alloy
        values = alloy.calculate(atoms, family)
    else:
        cutoffs = CONFIG / f'{system}_cutoffs.json'
        cations = sorted(set(atoms.get_chemical_symbols()) - {'O'})
        if family == 'links':
            motif = oxide.calculate(atoms, 'poly', cations, cutoffs)
            values = connectivity_rates(motif, cations)
        else:
            values = oxide.calculate(atoms, family, cations, cutoffs)
    # Rare coordination, sharing and Voronoi categories may be absent in one cell.
    out = {} if descriptor_only else {name: pairs[name] for name in fields['pdm']}
    for name in (fields[family] if fields[family] is not None else sorted(values)):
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
    parser.add_argument('family', choices=['pdm','poly','ring','angle','vboo','soap','links'])
    parser.add_argument('inputs', nargs='+', type=Path, help='Files or directories of VASP/CIF files')
    parser.add_argument('-o', '--output', type=Path, required=True)
    parser.add_argument('--descriptor-only', action='store_true', help='Omit the PDM columns from a combined output')
    args = parser.parse_args()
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
    # Finish the entire batch before exposing the file to other processes.
    tmp = tempfile.NamedTemporaryFile(mode='w', dir=args.output.parent, newline='',
                                      encoding='utf-8', delete=False)
    try:
        with tmp as handle:
            writer = None
            for path in files:
                values = vector(read(path), args.system, args.family,
                                descriptor_only=args.descriptor_only)
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=['structure', *values])
                    writer.writeheader()
                writer.writerow({'structure':path.name, **values})
        os.link(tmp.name, args.output)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    print(f'{len(files)} structures, {len(values)} features, {args.output}')


if __name__ == '__main__':
    main()
