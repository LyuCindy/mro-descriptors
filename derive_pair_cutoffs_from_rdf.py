#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
derive_pair_cutoffs_from_rdf.py

Derive pair-specific bond cutoffs from ensemble-averaged partial RDFs.
Designed for MRO descriptors that depend on a bond graph: Ring, oxide-polyhedra Motif, and Angle.

Main outputs:
  - cutoffs_<system>.json          : {"Ti-O": 2.45, ...}
  - cutoffs_<system>_meta.json     : peak/minimum diagnostics and flags
  - cutoffs_<system>_summary.csv   : human-readable table
  - rdf_<system>_partial.csv       : r and g_ij(r) curves
  - rdf_<system>_partial.png       : plot with selected cutoffs

Typical use:
  python derive_pair_cutoffs_from_rdf.py \
    --in_dir ./TiO2_structures \
    --system TiO2 \
    --pairs Ti-O \
    --sample 1000 \
    --rmax 6.0 \
    --dr 0.02 \
    --out_dir ./cutoff_TiO2 \
    --seed 42 \
    --plots

Notes:
  - Use relaxed/inherent structures if your descriptors are computed on relaxed structures.
  - For paper-quality results, inspect the PNG/CSV and run a +/-0.1 Å sensitivity check.
  - This script estimates cutoffs from the first minimum after the first RDF peak.
"""

from __future__ import annotations

import os
import re
import json
import csv
import argparse
import random
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional

import numpy as np

try:
    from ase.io import read as ase_read
    from ase.neighborlist import neighbor_list
except Exception as exc:
    raise ImportError("Need ASE. Install with: pip install ase") from exc


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def canonical_pair(a: str, b: str) -> str:
    return f"{a}-{b}" if a <= b else f"{b}-{a}"


def parse_pairs(s: str) -> List[Tuple[str, str]]:
    out = []
    for tok in str(s).split(','):
        tok = tok.strip()
        if not tok:
            continue
        if '-' not in tok:
            raise ValueError(f"Bad pair token '{tok}'. Use e.g. Ti-O,Ta-O")
        a, b = [x.strip() for x in tok.split('-', 1)]
        out.append((a, b))
    return out


def list_structure_files(in_dir: str, exts: str) -> List[str]:
    ext_tuple = tuple(e.strip().lower() for e in exts.split(',') if e.strip())
    files = []
    for root, _, names in os.walk(in_dir):
        for name in names:
            if name.lower().endswith(ext_tuple):
                files.append(os.path.join(root, name))
    return sorted(files)


def smooth_curve(y: np.ndarray, window: int = 11, polyorder: int = 3) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if y.size < 5:
        return y.copy()
    # enforce odd window
    w = int(window)
    if w % 2 == 0:
        w += 1
    w = min(w, y.size if y.size % 2 == 1 else y.size - 1)
    if w < 5:
        return y.copy()
    try:
        from scipy.signal import savgol_filter
        return savgol_filter(y, window_length=w, polyorder=min(polyorder, w - 2), mode='interp')
    except Exception:
        # fallback: simple moving average
        pad = w // 2
        yy = np.pad(y, pad_width=pad, mode='edge')
        kernel = np.ones(w, dtype=float) / float(w)
        return np.convolve(yy, kernel, mode='valid')


def local_extrema_indices(y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return local maxima and minima indices using sign changes."""
    y = np.asarray(y, dtype=float)
    if y.size < 3:
        return np.array([], dtype=int), np.array([], dtype=int)
    dy = np.diff(y)
    # avoid flat noise by propagating nonzero signs
    sign = np.sign(dy)
    for i in range(1, len(sign)):
        if sign[i] == 0:
            sign[i] = sign[i - 1]
    for i in range(len(sign) - 2, -1, -1):
        if sign[i] == 0:
            sign[i] = sign[i + 1]
    maxima = np.where((sign[:-1] > 0) & (sign[1:] < 0))[0] + 1
    minima = np.where((sign[:-1] < 0) & (sign[1:] > 0))[0] + 1
    return maxima.astype(int), minima.astype(int)


@dataclass
class CutoffResult:
    pair: str
    cutoff_A: Optional[float]
    r_peak_A: Optional[float]
    g_peak: Optional[float]
    r_min_A: Optional[float]
    g_min: Optional[float]
    cn_minus_0p10: Optional[float]
    cn_at_cutoff: Optional[float]
    cn_plus_0p10: Optional[float]
    status: str
    note: str


def choose_first_minimum(r: np.ndarray, g: np.ndarray,
                         r_start: float = 0.5,
                         r_stop: Optional[float] = None,
                         min_peak_height_frac: float = 0.15,
                         min_peak_prominence_frac: float = 0.05) -> Tuple[Optional[int], Optional[int], str]:
    """
    Choose the first RDF peak and first minimum after it.
    Returns (peak_index, min_index, note).
    """
    r = np.asarray(r, dtype=float)
    g = np.asarray(g, dtype=float)
    if r_stop is None:
        r_stop = float(r[-1])
    mask = (r >= float(r_start)) & (r <= float(r_stop))
    idx = np.where(mask)[0]
    if idx.size < 5 or not np.any(np.isfinite(g[idx])):
        return None, None, "not enough RDF points in search window"

    maxima, minima = local_extrema_indices(g)
    maxima = maxima[(r[maxima] >= r_start) & (r[maxima] <= r_stop)]
    minima = minima[(r[minima] >= r_start) & (r[minima] <= r_stop)]

    gmax_global = float(np.nanmax(g[idx]))
    if gmax_global <= 1e-12:
        return None, None, "RDF is nearly zero"

    # Prefer scipy peaks with prominence if available.
    peak_idx = None
    try:
        from scipy.signal import find_peaks
        peaks, props = find_peaks(g[idx], prominence=max(min_peak_prominence_frac * gmax_global, 1e-6))
        peaks = idx[peaks]
        peaks = peaks[g[peaks] >= min_peak_height_frac * gmax_global]
        if peaks.size:
            peak_idx = int(peaks[0])
    except Exception:
        pass

    if peak_idx is None:
        candidates = maxima[g[maxima] >= min_peak_height_frac * gmax_global]
        if candidates.size:
            peak_idx = int(candidates[0])
        else:
            # fallback: global maximum in early window
            peak_idx = int(idx[np.argmax(g[idx])])

    # first local minimum after peak. Require at least ~0.08 Å after peak to avoid tiny ripples.
    after = minima[(minima > peak_idx) & (r[minima] > r[peak_idx] + 0.08)]
    if after.size:
        min_idx = int(after[0])
        return peak_idx, min_idx, "first local minimum after first peak"

    # fallback: minimum in a bounded post-peak window.
    post = idx[(idx > peak_idx) & (r[idx] <= min(float(r[peak_idx] + 2.0), r_stop))]
    if post.size >= 3:
        min_idx = int(post[np.argmin(g[post])])
        return peak_idx, min_idx, "fallback: minimum in peak+2 Å window"

    return peak_idx, None, "no minimum found after first peak"


def compute_cn_from_counts(pair: str, cutoff: float, r_edges: np.ndarray,
                           hist_counts: np.ndarray, central_counts_sum: float) -> float:
    """Average number of pair-neighbors per central atom up to cutoff."""
    if cutoff is None or central_counts_sum <= 0:
        return float('nan')
    bin_mask = r_edges[1:] <= float(cutoff)
    return float(np.sum(hist_counts[bin_mask]) / central_counts_sum)


def main() -> None:
    ap = argparse.ArgumentParser(description="Derive pair cutoffs from ensemble partial RDF first minima.")
    ap.add_argument("--in_dir", required=True, help="Directory containing structures. Recursively searched.")
    ap.add_argument("--system", required=True, help="System label, e.g. TiO2, Ta2O5.")
    ap.add_argument("--pairs", required=True, help="Comma-separated pairs, e.g. Ti-O or Fe-O,Co-O,Ni-O,Mo-O,B-O")
    ap.add_argument("--out_dir", default="cutoff_rdf_out", help="Output directory.")
    ap.add_argument("--exts", default=".vasp,.cif,.poscar,.contcar,.xyz", help="Structure file extensions.")
    ap.add_argument("--sample", type=int, default=1000, help="Number of structures sampled. <=0 means use all.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rmax", type=float, default=6.0)
    ap.add_argument("--dr", type=float, default=0.02)
    ap.add_argument("--smooth-window", type=int, default=11)
    ap.add_argument("--smooth-polyorder", type=int, default=3)
    ap.add_argument("--r-start", type=float, default=0.5, help="Start of peak search window.")
    ap.add_argument("--r-stop", type=float, default=None, help="End of peak search window. Default=rmax.")
    ap.add_argument("--min-peak-height-frac", type=float, default=0.15)
    ap.add_argument("--min-peak-prominence-frac", type=float, default=0.05)
    ap.add_argument("--plots", action="store_true")
    args = ap.parse_args()

    ensure_dir(args.out_dir)
    pairs_raw = parse_pairs(args.pairs)
    # use canonical names for outputs, but keep a,b for central CN convention
    pair_specs = []
    for a, b in pairs_raw:
        # (central/reference element, neighbor element, canonical internal key, user-facing output key)
        pair_specs.append((a, b, canonical_pair(a, b), f"{a}-{b}"))

    paths = list_structure_files(args.in_dir, args.exts)
    if not paths:
        raise RuntimeError(f"No structure files found in {args.in_dir}")
    if args.sample and args.sample > 0 and len(paths) > args.sample:
        rng = random.Random(args.seed)
        paths = sorted(rng.sample(paths, args.sample))

    r_edges = np.arange(0.0, float(args.rmax) + float(args.dr) * 0.5, float(args.dr))
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    shell_vol = (4.0 / 3.0) * np.pi * (r_edges[1:] ** 3 - r_edges[:-1] ** 3)

    hist_counts: Dict[str, np.ndarray] = {key: np.zeros_like(r_centers, dtype=np.float64) for _, _, key, _ in pair_specs}
    denom_shell: Dict[str, np.ndarray] = {key: np.zeros_like(r_centers, dtype=np.float64) for _, _, key, _ in pair_specs}
    central_counts_sum: Dict[str, float] = {key: 0.0 for _, _, key, _ in pair_specs}
    n_used = 0
    skipped = []

    max_r = float(args.rmax)
    pair_set = set(key for _, _, key, _ in pair_specs)

    for idx_path, path in enumerate(paths, 1):
        try:
            atoms = ase_read(path)
            symbols = list(atoms.get_chemical_symbols())
            V = float(atoms.get_volume())
            if V <= 1e-8:
                raise ValueError("non-positive cell volume")
            counts_el = {el: symbols.count(el) for el in set(symbols)}

            # denominator per structure
            for a, b, key, out_key in pair_specs:
                na = counts_el.get(a, 0)
                nb = counts_el.get(b, 0)
                if na <= 0 or nb <= 0:
                    continue
                if a == b:
                    central_counts_sum[key] += float(na)
                    den_pref = float(na * max(na - 1, 0)) / V
                else:
                    central_counts_sum[key] += float(na)
                    den_pref = float(na * nb) / V
                denom_shell[key] += den_pref * shell_vol

            # unique neighbor pairs up to rmax
            i_arr, j_arr, d_arr = neighbor_list("ijd", atoms, cutoff=max_r, self_interaction=False)
            seen = set()
            for i, j, d in zip(i_arr, j_arr, d_arr):
                i = int(i); j = int(j)
                if i == j:
                    continue
                ekey = (min(i, j), max(i, j))
                if ekey in seen:
                    continue
                seen.add(ekey)
                si, sj = symbols[i], symbols[j]
                key = canonical_pair(si, sj)
                if key not in pair_set:
                    continue
                bin_idx = int(float(d) / float(args.dr))
                if 0 <= bin_idx < len(r_centers):
                    # For same-species RDF, each unordered pair contributes two ordered neighbors.
                    weight = 2.0 if si == sj else 1.0
                    hist_counts[key][bin_idx] += weight
            n_used += 1
        except Exception as exc:
            skipped.append((path, str(exc)))

    if n_used <= 0:
        raise RuntimeError("No structures could be processed.")

    cutoffs = {}
    meta = {
        "system": args.system,
        "n_structures_used": int(n_used),
        "n_structures_skipped": int(len(skipped)),
        "sample_requested": int(args.sample),
        "seed": int(args.seed),
        "rmax_A": float(args.rmax),
        "dr_A": float(args.dr),
        "rdf_source": "ensemble-averaged relaxed/inherent structures supplied in --in_dir",
        "cutoff_rule": "first minimum after the first peak of the smoothed partial RDF",
        "pairs": {},
    }

    rdf_table = {"r_A": r_centers}
    summary_rows = []

    for a, b, key, out_key in pair_specs:
        den = denom_shell[key]
        g = np.divide(hist_counts[key], den, out=np.zeros_like(hist_counts[key]), where=den > 1e-16)
        g_s = smooth_curve(g, window=args.smooth_window, polyorder=args.smooth_polyorder)
        peak_idx, min_idx, note = choose_first_minimum(
            r_centers, g_s,
            r_start=args.r_start,
            r_stop=args.r_stop if args.r_stop is not None else args.rmax,
            min_peak_height_frac=args.min_peak_height_frac,
            min_peak_prominence_frac=args.min_peak_prominence_frac,
        )
        status = "ok"
        cutoff = None
        r_peak = g_peak = r_min = g_min = None
        if peak_idx is None or min_idx is None:
            status = "bad"
            note = f"failed: {note}"
        else:
            r_peak = float(r_centers[peak_idx]); g_peak = float(g_s[peak_idx])
            r_min = float(r_centers[min_idx]); g_min = float(g_s[min_idx])
            cutoff = r_min
            cutoffs[out_key] = round(cutoff, 4)
            # basic flags
            if g_peak <= 1e-8 or g_min > 0.85 * g_peak:
                status = "warning"
                note += "; shallow first minimum"
            if r_min <= r_peak:
                status = "bad"
                note += "; minimum not after peak"

        cn_m = cn_0 = cn_p = None
        if cutoff is not None:
            cn_m = compute_cn_from_counts(key, max(cutoff - 0.10, 0.0), r_edges, hist_counts[key], central_counts_sum[key])
            cn_0 = compute_cn_from_counts(key, cutoff, r_edges, hist_counts[key], central_counts_sum[key])
            cn_p = compute_cn_from_counts(key, cutoff + 0.10, r_edges, hist_counts[key], central_counts_sum[key])

        res = CutoffResult(
            pair=out_key,
            cutoff_A=cutoff,
            r_peak_A=r_peak,
            g_peak=g_peak,
            r_min_A=r_min,
            g_min=g_min,
            cn_minus_0p10=cn_m,
            cn_at_cutoff=cn_0,
            cn_plus_0p10=cn_p,
            status=status,
            note=note,
        )
        meta["pairs"][out_key] = asdict(res)
        rdf_table[f"g_{out_key}"] = g
        rdf_table[f"g_{out_key}_smooth"] = g_s
        summary_rows.append(asdict(res))

    # write outputs
    cutoff_path = os.path.join(args.out_dir, f"cutoffs_{args.system}.json")
    with open(cutoff_path, "w", encoding="utf-8") as f:
        json.dump(cutoffs, f, indent=2)
    with open(os.path.join(args.out_dir, f"cutoffs_{args.system}_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    with open(os.path.join(args.out_dir, f"cutoffs_{args.system}_summary.csv"), "w", newline="", encoding="utf-8") as f:
        fieldnames = list(summary_rows[0].keys()) if summary_rows else []
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in summary_rows:
            w.writerow(row)

    rdf_csv = os.path.join(args.out_dir, f"rdf_{args.system}_partial.csv")
    rdf_cols = list(rdf_table.keys())
    with open(rdf_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(rdf_cols)
        for i in range(len(r_centers)):
            w.writerow([float(np.asarray(rdf_table[c])[i]) for c in rdf_cols])

    if args.plots:
        try:
            import matplotlib.pyplot as plt
            plt.rcParams.update({"font.family": "Arial", "axes.grid": False})
            plt.figure(figsize=(7.2, 4.8))
            for _, _, key, out_key in pair_specs:
                g_s = np.asarray(rdf_table[f"g_{out_key}_smooth"])
                plt.plot(r_centers, g_s, label=key)
                c = meta["pairs"][out_key].get("cutoff_A")
                if c is not None:
                    plt.axvline(float(c), linestyle="--", linewidth=1)
            plt.xlabel("r (Å)")
            plt.ylabel("partial RDF g$_{ij}$(r)")
            plt.title(f"{args.system}: ensemble partial RDF cutoffs")
            plt.legend(frameon=False)
            plt.tight_layout()
            plt.savefig(os.path.join(args.out_dir, f"rdf_{args.system}_partial.png"), dpi=300)
            plt.close()
        except Exception as exc:
            print(f"[WARN] Plot failed: {exc}")

    if skipped:
        with open(os.path.join(args.out_dir, "skipped_structures.txt"), "w", encoding="utf-8") as f:
            for p, msg in skipped:
                f.write(f"{p}\t{msg}\n")

    print("Done.")
    print(f"Processed structures: {n_used}; skipped: {len(skipped)}")
    print(f"Cutoffs JSON: {cutoff_path}")
    print("Summary:")
    for row in summary_rows:
        print(f"  {row['pair']:10s} cutoff={row['cutoff_A']} Å  peak={row['r_peak_A']} Å  status={row['status']}  {row['note']}")


if __name__ == "__main__":
    main()
