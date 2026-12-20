"""Coordination, sharing, angles and primitive King rings on oxide networks."""
from __future__ import annotations
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from collections import Counter, defaultdict
from itertools import combinations_with_replacement
from types import SimpleNamespace
import math
import numpy as np
import networkx as nx

from .common import (build_bond_graph, load_pair_cutoffs, canonical_pair,
                     cation_projected_graph, entropy_from_counts, parse_list_csv,
                     normalized_hist)


def compute_oxide_polyhedra(atoms, args):
    symbols = atoms.get_chemical_symbols()
    pair_cutoffs = load_pair_cutoffs(args.pair_cutoffs)
    G = build_bond_graph(atoms, pair_cutoffs)
    centers = set(parse_list_csv(args.central_elements))
    ligands = set(parse_list_csv(args.ligand_elements))
    if not centers or not ligands:
        raise ValueError("oxide_polyhedra requires --central-elements and --ligand-elements")

    center_indices = [i for i, s in enumerate(symbols) if s in centers]
    ligand_sets = {}
    motif_counter = Counter()
    motif_by_el = defaultdict(Counter)
    cn_by_el = defaultdict(list)

    for i in center_indices:
        el = symbols[i]
        ligs = sorted([j for j in G.neighbors(i) if symbols[j] in ligands])
        ligand_sets[i] = set(ligs)
        cn = len(ligs)
        comp = Counter(symbols[j] for j in ligs)
        comp_str = "".join(f"{k}{comp[k]}" for k in sorted(comp))
        key = f"{el}|CN{cn}|{comp_str if comp_str else 'none'}"
        motif_counter[key] += 1
        motif_by_el[el][key] += 1
        cn_by_el[el].append(cn)

    feats = {}
    denom_centers = max(float(len(center_indices)), 1.0)
    for key, val in motif_counter.items():
        feats[f"Motif_polyhedra|coord_frac|{key}"] = float(val) / denom_centers
    feats["Motif_polyhedra|coord_entropy"] = entropy_from_counts(list(motif_counter.values()))
    for el in sorted(centers):
        den = max(float(sum(motif_by_el[el].values())), 1.0)
        arr = np.asarray(cn_by_el[el], dtype=float)
        feats[f"Motif_polyhedra|center_{el}|CN_mean"] = float(arr.mean()) if arr.size else 0.0
        feats[f"Motif_polyhedra|center_{el}|CN_std"] = float(arr.std()) if arr.size else 0.0
        for key, val in motif_by_el[el].items():
            feats[f"Motif_polyhedra|center_{el}|coord_frac|{key}"] = float(val) / den

    conn_counter = Counter()
    conn_pair_counter = Counter()
    total_links = 0
    for a_idx, i in enumerate(center_indices):
        for j in center_indices[a_idx + 1:]:
            ns = len(ligand_sets[i].intersection(ligand_sets[j]))
            if ns <= 0:
                continue
            typ = "corner" if ns == 1 else ("edge" if ns == 2 else "face")
            total_links += 1
            pair = canonical_pair(symbols[i], symbols[j])
            conn_counter[typ] += 1
            conn_pair_counter[(pair, typ)] += 1

    den_links = max(float(total_links), 1.0)
    den_poly = max(float(len(center_indices)), 1.0)
    for typ in ["corner", "edge", "face"]:
        feats[f"Motif_polyhedra|conn_{typ}_frac"] = float(conn_counter.get(typ, 0)) / den_links if total_links > 0 else 0.0
        feats[f"Motif_polyhedra|conn_{typ}_per_polyhedron"] = float(conn_counter.get(typ, 0)) / den_poly
    feats["Motif_polyhedra|conn_total_per_polyhedron"] = float(total_links) / den_poly
    feats["Motif_polyhedra|conn_entropy"] = entropy_from_counts([conn_counter.get(t, 0) for t in ["corner", "edge", "face"]])
    for (pair, typ), val in conn_pair_counter.items():
        feats[f"Motif_polyhedra|pair_{pair}|conn_{typ}_per_polyhedron"] = float(val) / den_poly
        feats[f"Motif_polyhedra|pair_{pair}|conn_{typ}_frac"] = float(val) / den_links if total_links > 0 else 0.0
    return feats


def parse_triplets(s: str):
    out = []
    for tok in parse_list_csv(s):
        parts = [x.strip() for x in tok.split("-")]
        if len(parts) != 3:
            raise ValueError(f"Invalid triplet '{tok}'. Use A-B-C where B is central.")
        out.append(tuple(parts))
    if not out:
        raise ValueError("--triplets is required, e.g. O-Ti-O,Ti-O-Ti")
    return out


def angle_deg(atoms, i: int, j: int, k: int) -> float:
    v1 = atoms.get_distance(j, i, mic=True, vector=True)
    v2 = atoms.get_distance(j, k, mic=True, vector=True)
    n1 = float(np.linalg.norm(v1)); n2 = float(np.linalg.norm(v2))
    if n1 <= 1e-12 or n2 <= 1e-12:
        return float("nan")
    cosv = float(np.dot(v1, v2) / (n1 * n2))
    cosv = max(-1.0, min(1.0, cosv))
    return float(math.degrees(math.acos(cosv)))


def collect_angles_for_triplet(atoms, G, triplet):
    A, B, C = triplet
    symbols = atoms.get_chemical_symbols()
    vals = []
    n_centers_with_angles = 0
    n_centers_total = 0
    for j, sj in enumerate(symbols):
        if sj != B:
            continue
        n_centers_total += 1
        neigh = list(G.neighbors(j))
        neigh_A = [i for i in neigh if symbols[i] == A]
        neigh_C = [i for i in neigh if symbols[i] == C]
        n_before = len(vals)
        if A == C:
            for ia in range(len(neigh_A)):
                for ib in range(ia + 1, len(neigh_A)):
                    a = angle_deg(atoms, neigh_A[ia], j, neigh_A[ib])
                    if np.isfinite(a):
                        vals.append(a)
        else:
            for i in neigh_A:
                for k in neigh_C:
                    if i == k:
                        continue
                    a = angle_deg(atoms, i, j, k)
                    if np.isfinite(a):
                        vals.append(a)
        if len(vals) > n_before:
            n_centers_with_angles += 1
    return vals, n_centers_with_angles, n_centers_total


def angles(atoms, args):
    pair_cutoffs = load_pair_cutoffs(args.pair_cutoffs)
    G = build_bond_graph(atoms, pair_cutoffs)
    triplets = parse_triplets(args.triplets)
    bins = np.arange(0.0, 180.0 + args.bin_width, args.bin_width, dtype=float)
    feats = {}
    n_atoms = max(float(len(atoms)), 1.0)
    for tri in triplets:
        label = "-".join(tri)
        vals, n_centers_with_angles, n_centers_total = collect_angles_for_triplet(atoms, G, tri)
        h = normalized_hist(vals, bins, density=True)
        for ib in range(len(h)):
            feats[f"Angle|{label}|hist_{bins[ib]:.1f}_{bins[ib+1]:.1f}"] = float(h[ib])
        arr = np.asarray(vals, dtype=float)
        feats[f"Angle|{label}|count_per_active_center"] = float(len(vals)) / max(float(n_centers_with_angles), 1.0)
        feats[f"Angle|{label}|count_per_all_{tri[1]}_center"] = float(len(vals)) / max(float(n_centers_total), 1.0)
        feats[f"Angle|{label}|count_per_atom"] = float(len(vals)) / n_atoms
        feats[f"Angle|{label}|mean_deg"] = float(arr.mean()) if arr.size else 0.0
        feats[f"Angle|{label}|std_deg"] = float(arr.std()) if arr.size else 0.0
        if arr.size >= 3:
            x = (arr - arr.mean()) / (arr.std() + 1e-12)
            feats[f"Angle|{label}|skew_deg"] = float(np.mean(x ** 3))
        else:
            feats[f"Angle|{label}|skew_deg"] = 0.0
    return feats


def canonical_cycle(cyc: Iterable[int]) -> Tuple[int, ...]:
    c = list(cyc)
    if len(c) > 1 and c[0] == c[-1]:
        c = c[:-1]
    n = len(c)
    if n == 0:
        return tuple()
    # rotate so smallest node id first; choose direction lexicographically.
    rots = []
    for seq in (c, list(reversed(c))):
        m = min(seq)
        starts = [i for i, x in enumerate(seq) if x == m]
        for st in starts:
            rots.append(tuple(seq[st:] + seq[:st]))
    return min(rots)


def king_rings(G: nx.Graph, max_ring: int = 12, all_shortest_paths: bool = False, max_paths_per_pair: int = 8) -> List[Tuple[int, ...]]:
    rings: Set[Tuple[int, ...]] = set()
    for c in G.nodes:
        nbs = sorted(G.neighbors(c))
        if len(nbs) < 2:
            continue
        H = G.copy()
        if c in H:
            H.remove_node(c)
        for ia in range(len(nbs)):
            for ib in range(ia + 1, len(nbs)):
                u, v = nbs[ia], nbs[ib]
                if u not in H or v not in H:
                    continue
                try:
                    if all_shortest_paths:
                        paths_iter = nx.all_shortest_paths(H, u, v)
                        for k, p in enumerate(paths_iter):
                            ring_len = len(p) + 1
                            if 3 <= ring_len <= max_ring:
                                rings.add(canonical_cycle([c] + list(p)))
                            if k + 1 >= max_paths_per_pair:
                                break
                    else:
                        p = nx.shortest_path(H, u, v)
                        ring_len = len(p) + 1
                        if 3 <= ring_len <= max_ring:
                            rings.add(canonical_cycle([c] + list(p)))
                except nx.NetworkXNoPath:
                    continue
    return sorted(rings, key=lambda x: (len(x), x))


def cycle_edges(cyc: Tuple[int, ...]) -> Set[Tuple[int, int]]:
    n = len(cyc)
    return {tuple(sorted((cyc[i], cyc[(i + 1) % n]))) for i in range(n)}


def cyclic_distance_indices(n: int, i: int, j: int) -> int:
    d = abs(i - j)
    return min(d, n - d)


def has_shortcut(G: nx.Graph, cyc: Tuple[int, ...]) -> bool:
    """Primitive shortcut test.
    A candidate is rejected if two ring nodes have an external/chord path shorter
    than their shortest distance along the ring.
    """
    n = len(cyc)
    ecycle = cycle_edges(cyc)
    H = G.copy()
    # remove the candidate ring edges; chords/external shortcuts remain.
    H.remove_edges_from(list(ecycle))
    pos = {node: i for i, node in enumerate(cyc)}
    for a_i in range(n):
        for b_i in range(a_i + 1, n):
            ring_d = cyclic_distance_indices(n, a_i, b_i)
            if ring_d <= 1:
                continue
            u, v = cyc[a_i], cyc[b_i]
            if u not in H or v not in H:
                continue
            try:
                # stop if longer than ring_d-1 is required
                sp = nx.shortest_path_length(H, u, v)
                if sp < ring_d:
                    return True
            except nx.NetworkXNoPath:
                pass
    return False


def primitive_filter(G: nx.Graph, candidates: Iterable[Tuple[int, ...]]) -> List[Tuple[int, ...]]:
    out = []
    seen = set()
    for cyc in candidates:
        cc = canonical_cycle(cyc)
        if cc in seen or len(cc) < 3:
            continue
        seen.add(cc)
        if not has_shortcut(G, cc):
            out.append(cc)
    return sorted(out, key=lambda x: (len(x), x))


def ring_features(rings: List[Tuple[int, ...]], n_nodes: int, max_ring: int, prefix: str) -> dict:
    sizes = [len(r) for r in rings]
    c = Counter(sizes)
    total = len(sizes)
    denom = max(float(n_nodes), 1.0)
    feats = {}
    for k in range(3, max_ring + 1):
        feats[f"{prefix}|ring_count_per_node|n{k}"] = float(c.get(k, 0)) / denom
        feats[f"{prefix}|ring_frac|n{k}"] = float(c.get(k, 0)) / float(total) if total > 0 else 0.0
    arr = np.asarray(sizes, dtype=np.float64)
    feats[f"{prefix}|ring_total_per_node"] = float(total) / denom
    feats[f"{prefix}|ring_size_mean"] = float(arr.mean()) if arr.size else 0.0
    feats[f"{prefix}|ring_size_std"] = float(arr.std()) if arr.size else 0.0
    feats[f"{prefix}|ring_size_entropy"] = entropy_from_counts([c.get(k, 0) for k in range(3, max_ring + 1)])
    feats[f"{prefix}|small_ring_frac_3_4"] = sum(c.get(k, 0) for k in (3, 4)) / float(total) if total > 0 else 0.0
    feats[f"{prefix}|medium_ring_frac_5_7"] = sum(c.get(k, 0) for k in (5, 6, 7)) / float(total) if total > 0 else 0.0
    feats[f"{prefix}|large_ring_frac_ge8"] = sum(v for k, v in c.items() if k >= 8) / float(total) if total > 0 else 0.0
    return feats


def triplets_for(cations):
    return ",".join([f"O-{el}-O" for el in cations] +
                    [f"{a}-O-{b}" for a, b in combinations_with_replacement(cations, 2)])

def settings(cations, cutoff):
    return SimpleNamespace(pair_cutoffs=str(cutoff), graph_mode="cation_projected",
                           method="primitive_from_king", max_ring=10, all_shortest_paths=False,
                           max_paths_per_pair=8, central_elements=",".join(cations),
                           ligand_elements="O", cations=",".join(cations), anions="O",
                           triplets=triplets_for(cations), bin_width=5.)


def calculate(atoms, family, cations, cutoffs):
    args = settings(cations, cutoffs)
    if family == 'poly':
        return compute_oxide_polyhedra(atoms, args)
    if family == 'angle':
        return angles(atoms, args)
    if family != 'ring':
        raise ValueError(f"Unknown oxide descriptor {family}")
    bonds = build_bond_graph(atoms, load_pair_cutoffs(str(cutoffs)))
    graph = cation_projected_graph(atoms, bonds, cations, ['O'])
    candidates = king_rings(graph, 10, False, 8)
    rings = primitive_filter(graph, candidates)
    return ring_features(rings, len(graph), 10, "Ring_primitive_from_king_cation_projected")
