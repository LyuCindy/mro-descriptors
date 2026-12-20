"""Pair counts, periodic neighbour graphs and feature normalisation."""
from __future__ import annotations
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from collections import Counter, defaultdict
from itertools import combinations_with_replacement
import json
import numpy as np
from ase.neighborlist import neighbor_list


def read_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_list_csv(s: str) -> List[str]:
    if s is None:
        return []
    return [x.strip() for x in str(s).split(",") if x.strip()]


def canonical_pair(a: str, b: str) -> str:
    return f"{a}-{b}" if a <= b else f"{b}-{a}"


def load_pair_cutoffs(path: Optional[str]) -> Dict[str, float]:
    if not path:
        return {}
    raw = read_json(path)
    out: Dict[str, float] = {}
    for k, v in raw.items():
        if "-" not in k:
            raise ValueError(f"Invalid pair key '{k}'. Use e.g. Ti-O")
        a, b = [x.strip() for x in k.split("-", 1)]
        val = float(v)
        if val > 0:
            out[canonical_pair(a, b)] = val
    return out


def atoms_symbols(atoms) -> List[str]:
    return list(atoms.get_chemical_symbols())


def max_cutoff(pair_cutoffs: Dict[str, float]) -> float:
    vals = [float(v) for v in pair_cutoffs.values() if float(v) > 0]
    if not vals:
        raise ValueError("pair_cutoffs is empty. Provide a JSON with positive pair cutoffs.")
    return max(vals)


def build_bond_graph(atoms, pair_cutoffs: Dict[str, float]):
    import networkx as nx
    symbols = atoms_symbols(atoms)
    G = nx.Graph()
    for i, s in enumerate(symbols):
        G.add_node(i, element=s)
    rmax = max_cutoff(pair_cutoffs)
    i_arr, j_arr, d_arr = neighbor_list("ijd", atoms, cutoff=rmax, self_interaction=False)
    seen = set()
    for i, j, d in zip(i_arr, j_arr, d_arr):
        i = int(i); j = int(j)
        if i == j:
            continue
        key = canonical_pair(symbols[i], symbols[j])
        c = pair_cutoffs.get(key, 0.0)
        if c <= 0 or float(d) > c:
            continue
        ekey = (min(i, j), max(i, j))
        if ekey in seen:
            continue
        seen.add(ekey)
        G.add_edge(i, j, distance=float(d), pair=key)
    return G


def cation_projected_graph(atoms, bond_graph, cations: Sequence[str], anions: Sequence[str]):
    import networkx as nx
    symbols = atoms_symbols(atoms)
    cset, aset = set(cations), set(anions)
    P = nx.Graph()
    cats = [i for i, s in enumerate(symbols) if s in cset]
    for i in cats:
        P.add_node(i, element=symbols[i])
    anion_to_cations: Dict[int, List[int]] = defaultdict(list)
    for aidx, s in enumerate(symbols):
        if s not in aset:
            continue
        for nb in bond_graph.neighbors(aidx):
            if symbols[nb] in cset:
                anion_to_cations[aidx].append(int(nb))
    pair_to_shared: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for aidx, cat_list in anion_to_cations.items():
        cat_list = sorted(set(cat_list))
        for ii in range(len(cat_list)):
            for jj in range(ii + 1, len(cat_list)):
                u, v = cat_list[ii], cat_list[jj]
                pair_to_shared[(u, v)].append(aidx)
    for (u, v), shared in pair_to_shared.items():
        P.add_edge(u, v, shared_anions=shared, n_shared=len(shared), pair=canonical_pair(symbols[u], symbols[v]))
    return P


def normalized_hist(values: Sequence[float], bins: np.ndarray, density: bool = True) -> np.ndarray:
    if len(values) == 0:
        return np.zeros(len(bins) - 1, dtype=np.float64)
    h, _ = np.histogram(np.asarray(values, dtype=float), bins=bins)
    h = h.astype(np.float64)
    s = float(h.sum())
    if density and s > 0:
        h /= s
    return h


def entropy_from_counts(counts: Sequence[float], eps: float = 1e-12) -> float:
    c = np.asarray(counts, dtype=np.float64)
    s = float(c.sum())
    if s <= eps:
        return 0.0
    p = c / s
    p = p[p > eps]
    return float(-np.sum(p * np.log(p)))


def l2_normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(v))
    return v.copy() if n <= eps else v / n


def pdm_features(atoms, cutoff=5.):
    symbols = np.array(atoms.get_chemical_symbols())
    i,j = np.triu_indices(len(atoms),1)
    vectors = atoms.positions[j]-atoms.positions[i]
    cell = np.asarray(atoms.cell)
    vectors -= np.rint(vectors @ np.linalg.inv(cell)) @ cell
    active = np.einsum('ij,ij->i',vectors,vectors) < cutoff**2
    counter = Counter(''.join(sorted((symbols[a],symbols[b]))) for a,b in zip(i[active],j[active]))
    return {a+b:int(counter[a+b]) for a,b in combinations_with_replacement(sorted(set(symbols)),2)}
