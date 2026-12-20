"""Group element-resolved Motif rates by sharing mode and cation pair."""
from collections import Counter
from itertools import combinations_with_replacement

import numpy as np

GROUPS = ("Nb_Nb", "Nb_RE", "RE_RE")
MODES = ("corner", "edge", "face")
LINKS = [f"links_{group}_{mode}" for group in GROUPS for mode in MODES]


def connectivity_rates(motif, cations):
    """Count each unordered pair once. All rates use the total cation count."""
    species = sorted(set(cations))
    if "Nb" not in species or len(species) != 4:
        raise ValueError("Expected Nb and three rare-earth species")
    totals = Counter()
    for left, right in combinations_with_replacement(species, 2):
        group = GROUPS[(left != "Nb") + (right != "Nb")]
        for mode in MODES:
            key = f"Motif_polyhedra|pair_{left}-{right}|conn_{mode}_per_polyhedron"
            totals[f"links_{group}_{mode}"] += motif.get(key, 0.0)
    for mode in MODES:
        expected = motif[f"Motif_polyhedra|conn_{mode}_per_polyhedron"]
        if not np.isclose(sum(totals[f"links_{g}_{mode}"] for g in GROUPS), expected):
            raise ValueError(f"Incomplete {mode} connectivity")
    return {key: totals[key] for key in LINKS}
