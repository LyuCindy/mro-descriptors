"""Periodic Voronoi motifs, bond-orientational order and averaged SOAP."""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import json
from itertools import combinations, product
from types import SimpleNamespace
import math
import numpy as np
from scipy.spatial import Voronoi
from scipy.special import sph_harm

from .common import entropy_from_counts, parse_list_csv, l2_normalize


DEFAULT_SIGNATURES = [
    (0, 0, 12, 0), (0, 1, 10, 2), (0, 2, 8, 2), (0, 2, 8, 4),
    (0, 3, 6, 4), (0, 4, 4, 4), (0, 0, 12, 2), (0, 1, 10, 4),
]


def signature_name(sig):
    return "<" + ",".join(str(int(x)) for x in sig) + ">"


def wigner_coeffs(l: int):
    from sympy.physics.wigner import wigner_3j
    coeffs = []
    for m1 in range(-l, l + 1):
        for m2 in range(-l, l + 1):
            m3 = -m1 - m2
            if -l <= m3 <= l:
                val = float(wigner_3j(l, l, l, m1, m2, m3).evalf())
                if abs(val) > 1e-14:
                    coeffs.append((m1, m2, m3, val))
    return coeffs


def stats_features(prefix, vals, feats):
    vals = np.asarray(vals, dtype=float)
    if vals.size == 0:
        feats[f"{prefix}|mean"] = 0.0
        feats[f"{prefix}|std"] = 0.0
        feats[f"{prefix}|q10"] = 0.0
        feats[f"{prefix}|q50"] = 0.0
        feats[f"{prefix}|q90"] = 0.0
    else:
        feats[f"{prefix}|mean"] = float(vals.mean())
        feats[f"{prefix}|std"] = float(vals.std())
        feats[f"{prefix}|q10"] = float(np.quantile(vals, 0.10))
        feats[f"{prefix}|q50"] = float(np.quantile(vals, 0.50))
        feats[f"{prefix}|q90"] = float(np.quantile(vals, 0.90))


def periodic_voronoi(atoms, padding=10.0):
    cell = np.asarray(atoms.cell)
    if not np.allclose(cell, np.diag(np.diag(cell)), atol=1e-8):
        raise ValueError('This validated batch kernel requires positive orthogonal cells')
    lengths = np.diag(cell)
    if np.any(lengths <= 0):
        raise ValueError('Nonpositive cell')
    positions = atoms.get_positions() % lengths
    n = len(atoms)
    points, indices, images = [positions], [np.arange(n)], [np.zeros((n, 3), int)]
    layers = np.ceil(padding / lengths).astype(int)
    for shift in product(*(range(-v, v + 1) for v in layers)):
        if shift == (0, 0, 0):
            continue
        translated = positions + np.array(shift)*lengths
        keep = np.all((translated >= -padding) & (translated <= lengths + padding), axis=1)
        if np.any(keep):
            points.append(translated[keep]); indices.append(np.flatnonzero(keep))
            images.append(np.tile(shift, (int(keep.sum()), 1)))
    points = np.vstack(points); indices = np.concatenate(indices); images = np.vstack(images)
    voro = Voronoi(points)
    facets = []
    for ridge in np.flatnonzero(np.any(voro.ridge_points < n, axis=1)):
        u, v = voro.ridge_points[ridge]
        vertices = voro.ridge_vertices[ridge]
        if -1 in vertices or len(vertices) < 3:
            raise RuntimeError('Unbounded central Voronoi facet; increase padding')
        if u < n:
            facets.append((int(u), int(v), vertices))
        if v < n:
            facets.append((int(v), int(u), vertices))
    triangles, face_ids = [], []
    for fi, (i, _, verts) in enumerate(facets):
        vv = voro.vertices[verts] - positions[i]
        triangles.extend(np.stack([np.broadcast_to(vv[0], vv[1:-1].shape), vv[1:-1], vv[2:]], axis=1))
        face_ids.extend([fi]*(len(verts)-2))
    triangles = np.asarray(triangles)
    aa, bb, cc = triangles[:,0], triangles[:,1], triangles[:,2]
    la, lb, lc = [np.linalg.norm(x, axis=1) for x in (aa, bb, cc)]
    numerator = np.abs(np.einsum('ij,ij->i', aa, np.cross(bb, cc)))
    denominator = la*lb*lc + np.einsum('ij,ij->i',aa,bb)*lc + np.einsum('ij,ij->i',aa,cc)*lb + np.einsum('ij,ij->i',bb,cc)*la
    angles = np.bincount(face_ids, weights=2*np.arctan2(numerator, denominator), minlength=len(facets))
    result = [[] for _ in range(n)]
    for (i, j, verts), angle in zip(facets, angles):
        result[i].append({'site_index':int(indices[j]), 'image':tuple(int(x) for x in images[j]),
                          'vector':points[j]-positions[i], 'solid_angle':float(angle), 'n_verts':len(verts)})
    for faces in result:
        total = sum(f['solid_angle'] for f in faces)
        if abs(total - 4*np.pi) > 1e-6:
            raise RuntimeError(f'Voronoi cell is not closed: solid angle sum={total}')
        maximum = max(f['solid_angle'] for f in faces)
        for face in faces:
            face['weight'] = face['solid_angle']/maximum
        faces.sort(key=lambda f:(f['site_index'], f['image']))
    return result


def filtered(faces, threshold=.01):
    return [[f for f in row if f['weight'] >= threshold] for row in faces]


@lru_cache(None)
def coefficients(l):
    return wigner_coeffs(l)


def boo_features(atoms, faces, threshold=.01):
    neigh = filtered(faces, threshold)
    symbols = np.array(atoms.get_chemical_symbols())
    n = len(atoms)
    counts = np.array([len(row) for row in neigh])
    if np.any(counts == 0):
        raise RuntimeError('Empty Voronoi neighborhood')
    ii = np.repeat(np.arange(n), counts)
    jj = np.array([d['site_index'] for row in neigh for d in row])
    vectors = np.array([d['vector'] for row in neigh for d in row])
    radius = np.linalg.norm(vectors, axis=1)
    theta = np.arccos(np.clip(vectors[:,2]/radius,-1,1))
    phi = np.arctan2(vectors[:,1],vectors[:,0])
    prefix = 'BOO|full_structure'
    feats = {}
    stats_features(prefix+'|CN',counts,feats)
    feats[prefix+'|n_sites_used_frac'] = 1.
    feats[prefix+'|center_fraction_of_original_atoms'] = 1.
    feats[prefix+'|neighbor_refs_per_used_site'] = float(counts.mean())
    for l in [4,6]:
        values = sph_harm(np.arange(-l,l+1)[None,:],l,phi[:,None],theta[:,None])
        q = np.zeros((n,2*l+1),complex); np.add.at(q,ii,values); q /= counts[:,None]
        qb = q.copy(); np.add.at(qb,ii,q[jj]); qb /= (counts+1)[:,None]
        for suffix, array in [('',q),('bar',qb)]:
            norm2 = np.sum(abs(array)**2,axis=1)
            Q = np.sqrt(4*np.pi/(2*l+1)*norm2)
            W = np.zeros(n,complex)
            for m1,m2,m3,c in coefficients(l):
                W += c*array[:,m1+l]*array[:,m2+l]*array[:,m3+l]
            W = np.divide(W.real,norm2**1.5,out=np.zeros(n),where=norm2>1e-16)
            for label, vals in [(f'Q{suffix}{l}',Q),(f'W{suffix}{l}',W)]:
                stats_features(prefix+'|'+label,vals,feats)
                for el in sorted(set(symbols)):
                    stats_features(prefix+'|center_'+el+'|'+label,vals[symbols==el],feats)
    return feats


class CachedVoronoi:
    def __init__(self, faces, structure):
        self.faces, self.structure = faces, structure

    def get_voronoi_polyhedra(self, structure, i):
        return {k:{'solid_angle':f['solid_angle'],'n_verts':f['n_verts']} for k,f in enumerate(self.faces[i])}

    def get_nn_info(self, structure, i):
        return [{**f,'site':SimpleNamespace(coords=np.array(structure[i].coords)+f['vector'])} for f in self.faces[i]]


def _extract_weight_and_nverts(info):
    if not isinstance(info, dict):
        return 0.0, None
    w = info.get("weight", info.get("solid_angle", info.get("angle_normalized", 0.0)))
    try:
        w = float(w)
    except Exception:
        w = 0.0
    nverts = info.get("n_verts", info.get("num_verts", None))
    if nverts is None:
        verts = info.get("vertices", info.get("verts", None))
        if verts is not None:
            try:
                nverts = len(verts)
            except Exception:
                nverts = None
    return w, nverts


def voronoi_signature_for_site(vnn, structure, i: int, min_face_weight: float):
    """Return (<n3,n4,n5,n6>, CN, n_missing_nverts, n_faces_considered)."""
    try:
        poly = vnn.get_voronoi_polyhedra(structure, i)
    except Exception:
        return None, 0, 0, 0
    counts = {3: 0, 4: 0, 5: 0, 6: 0}
    cn = 0
    n_missing = 0
    n_considered = 0
    weights = [_extract_weight_and_nverts(info)[0] for info in poly.values()]
    max_weight = max(weights, default=0.0)
    for _, info in poly.items():
        w, nverts = _extract_weight_and_nverts(info)
        if max_weight <= 0 or w / max_weight < float(min_face_weight):
            continue
        n_considered += 1
        if nverts is None:
            n_missing += 1
            continue
        nv = int(nverts)
        cn += 1
        counts[nv] = counts.get(nv, 0) + 1
    signature = tuple(counts.get(k, 0) for k in range(3, max(counts) + 1))
    return signature, cn, n_missing, n_considered


def compute_voronoi(atoms, faces):
    args = SimpleNamespace(min_face_weight=0.01, top_n=80, by_element=True,
                           max_missing_nverts_frac=0.05, min_valid_site_frac=0.8,
                           allow_bad_voronoi=False)
    center_set = set(atoms.get_chemical_symbols())
    original_n_atoms = len(atoms)
    scope_note = "full_structure"
    structure = atoms
    vnn = CachedVoronoi(faces, structure)
    symbols = atoms.get_chemical_symbols()
    center_indices = list(range(len(atoms)))
    sig_counter = Counter()
    sig_by_el = defaultdict(Counter)
    cn_list = []
    cn_by_el = defaultdict(list)
    n_valid = 0
    n_missing_total = 0
    n_considered_total = 0
    sig_whitelist = list(DEFAULT_SIGNATURES)

    for i in center_indices:
        el = symbols[i]
        sig, cn, nmiss, ncons = voronoi_signature_for_site(vnn, structure, i, args.min_face_weight)
        n_missing_total += nmiss
        n_considered_total += ncons
        if sig is None or cn <= 0:
            continue
        n_valid += 1
        cn_list.append(cn)
        cn_by_el[el].append(cn)
        sig_counter[sig] += 1
        sig_by_el[el][sig] += 1
        if sig not in sig_whitelist:
            sig_whitelist.append(sig)

    missing_frac = n_missing_total / max(float(n_considered_total), 1.0)
    valid_frac = n_valid / max(float(len(center_indices)), 1.0)
    if (missing_frac > args.max_missing_nverts_frac or valid_frac < args.min_valid_site_frac) and not args.allow_bad_voronoi:
        raise RuntimeError(
            f"Voronoi sanity check failed: missing_nverts_frac={missing_frac:.3f}, "
            f"valid_center_site_frac={valid_frac:.3f}. This usually means your pymatgen version "
            f"does not expose face vertex counts or the scope/element filter is invalid. "
            f"Use --allow-bad-voronoi only for debugging, or switch to radical/weighted Voronoi."
        )

    feats = {}
    denom = max(float(n_valid), 1.0)
    seen_sorted = [s for s, _ in sig_counter.most_common(args.top_n)]
    sigs = []
    for s in sig_whitelist + seen_sorted:
        if s not in sigs:
            sigs.append(s)
    for sig in sigs:
        feats[f"Motif_voronoi|{scope_note}|frac|{signature_name(sig)}"] = float(sig_counter.get(sig, 0)) / denom
    ico = sig_counter.get((0, 0, 12, 0), 0)
    ico_like = sum(v for sig, v in sig_counter.items() if len(sig) >= 4 and sig[2] >= 10 and sig[0] + sig[1] <= 2)
    feats[f"Motif_voronoi|{scope_note}|frac_full_icosa_<0,0,12,0>"] = float(ico) / denom
    feats[f"Motif_voronoi|{scope_note}|frac_icosa_like_n5_ge10"] = float(ico_like) / denom
    arr = np.asarray(cn_list, dtype=float)
    feats[f"Motif_voronoi|{scope_note}|CN_mean"] = float(arr.mean()) if arr.size else 0.0
    feats[f"Motif_voronoi|{scope_note}|CN_std"] = float(arr.std()) if arr.size else 0.0
    feats[f"Motif_voronoi|{scope_note}|signature_entropy"] = entropy_from_counts(list(sig_counter.values()))
    feats[f"Motif_voronoi|{scope_note}|valid_center_site_frac"] = float(valid_frac)
    feats[f"Motif_voronoi|{scope_note}|missing_nverts_frac"] = float(missing_frac)
    feats[f"Motif_voronoi|{scope_note}|center_fraction_of_original_atoms"] = float(len(center_indices)) / max(float(original_n_atoms), 1.0)
    if args.by_element:
        for el in sorted(center_set):
            den = max(float(sum(sig_by_el[el].values())), 1.0)
            for sig in sigs:
                feats[f"Motif_voronoi|{scope_note}|center_{el}|frac|{signature_name(sig)}"] = float(sig_by_el[el].get(sig, 0)) / den
            a = np.asarray(cn_by_el[el], dtype=float)
            feats[f"Motif_voronoi|{scope_note}|center_{el}|CN_mean"] = float(a.mean()) if a.size else 0.0
    return feats


def make_soap(species, rcut, nmax, lmax, sigma, periodic, average, sparse=False):
    try:
        from dscribe.descriptors import SOAP
    except Exception as exc:
        raise ImportError("Need DScribe. Install: pip install dscribe") from exc
    kwargs_new = dict(species=species, r_cut=rcut, n_max=nmax, l_max=lmax,
                      sigma=sigma, periodic=periodic, average=average, sparse=sparse)
    kwargs_old = dict(species=species, rcut=rcut, nmax=nmax, lmax=lmax,
                      sigma=sigma, periodic=periodic, average=average, sparse=sparse)
    try:
        return SOAP(**kwargs_new)
    except TypeError:
        return SOAP(**kwargs_old)


def soap_create(soap, atoms):
    x = soap.create(atoms)
    if hasattr(x, "toarray"):
        x = x.toarray()
    return np.asarray(x, dtype=np.float64)


def soap_features(atoms):
    atoms = atoms.copy()
    atoms.wrap()
    soap = make_soap(sorted(set(atoms.get_chemical_symbols())), 6., 8, 6, .5, True, 'inner')
    vector = l2_normalize(soap_create(soap, atoms).reshape(-1)).astype(np.float32)
    return {f"SOAP_inner|f{j}": v for j, v in enumerate(vector)}


def calculate(atoms, family):
    atoms = atoms.copy()
    atoms.wrap()
    if family == 'soap':
        return soap_features(atoms)
    if family != 'vboo':
        raise ValueError(f"Unknown alloy descriptor {family}")
    faces = periodic_voronoi(atoms)
    raw = compute_voronoi(atoms, faces)
    vocab = Path(__file__).resolve().parents[1] / 'config' / 'voronoi_signatures.json'
    selected = set(json.loads(vocab.read_text()))
    selected.update(signature_name(sig) for sig in DEFAULT_SIGNATURES)
    # The archive uses a single database-wide vocabulary for all four histograms.
    out = {k: v for k, v in raw.items() if '|frac|' not in k}
    for group in ('', 'center_Al|', 'center_Cu|', 'center_Zr|'):
        prefix = 'Motif_voronoi|full_structure|' + group + 'frac|'
        for sig in sorted(selected):
            out[prefix + sig] = raw.get(prefix + sig, 0.)
        out[prefix + 'OTHER'] = sum(value for key, value in raw.items()
                                    if key.startswith(prefix) and key[len(prefix):] not in selected)
        if not np.isclose(sum(v for k, v in out.items() if k.startswith(prefix)), 1.0):
            raise ValueError(f"Invalid motif histogram for {group}")
    return {**out, **boo_features(atoms, faces)}
