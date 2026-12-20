"""Select features by low-energy ranking and correlation pruning."""
from __future__ import annotations
import os, re, glob, json, argparse
from collections import Counter
import numpy as np
import pandas as pd


def ensure_dir(d):
    if d:
        os.makedirs(d, exist_ok=True)


def canonical_id(s: str) -> str:
    s = str(s).strip()
    s = os.path.basename(s)
    s = re.sub(r"^structures\d+_", "", s)
    for suf in [".vasp.cif", ".vasp", ".cif", ".poscar", ".contcar", ".xyz", ".extxyz"]:
        if s.lower().endswith(suf):
            s = s[: -len(suf)]
            break
    return s.strip()


def read_names(path):
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def load_energy_map(energy_dir, energy_glob, id_col, energy_col, dup_policy="min"):
    files = sorted(glob.glob(os.path.join(energy_dir, energy_glob)))
    if not files:
        raise RuntimeError(f"No energy CSVs: {os.path.join(energy_dir, energy_glob)}")
    emap = {}
    for p in files:
        df = pd.read_csv(p)
        ic = id_col if id_col in df.columns else df.columns[0]
        if energy_col not in df.columns:
            raise RuntimeError(f"Energy column {energy_col} not in {p}")
        df[energy_col] = pd.to_numeric(df[energy_col], errors="coerce")
        df = df.dropna(subset=[energy_col])
        for _, r in df.iterrows():
            key = canonical_id(str(r[ic]))
            e = float(r[energy_col])
            if key in emap and dup_policy == "min":
                emap[key] = min(emap[key], e)
            elif key in emap and dup_policy == "error":
                raise RuntimeError(f"Duplicate id: {key}")
            else:
                emap[key] = e
    return emap


def spearman_corr(x, y):
    if len(x) < 3:
        return 0.0
    rx = pd.Series(x).rank(method="average").to_numpy(dtype=float)
    ry = pd.Series(y).rank(method="average").to_numpy(dtype=float)
    rx = rx - rx.mean(); ry = ry - ry.mean()
    den = np.sqrt((rx * rx).sum()) * np.sqrt((ry * ry).sum())
    if den <= 1e-12:
        return 0.0
    return float((rx * ry).sum() / den)


def corr_abs(a, b):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    a = a - a.mean(); b = b - b.mean()
    den = np.sqrt((a*a).sum()) * np.sqrt((b*b).sum())
    if den <= 1e-12:
        return 0.0
    return float(abs((a*b).sum() / den))


def zscore_params(X, eps=1e-12):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd_safe = np.where(sd > eps, sd, 1.0)
    return mu, sd_safe


def feature_source(name: str) -> str:
    if "::" in name:
        return name.split("::", 1)[0]
    if "|" in name:
        return name.split("|", 1)[0]
    return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--descriptor_dir", required=True, help="Folder with features_all.npy/tags/names")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--energy_dir", default="energy_csv")
    ap.add_argument("--energy_glob", default="updated_all_structures_summary_batch_*.csv")
    ap.add_argument("--id_col", default="material_id")
    ap.add_argument("--energy_col", default="Energy")
    ap.add_argument("--lowE_topk", type=int, default=317)
    ap.add_argument("--target_dim", type=int, default=150)
    ap.add_argument("--sparsity_thr", type=float, default=0.05)
    ap.add_argument("--nz_eps", type=float, default=1e-12)
    ap.add_argument("--var_eps", type=float, default=1e-14)
    ap.add_argument("--corr_thr", type=float, default=0.95)
    ap.add_argument("--fit_scaler_on", choices=["all", "lowE"], default="all")
    ap.add_argument("--write_selected_csv", action="store_true", help="Also write selected_features_raw_global.csv with tag plus raw selected features")
    args = ap.parse_args()

    ensure_dir(args.outdir)
    X = np.load(os.path.join(args.descriptor_dir, "features_all.npy")).astype(float)
    tags = read_names(os.path.join(args.descriptor_dir, "features_all_tags.txt"))
    names = read_names(os.path.join(args.descriptor_dir, "feature_names_all.txt"))
    if X.shape[0] != len(tags) or X.shape[1] != len(names):
        raise RuntimeError(f"Shape mismatch: X={X.shape}, tags={len(tags)}, names={len(names)}")

    emap = load_energy_map(args.energy_dir, args.energy_glob, args.id_col, args.energy_col)
    keep_rows, energies, raw_tags, can_tags = [], [], [], []
    missing = []
    for i, t in enumerate(tags):
        can = canonical_id(t)
        if can not in emap:
            missing.append((t, can))
            continue
        keep_rows.append(i); energies.append(emap[can]); raw_tags.append(t); can_tags.append(can)
    if len(keep_rows) < 20:
        with open(os.path.join(args.outdir, "ENERGY_MATCH_DIAG.txt"), "w", encoding="utf-8") as f:
            f.write(f"matched={len(keep_rows)} / total={len(tags)}\n")
            for a, b in missing[:200]:
                f.write(f"missing: {a} -> {b}\n")
            f.write("\nenergy examples:\n")
            for k in list(emap.keys())[:200]:
                f.write(k + "\n")
        raise RuntimeError("Too few matched energies. See ENERGY_MATCH_DIAG.txt")

    X_m = np.nan_to_num(X[np.array(keep_rows)], nan=0.0, posinf=0.0, neginf=0.0)
    E = np.asarray(energies, dtype=float)
    order = np.argsort(E)
    low_idx = order[:min(args.lowE_topk, len(order))]
    X_low = X_m[low_idx]
    E_low = E[low_idx]

    nzr = (np.abs(X_low) > args.nz_eps).mean(axis=0)
    var = X_low.var(axis=0)
    candidate = np.where((nzr >= args.sparsity_thr) & (var > args.var_eps))[0]
    if candidate.size == 0:
        raise RuntimeError("No candidate features after sparsity/variance filters.")

    scores = np.zeros(candidate.size, dtype=float)
    for jj, c in enumerate(candidate):
        scores[jj] = abs(spearman_corr(X_low[:, c], E_low))
    order_c = np.argsort(-scores)

    picked = []
    for idx in order_c:
        c = int(candidate[idx])
        v = X_low[:, c]
        if any(corr_abs(v, X_low[:, pc]) >= args.corr_thr for pc in picked):
            continue
        picked.append(c)
        if len(picked) >= args.target_dim:
            break
    if len(picked) < args.target_dim:
        for idx in order_c:
            c = int(candidate[idx])
            if c not in picked:
                picked.append(c)
            if len(picked) >= args.target_dim:
                break
    picked = np.asarray(picked[:args.target_dim], dtype=np.int32)

    if len(picked) < args.target_dim:
        print(f"WARNING: selected only {len(picked)} features; candidate count was {candidate.size}")

    X_sel = X_m[:, picked]
    scaler_base = X_m if args.fit_scaler_on == "all" else X_low
    mu, sd = zscore_params(scaler_base[:, picked])
    X_sel_z = (X_sel - mu) / sd
    X_low_sel_z = (X_low[:, picked] - mu) / sd

    selected_names = [names[int(c)] for c in picked]
    source_counts = Counter(feature_source(n) for n in selected_names)

    np.save(os.path.join(args.outdir, "indices_selected_global.npy"), picked)
    with open(os.path.join(args.outdir, "indices_selected_global.txt"), "w", encoding="utf-8") as f:
        for c in picked:
            f.write(str(int(c)) + "\n")
    with open(os.path.join(args.outdir, "feature_names_selected_global.txt"), "w", encoding="utf-8") as f:
        for n in selected_names:
            f.write(n + "\n")
    np.save(os.path.join(args.outdir, "X_selected_raw_global.npy"), X_sel.astype(np.float32))
    np.save(os.path.join(args.outdir, "X_selected_zscore_global.npy"), X_sel_z.astype(np.float32))
    np.save(os.path.join(args.outdir, "X_selected_lowE_zscore_global.npy"), X_low_sel_z.astype(np.float32))
    np.savez(os.path.join(args.outdir, "zscore_scaler_selected.npz"), mean=mu.astype(np.float64), std=sd.astype(np.float64), indices=picked)

    with open(os.path.join(args.outdir, "tags_matched_raw_global.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(raw_tags) + "\n")
    pd.DataFrame({"tag_raw": raw_tags, "tag_canonical": can_tags, "Energy": E}).to_csv(os.path.join(args.outdir, "energies_matched_global.csv"), index=False)

    rows = []
    for c, fname in zip(picked, selected_names):
        sp = spearman_corr(X_low[:, int(c)], E_low)
        rows.append({
            "global_col": int(c),
            "feature_name": fname,
            "source": feature_source(fname),
            "spearman_r_energy_lowE": float(sp),
            "abs_spearman": abs(float(sp)),
            "nonzero_ratio_lowE": float(nzr[int(c)]),
            "var_lowE": float(var[int(c)]),
        })
    pd.DataFrame(rows).to_csv(os.path.join(args.outdir, "selected_features_global.csv"), index=False)
    with open(os.path.join(args.outdir, "selected_source_counts.json"), "w", encoding="utf-8") as f:
        json.dump(dict(source_counts), f, indent=2)

    if args.write_selected_csv:
        pd.DataFrame(X_sel, columns=selected_names).assign(tag_raw=raw_tags, tag_canonical=can_tags).loc[:, ["tag_raw", "tag_canonical"] + selected_names].to_csv(
            os.path.join(args.outdir, "selected_features_raw_global.csv"), index=False
        )

    with open(os.path.join(args.outdir, "selection_report.json"), "w", encoding="utf-8") as f:
        json.dump({
            "descriptor_dir": os.path.abspath(args.descriptor_dir),
            "matched_structures": int(X_m.shape[0]),
            "N_lowE": int(X_low.shape[0]),
            "feature_dim_raw": int(X.shape[1]),
            "candidate_dim_after_filters": int(candidate.size),
            "selected_dim": int(len(picked)),
            "target_dim": int(args.target_dim),
            "sparsity_thr": float(args.sparsity_thr),
            "corr_thr": float(args.corr_thr),
            "fit_scaler_on": args.fit_scaler_on,
            "selected_source_counts": dict(source_counts),
            "normalization_note": "Use raw selected features for ApolloX if ApolloX performs its own train-split standardization; z-scored files are diagnostics unless deliberately used consistently."
        }, f, indent=2)
    print(f"Done select global {len(picked)} from {args.descriptor_dir} -> {args.outdir}")
    print("Selected source counts:", dict(source_counts))


if __name__ == "__main__":
    main()
