"""Compare leave-one-run-out energy errors with and without connectivity."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from descriptors.connectivity import LINKS


def predict(features, y, groups):
    """Fit the imputer, scaling and ridge coefficients inside each training fold."""
    if pd.isna(groups).any() or len(np.unique(groups)) < 2 or not np.isfinite(y).all():
        raise ValueError("Expected complete targets and at least two folds")
    pred = np.full(len(y), np.nan)
    for group in np.unique(groups):
        test = groups == group
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              Ridge(alpha=20, solver="cholesky"))
        model.fit(features[~test], y[~test])
        pred[test] = model.predict(features[test])
    return pred


def evaluate(archive):
    scores = []
    with ZipFile(archive) as z:
        for system in ("NT4", "NT8"):
            with z.open(system + "_connectivity.csv") as table:
                d = pd.read_csv(table, float_precision="round_trip")
            if d.duplicated(["run", "attempt_id"]).any() or not d.system.eq(system).all():
                raise ValueError(f"Check structure identifiers in {system}")
            species = ("Er", "Nb", "Tm", "Yb") if system == "NT4" else ("Lu", "Nb", "Sc", "Yb")
            local = (["volume_A3_atom", "pressure_GPa", "q"] +
                     [c for c in d if c.startswith("PDM_")] +
                     [f"{el}_CN_mean" for el in species] + ["Nb_CN6_fraction"] +
                     [f"{el}_O_mean" for el in species] +
                     ["Nb_O_center_CV", "O_Nb_O_std", "O_Nb_O_mean"])
            if len(local) != 30:
                raise ValueError(f"Expected 30 baseline features for {system}")
            for cutoff in (0.30, 0.20):
                data = d[d.converged.eq(1) & d.q.lt(cutoff)]
                y = data.energy.to_numpy(float)
                groups = data.run.to_numpy()
                if data.run.nunique() != 9:
                    raise ValueError(f"Expected nine runs for {system}")
                errors = pd.DataFrame({
                    name: np.abs(predict(data[cols].to_numpy(float), y, groups) - y)
                    for name, cols in (("local", local), ("local_links", local + LINKS))
                })
                mae = errors.groupby(groups).mean()
                mae["n"] = errors.groupby(groups).size()
                # Pool individual absolute errors, weighting each structure equally.
                mae.loc["pooled"] = [*errors.mean(), len(errors)]
                mae["n"] = mae["n"].astype(int)
                mae["gain"] = mae.local - mae.local_links
                scores.append(mae.rename_axis("held_out_group").reset_index().assign(
                    system=system, q_cutoff=cutoff))
    return pd.concat(scores, ignore_index=True)[
        ["system", "q_cutoff", "held_out_group", "n", "local", "local_links", "gain"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Source Data ZIP")
    parser.add_argument("-o", "--output", type=Path, help="New CSV file for per-run and pooled MAEs")
    args = parser.parse_args()
    results = evaluate(args.archive)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(args.output, mode="x", index=False)
    print(results[results.held_out_group.eq("pooled")].to_string(index=False))
