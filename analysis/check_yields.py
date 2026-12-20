"""Recompute observed counts from the separate Source Data archive."""
import argparse
from zipfile import ZipFile

import numpy as np
import pandas as pd


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(archive):
    with ZipFile(archive) as z:
        def read(name):
            with z.open(name + ".csv") as f:
                return pd.read_csv(f)

        v = read("Volume_pairs")
        group = ["system", "model"]
        require(len(v) == 400 and not v.duplicated(group + ["attempt_id"]).any(),
                "Missing or repeated paired attempts")
        for field in ["latent", "initial_coords", "langevin_noise", "sigma"]:
            a = v[field + "_sha256_A"]
            require(a.str.fullmatch("[0-9a-f]{64}", na=False).all() and
                    a.equals(v[field + "_sha256_B"]), f"Unmatched {field} records")
        require(v.max_abs_cell_diff_A.eq(0).all(), "Different final cells")
        quartile = "mismatch_quartile"
        keys = group + ["attempt_id"]
        expected_keys = pd.MultiIndex.from_product(
            [["NT4", "NT8"], ["S1", "S2"], range(1, 101)], names=keys
        )
        require(v.set_index(keys).index.sort_values().equals(expected_keys),
                "Expected 100 paired attempts per model")
        volumes = v[["predicted_A3", "target_A3"]]
        require(np.isfinite(volumes).all().all() and volumes.gt(0).all().all(),
                "Cell volumes must be positive and finite")
        require(np.isfinite(v[["q_A", "q_B", "energy_A", "energy_B"]]).all().all(),
                "Missing or non-finite order or energy values")
        mismatch = 100 * (v.predicted_A3 / v.target_A3 - 1).abs()
        np.testing.assert_allclose(mismatch, v.mismatch_pct, atol=1e-10, rtol=1e-10)
        rebuilt = mismatch.groupby([v.system, v.model]).transform(
            lambda values: pd.qcut(values, 4, labels=False) + 1
        )
        labels = "Q" + rebuilt.astype(str)
        require(labels.eq(v[quartile]).all(), "Inconsistent within-model mismatch quartiles")
        v[quartile] = labels
        require(v.groupby(group + [quartile]).size().eq(25).all(), "Unexpected quartile sizes")
        for screen, cutoff in [("primary", 0.30), ("strict", 0.20)]:
            for arm in "AB":
                expected = v["q_" + arm].lt(cutoff) & v["energy_" + arm].le(0)
                require(v[screen + "_" + arm].eq(expected).all(), f"Check {screen} flags for {arm}")
            counts = v.groupby(group)[[screen + "_A", screen + "_B"]].sum()
            counts["B-A"] = counts.iloc[:, 1] - counts.iloc[:, 0]
            print(screen, counts, sep="\n")
        table = v.groupby(quartile)[["primary_A", "primary_B"]].sum()
        table.columns = ["A", "B"]
        table["net"] = table.B - table.A
        fig = read("Figure_3c").set_index("quartile")
        np.testing.assert_array_equal(table.to_numpy(), fig.loc[table.index, table.columns].to_numpy())
        print("Within-model quartiles, pooled counts", table, sep="\n")
        for name, fields, flag in [
            ("Binary_oxides", ["system", "reference", "model"], "primary"),
            ("Development_niobates", group, "primary"),
            ("Common_cell_niobates", group, "primary"),
            ("Metallic_glass", [], "qualified"),
        ]:
            d = read(name)
            keys = fields + ["condition"]
            require(not d.duplicated(keys + ["attempt_id"]).any(), f"Repeated attempt in {name}")
            require(d[flag].isin([0, 1]).all(), f"Invalid flags in {name}")
            print(name, d.groupby(keys)[flag].agg(["sum", "size"]), sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", help="Path to the unmodified Source Data ZIP")
    check(parser.parse_args().archive)
