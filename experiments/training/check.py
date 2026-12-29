"""Validate saved scores, recompute the counterfactual matrix and check seed pairing."""

import csv, sys
from pathlib import Path
import numpy as np


def indexed(path, name, keys):
    with (path / name).open() as f:
        rows = list(csv.DictReader(f))
    table = {tuple(r[k] for k in keys): r for r in rows}
    if len(table) != len(rows):
        raise ValueError("duplicate rows")
    return table


def verify(path):
    fkeys = "motion split pretrain seed model A B".split()
    ckeys = "pretrain seed condition".split()
    scores = indexed(path, "forecasts.csv", fkeys)
    replay = indexed(path, "interventions.csv", ckeys)
    assert len(scores) == 1130 and len(replay) == 30
    seeds = ["11", "29", "41", "67", "83"]
    names = ["original", "replace_A9", "reverse_B"]
    cols = ["vs_original", "vs_changed_motion", "vs_changed_B"]
    with np.load(path / "replay.npz") as raw:
        for (regime, seed, name), row in replay.items():
            y = raw[f"{regime}_{seed}_{name}"].astype("float64")
            assert y.shape == (2048, 3)
            for target, col in zip(names, cols):
                err = np.mean((y - raw[f"{target}_truth"]) ** 2)
                assert abs(err - float(row[col])) < 1e-11
            assert float(row["max_replay_gap"]) < 2e-5
            if name == "original":
                direct = scores["cycle", "test", regime, seed, "mot", "7", "2"]
                assert abs(float(direct["mse"]) - float(row["vs_original"])) < 1e-6
    for regime in ["late", "full"]:

        def group(a, b):
            return np.array(
                [
                    float(
                        scores["cycle", "test", regime, s, "mot" if a else "B", str(a), str(b)][
                            "mse"
                        ]
                    )
                    for s in seeds
                ]
            )

        print(regime, "mean MSE with two B frames")
        for a in [0, 2, 6, 7, 16]:
            print("B only" if a == 0 else f"A={a}", group(a, 2).mean())
        print("Seeds improving at seven frames", int(sum(group(6, 2) > group(7, 2))))
        print("Rows: original, donor A9, reversed B. Columns: corresponding targets.")
        print(
            np.array(
                [
                    [np.mean([float(replay[regime, s, n][k]) for s in seeds]) for k in cols]
                    for n in names
                ]
            )
        )
    if path != Path("reference"):
        for label, table, keys, fields in [
            ("forecasts.csv", scores, fkeys, ["mse"]),
            ("interventions.csv", replay, ckeys, cols),
        ]:
            ref = indexed(Path("reference"), label, keys)
            assert ref.keys() == table.keys()
            gap = max(abs(float(ref[i][k]) - float(table[i][k])) for i in ref for k in fields)
            print(label, "max difference vs reference", gap)
            if "--strict" in sys.argv:
                assert gap < 1e-6
    print("Checked all 1,130 forecasts and 30 cache runs.")


if __name__ == "__main__":
    verify(Path("output" if "--new" in sys.argv else "reference"))
