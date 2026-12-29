"""Verify the archived weights, paired errors, and the numbers in README.md."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def rows(name, schedule="late", **conditions):
    with (OUT / (name + ".csv")).open(newline="") as f:
        return [r for r in csv.DictReader(f) if r["schedule"] == schedule
                and all(r[k] == str(v) for k, v in conditions.items())]


def avg(table, col):
    assert len(table) == len({r['seed'] for r in table}) == 5
    return mean(float(r[col]) for r in table)


def report(label, table, *cols):
    print(f"{label:<25}", " ".join(f"{k}={avg(table,k):.8f}" for k in cols))


def main():
    audit = json.loads((OUT / "audit.json").read_text())
    details = json.loads((OUT / "confirm.json").read_text())
    assert len(audit["sha256"]) == 10
    with zipfile.ZipFile(ROOT.parent / "weights/weights.zip") as archive:
        for name, digest in audit["sha256"].items():
            b = archive.read(f"runs/{name}/model.pt")
            assert hashlib.sha256(b).hexdigest() == digest
    err = max(value for d in audit["checks"].values() for value in d.values())
    print("Maximum absolute replay difference", err)
    assert err < 4e-5
    with np.load(OUT / "confirm_errors.npz") as errors:
        assert set(errors.files) == set(audit["sha256"])
        for schedule in ("late", "full"):
            for r in rows("replicate", schedule):
                seed = r["seed"]
                raw = errors[f"cycle-{schedule}-mot-{seed}"]
                assert raw.shape == (8, details["trials"])
                scores = [float(r[k]) for k in ("natural", "recombined", "reversed", "additive")]
                for case in details["error_order"][4:]:
                    scores.append(float(rows("replicate_effects", schedule, seed=seed, case=case)[0]["MSE"]))
                np.testing.assert_allclose(raw.mean(axis=1, dtype=np.float64), scores, atol=1e-7)
                assert float(rows("cache_checks", schedule, seed=seed)[0]["max_replay_delta"]) < 2e-5
                c = rows("composition", schedule, seed=seed)[0]
                np.testing.assert_allclose([float(c[k]) for k in ("unmodified", "final")],
                                           [scores[0], scores[3]], atol=1e-6)
                if schedule == "late":
                    heads = rows("routing", seed=seed)
                    assert {"A9", "A10", "B14"} == {h["top"] for h in heads}
                    assert r["Aheads"] == "".join(h["head"] for h in heads if h["source"] == "A")
                    assert r["Aheads"] == rows("swaps", seed=seed)[0]["motion_heads"]
                    assert scores[1] < min(scores[2], scores[3])
    for case in ("base", "remapA", "pair", "motion", "move10", "flipB", "both",
                 "A_map_average", "A_turn_average", "B_direction_average"):
        report(case, rows("replicate_effects", case=case), "MSE", "position_MSE", "forecast_change")
    for schedule in ("late", "full"):
        report(schedule, rows("replicate", schedule), "natural", "recombined", "reversed")
        report(schedule, rows("composition", schedule), "before_ffn", "after_ffn", "final")
    for frame in (9, 10):
        report(f"A{frame}", rows("lags", frame=frame), "mean_mass", "near", "far")
    for stage in ("head_outputs", "before_ffn", "after_ffn", "forecast"):
        table = rows("stages", stage=stage)
        print(stage, "remap / motion", f"{avg(table,'remapA')/avg(table,'motion'):.3%}")


if __name__ == "__main__":
    main()
