"""Verify reported experiment results in paper/mot_cross_modal_icl.tex against saved experiment outputs.

Runs with the Python 3 standard library alone (no third-party packages required).
Also checks SHA-256 hashes of the 10 six-speed MoT checkpoints in experiments/weights/weights.zip.
"""
from pathlib import Path
from statistics import mean
import csv
import hashlib
import json
import re
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TEX_PATH = HERE / "mot_cross_modal_icl.tex"
FORECASTS_CSV = ROOT / "experiments/training/reference/forecasts.csv"
REPLAY_CSV = ROOT / "experiments/interventions/replay/metrics.csv"
EFFECTS_CSV = ROOT / "experiments/interventions/results/replicate_effects.csv"
COMP_CSV = ROOT / "experiments/interventions/results/composition.csv"
STAGES_CSV = ROOT / "experiments/interventions/results/stages.csv"
LAGS_CSV = ROOT / "experiments/interventions/results/lags.csv"
AUDIT_JSON = ROOT / "experiments/interventions/results/audit.json"
WEIGHTS_ZIP = ROOT / "experiments/weights/weights.zip"

SEEDS = (11, 29, 41, 67, 83)


def read_csv(path: Path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def check_forecasts(tex: str) -> None:
    rows = read_csv(FORECASTS_CSV)

    def seed_mses(a: int, b: int, motion: str = "cycle", schedule: str = "late", model: str = ""):
        mdl = model or ("mot" if a > 0 else "B")
        hits = [
            r for r in rows
            if r["motion"] == motion
            and r["split"] == "test"
            and r["pretrain"] == schedule
            and r["model"] == mdl
            and (int(r["A"]), int(r["B"])) == (a, b)
        ]
        assert sorted(int(r["seed"]) for r in hits) == list(SEEDS), (a, b, motion, schedule, mdl)
        return [float(r["mse"]) for r in sorted(hits, key=lambda x: int(x["seed"]))]

    # Figure 3: 4 bar-chart rows
    bars = re.findall(r"/(\d+)/(\d+)/(0\.\d+)/", tex)
    assert len(bars) == 4, f"Expected 4 bar rows in Figure 3, found {len(bars)}"
    for start_a, start_b, label in bars:
        a, b = 16 - int(start_a), 16 - int(start_b)
        val = mean(seed_mses(a, b))
        assert f"{val:.5f}" == label, (a, b, val, label)
    print("PASS  Figure 3   4 history-comparison bars verified")

    # Relative reduction (6, 2) -> (7, 2)
    assert all(x < y for x, y in zip(seed_mses(7, 2), seed_mses(6, 2)))
    red = 1.0 - mean(seed_mses(7, 2)) / mean(seed_mses(6, 2))
    assert f"{100 * red:.0f}" + r"\%" in tex
    print(f"PASS  Section 2  (6,2)->(7,2) MSE reduction = {red:.2%}")

    # Figure 4: 24 curve coordinates (12 equal-length + 12 full-A)
    pts = re.findall(r"\((\d+),(0\.\d{8})\)", tex)
    assert len(pts) == 24, f"Expected 24 points in Figure 4, found {len(pts)}"
    for idx, (x_str, y_str) in enumerate(pts):
        b = int(x_str) + 2
        a = b if idx < 12 else 16
        val = mean(seed_mses(a, b))
        assert abs(val - float(y_str)) < 5.01e-9, (a, b, val, y_str)
    print("PASS  Figure 4   24 sample-savings curve points verified")

    # Appendix B Table 2 baselines & controls
    checks = [
        ("MoT", "Mixed", "Six speeds", [(2, 2), (6, 2)]),
        ("MoT", "Mixed", "Six speeds", [(7, 2), (7, 7)]),
        ("MoT", "Mixed", "Six speeds", [(16, 2), (16, 16)]),
        ("MoT", "Full", "Six speeds", [(16, 2), (16, 16)]),
        ("B alone", "Mixed", "Six speeds", [(0, 2), (0, 7)]),
        ("B alone", "Full", "Six speeds", [(0, 2), (0, 7)]),
        ("MoT", "Mixed", "Constant speed", [(2, 2), (16, 2)]),
    ]
    table = re.sub(r"\\mathbf\{([^}]+)\}", r"\1", tex)
    for name, schedule, motion, pairs in checks:
        kind = "cycle" if motion == "Six speeds" else "uniform"
        scheme = "late" if schedule == "Mixed" else "full"
        frames = " / ".join(f"$({a},{b})$" if a else f"$b={b}$" for a, b in pairs)
        scores = " / ".join(f"${mean(seed_mses(a, b, kind, scheme)):.5f}$" for a, b in pairs)
        line = " & ".join([name, schedule, motion, frames, scores])
        assert line in table, f"Missing Table 2 row: {line}"
    print("PASS  Table 2    14 forecast and control MSEs verified")


def check_interventions(tex: str) -> None:
    metrics = read_csv(REPLAY_CSV)
    effects = read_csv(EFFECTS_CSV)
    comp = [r for r in read_csv(COMP_CSV) if r["schedule"] == "late"]
    stages = [r for r in read_csv(STAGES_CSV) if r["schedule"] == "late"]
    lags = [r for r in read_csv(LAGS_CSV) if r["schedule"] == "late"]

    assert len(metrics) == 4 * len(SEEDS)
    max_gap = max(float(r["max_replay_gap"]) for r in metrics)
    assert max_gap < 2e-6, max_gap

    clean_tex = tex.replace("\\textbf{", "").replace("}", "")
    for case in ("remapA", "motion", "flipB"):
        sub = [r for r in metrics if r["case"] == case]
        ref = [r for r in effects if r["case"] == case and r["schedule"] == "late"]
        assert len(sub) == len(ref) == len(SEEDS)
        old_mse = mean(float(r["original_forecast_mse"]) for r in sub)
        new_mse = mean(float(r["MSE"]) for r in sub)
        ref_mse = mean(float(r["MSE"]) for r in ref)
        assert abs(new_mse - ref_mse) < 1e-6
        assert f"{old_mse:.5f} & {new_mse:.5f}" in clean_tex, (
            case, old_mse, new_mse
        )
        if case in ("remapA", "motion"):
            shift = mean(float(r["forecast_change"]) for r in sub)
            assert f"{shift:.5f}" in clean_tex, (case, shift)
    print("PASS  Table 1    3 KV-cache intervention rows & forecast shifts verified")

    assert sorted(int(r["seed"]) for r in comp) == list(SEEDS)
    direct = mean(float(r["unmodified"]) for r in comp)
    assert f"MSE ${direct:.5f}$." in tex.split(r"\label{app:exp}")[1]
    for stage, label, score in [
        ("head_outputs", "Attention head outputs", None),
        ("before_ffn", "Before the FFN", "before_ffn"),
        ("after_ffn", "After the FFN, before final normalization", "after_ffn"),
        ("forecast", "Final 3D forecast", "final"),
    ]:
        group = [r for r in stages if r["stage"] == stage]
        assert sorted(int(r["seed"]) for r in group) == list(SEEDS)
        ratio = mean(float(r["remapA"]) for r in group) / mean(float(r["motion"]) for r in group)
        mse = "---" if score is None else f"${mean(float(r[score]) for r in comp):.5f}$"
        line = f"{label} & ${100 * ratio:.2f}\\%$ & {mse}"
        assert line in tex, f"Missing Table 3 row: {line}"
    print("PASS  Table 3    4 sensitivity ratios and all composition MSEs verified")

    for frame, expected_pct in ((9, "92\\%"), (10, "89\\%")):
        mass = mean(float(r["mean_mass"]) for r in lags if int(r["frame"]) == frame)
        assert f"{100 * mass:.0f}\\%" == expected_pct and expected_pct in tex
    print("PASS  Section 3  Attention weights on frames 9 and 10 verified")


def check_weights() -> None:
    audit = json.loads(AUDIT_JSON.read_text())
    assert len(audit["sha256"]) == 10
    with zipfile.ZipFile(WEIGHTS_ZIP) as zf:
        for run_name, expected_hash in audit["sha256"].items():
            blob = zf.read(f"runs/{run_name}/model.pt")
            assert hashlib.sha256(blob).hexdigest() == expected_hash, run_name
    print("PASS  Checkpoints 10 six-speed MoT checkpoint hashes verified")


def main() -> None:
    tex = TEX_PATH.read_text()
    check_forecasts(tex)
    check_interventions(tex)
    check_weights()
    print("ALL PAPER & CHECKPOINT VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
