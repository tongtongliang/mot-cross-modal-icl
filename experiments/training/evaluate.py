"""Score the frozen models at every published test length."""

import csv
import json
import time
from pathlib import Path

import torch
import numpy as np

from model import Single, MoT, timing
from task import generators, sample, masks, T, SEEDS

OUT = Path("output")


def test_lengths(kind, split, independent):
    """Yield distinct (A, B) suffix lengths. A=0 means the B-only branch."""
    counts = (
        [2, 3, 4, 5, 6, 7, 8, 10, 12, 13, 14, 16] if kind == "cycle" else [2, 3, 4, 6, 8, 16]
    )
    sweep = counts if kind == "cycle" else [2, 3, 4, 6, 8, 10, 12, 14, 16]
    if split == "in_domain":
        counts = [2]
    if independent:
        return [(0, k) for k in counts]
    return sorted(
        set([(k, 2) for k in sweep] + [(16, k) for k in counts] + [(k, k) for k in counts])
    )


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    diagnostics = []
    original = {}
    for branch in ["B", "mot"]:
        single = branch == "B"
        m = (Single(1) if single else MoT()).eval()
        net = torch.compile(m, fullgraph=True, dynamic=False)
        times = []
        for kind in ["cycle", "variable", "uniform"]:
            for split in (["test"] if kind == "cycle" else ["test", "in_domain"]):
                iid = split == "in_domain"
                x = sample(
                    kind, 2048, generators(81011 if iid else 61031), "train" if iid else "test"
                )
                inputs = x[:, :T, 1] if single else x[:, :T]
                target = x[:, T, 1].double()
                if kind == "cycle":
                    original["cycle"] = x.numpy()
                for regime in ["full", "late"]:
                    for seed in SEEDS:
                        run = Path("runs") / f"{kind}-{regime}-{branch}-{seed}"
                        m.load_state_dict(
                            torch.load(run / "model.pt", map_location="cpu", weights_only=True)
                        )
                        for a, b in test_lengths(kind, split, single):
                            visible, mask, _ = masks(a or 16, b, 1 if single else None)
                            observed = (inputs * visible).contiguous()
                            outputs = []
                            for chunk in observed.split(512):
                                t = time.perf_counter()
                                y = net(chunk, mask)
                                times.append(time.perf_counter() - t)
                                outputs.append(y[:, -1] if single else y[:, -1, 1])
                            pred = torch.cat(outputs)
                            if b == 2 and a in (0, 6, 7, 16):
                                alt = net((observed[:512] + 5 * (~visible)).contiguous(), mask)
                                assert torch.equal(
                                    pred[:512], alt[:, -1] if single else alt[:, -1, 1]
                                )
                            mse = (pred.double() - target).square().mean().item()
                            assert np.isfinite(mse)
                            rows.append([kind, split, regime, seed, branch, a, b, mse])
                            if kind == "cycle" and a == 7 and b == 2:
                                original[f"cycle_{regime}_{seed}_mot_7_2"] = pred.numpy()
                print(branch, kind, split, len(rows), flush=True)
        diagnostics.append(dict(model=branch, **timing(times)))
    assert len(rows) == 1130
    with (OUT / "forecasts.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["motion", "split", "pretrain", "seed", "model", "A", "B", "mse"])
        w.writerows(sorted(rows))
    np.savez_compressed(OUT / "cycle.npz", **original)
    (OUT / "inference.json").write_text(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
