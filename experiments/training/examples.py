"""Export the six held-out examples used by the website, in display order."""

import json
from pathlib import Path
import numpy as np
from replay import data
from task import generators, sample


def main():
    figures = Path("figures")
    scores = json.loads((figures / "scores.json").read_text())
    x, y, b = data()
    _, th, _, p, d = sample("cycle", 2048, generators(61031), "test", True)
    pred = np.load("reference/replay.npz")
    examples = []
    for i in [8, 2, 7, 0, 3, 9]:
        examples.append(
            dict(
                i=i,
                t=(th[i, 9:17] - th[i, 15]).tolist(),
                origin=th[i, 15].item(),
                phase=p[i].tolist(),
                direction=d[i].tolist(),
                xyz=[v[i, 9:].tolist() for v in (x, y, b)],
                preds=[
                    pred["late_11_" + k][i].tolist()
                    for k in ["original", "replace_A9", "reverse_B"]
                ],
            )
        )
    (figures / "data.js").write_text(
        "const study=" + json.dumps(scores) + ",examples=" + json.dumps(examples) + ";"
    )


if __name__ == "__main__":
    main()
