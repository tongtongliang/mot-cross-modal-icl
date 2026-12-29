"""Rebuild the paper plots and all numeric series for the interactive figures."""

import json
import sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from check import indexed

out = Path("figures")
out.mkdir(exist_ok=True)
base = Path("output" if "--new" in sys.argv else "reference")
log = indexed(base, "forecasts.csv", "motion split pretrain seed model A B".split())
kv = indexed(base, "interventions.csv", "pretrain seed condition".split())
seeds = ["11", "29", "41", "67", "83"]


def group(kind, regime, a, b, split="test"):
    return [
        float(log[kind, split, regime, s, "mot" if a else "B", str(a), str(b)]["mse"])
        for s in seeds
    ]


def result(kind, regime, a, b, split="test"):
    return float(np.mean(group(kind, regime, a, b, split)))


def matrix(regime):
    return [
        [
            float(np.mean([float(kv[regime, s, c][v]) for s in seeds]))
            for v in ["vs_original", "vs_changed_motion", "vs_changed_B"]
        ]
        for c in ["original", "replace_A9", "reverse_B"]
    ]


L = [2, 3, 4, 5, 6, 7, 8, 10, 12, 13, 14, 16]
S = [2, 3, 4, 6, 8, 10, 12, 14, 16]
series = {"length": L, "controlLengths": S}
for regime in ["late", "full"]:

    def seq(a, b):
        return [result("cycle", regime, a(k), b(k)) for k in L]

    series[regime] = {
        "A": seq(lambda k: k, lambda k: 2),
        "B": seq(lambda k: 16, lambda k: k),
        "solo": seq(lambda k: 0, lambda k: k),
        "paired": seq(lambda k: k, lambda k: k),
        "matrix": matrix(regime),
        "seeds": [group("cycle", regime, k, 2) for k in [6, 7, 16]],
        "controls": {
            kind: [result(kind, regime, k, 2) for k in S] for kind in ["uniform", "variable"]
        },
        "in_domain": [result("variable", regime, k, 2, "in_domain") for k in S],
    }
(out / "scores.json").write_text(json.dumps(series, indent=2))
blue = "#154fd3"
red = "#be481f"
gray = "#566574"
green = "#00846b"
ink = "#15243c"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#c8d0da",
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": gray,
        "ytick.color": gray,
        "pdf.fonttype": 42,
    }
)
fig, axs = plt.subplots(1, 2, figsize=(9.15, 2.86))
for i, ax in enumerate(axs):
    ax.set_title(
        ["B sees two frames", "A sees sixteen frames"][i],
        loc="left",
        fontsize=11,
        pad=9,
        fontweight="bold",
    )
    ax.set_xlabel(["Frames available to A", "Frames available to B"][i])
    ax.set_ylim(-0.001, 0.052)
    ax.set_xlim(1.6, 16.35)
    ax.set_xticks([2, 4, 6, 7, 8, 10, 12, 14, 16])
    ax.set_yticks([0, 0.01, 0.02, 0.03, 0.04, 0.05])
    ax.tick_params(length=0, labelsize=9, pad=5)
    ax.grid(axis="y", color="#e1e4ec", lw=0.7)
    ax.axvspan(6, 7, color="#dce7fe", lw=0, zorder=0)
    ax.plot(
        L, series["late"]["AB"[i]], "o-", c=blue, ms=4.6, lw=2.1, label="MoT, mixed lengths"
    )
    ax.plot(
        L,
        series["late"]["solo"] if i else [series["late"]["solo"][0]] * len(L),
        "--",
        c=red,
        lw=1.7,
        label="Independent B, mixed lengths",
    )
    if i:
        ax.plot(
            L,
            series["full"]["solo"],
            "s:",
            mfc="none",
            c=green,
            ms=5.4,
            lw=1.6,
            label="Independent B, full histories",
        )
axs[0].set_ylabel("B next-frame MSE")
fig.legend(
    *axs[1].get_legend_handles_labels(),
    ncol=3,
    loc="upper center",
    frameon=False,
    fontsize=9.2,
    bbox_to_anchor=(0.53, 1.02)
)
fig.subplots_adjust(left=0.084, right=0.984, top=0.75, bottom=0.21, wspace=0.20)
fig.savefig(out / "history.pdf")
fig.savefig(out / "history.png", dpi=190)
plt.close(fig)
# A paired-seed plot prevents the mean from hiding a sign reversal.
fig, axs = plt.subplots(1, 2, figsize=(8.8, 2.58))
for i, (ax, reg) in enumerate(zip(axs, ["late", "full"])):
    vals = np.array(series[reg]["seeds"])[:2]
    ax.set_title(
        ["Mixed lengths", "Full histories only"][i], loc="left", fontsize=11, fontweight="bold"
    )
    ax.grid(axis="y", color="#e1e4ec", lw=0.7)
    ax.tick_params(length=0, pad=5, labelsize=9)
    ax.set_ylim(-0.004, 0.145)
    ax.set_xlim(-0.22, 1.22)
    ax.set_xticks([0, 1], ["A sees 6", "A sees 7"])
    ax.plot([0, 1], vals, "o-", ms=4, lw=1.1, c="#9eb0c7", alpha=0.88)
    ax.plot([0, 1], vals.mean(1), "o-", c=blue if not i else red, lw=2.5, ms=5)
axs[0].set_ylabel("B next-frame MSE")
fig.subplots_adjust(left=0.089, right=0.98, bottom=0.16, top=0.84, wspace=0.23)
fig.savefig(out / "seeds.pdf")
plt.close(fig)
