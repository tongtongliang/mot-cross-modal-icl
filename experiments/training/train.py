"""Fit one branch or one MoT. See README for the complete grid."""

import torch, math, time, json, sys, numpy as np
from pathlib import Path
from task import T, PLANS, sample, generators, masks
from model import MoT, Single, timing
import random


def folder(kind, scheme, arch, seed):
    return Path("runs") / f"{kind}-{scheme}-{arch}-{seed}"


def fit(kind, scheme, arch, seed, bs=512, bench=False):
    torch.manual_seed(seed)
    gens = generators(seed + 1000)
    rng = random.Random(seed + 3000)
    d = folder(kind, scheme, arch, seed)
    if not bench:
        d.mkdir(parents=True, exist_ok=True)
    j = {"mot": None, "A": 0, "B": 1}[arch]
    val = sample(kind, 512, generators(9107), "val")
    m = MoT() if j is None else Single(j)
    net = torch.compile(m, fullgraph=True, dynamic=False)
    opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=1e-4, foreach=True)
    count = sum(p.numel() for p in m.parameters())
    assert count == (101126 if j is None else 50563)
    mode = PLANS if scheme == "late" else [(16, 16)]
    views = {key: masks(*key, j) for key in mode}

    def loss(x, key):
        visible, mask, weight = views[key]
        if j is not None:
            x = x[:, :, j]
        y = net((x[:, :T] * visible).contiguous(), mask)
        return ((y - x[:, 1:]).square().mean(dim=(0, -1)) * weight).sum()

    steps = 9 if bench else 3000
    times = []
    hist = []
    best = 1e10
    vt = []
    cycle = []
    for i in range(1, steps + 1):
        t = time.perf_counter()
        if not cycle:
            cycle = mode.copy()
            rng.shuffle(cycle)
        x = sample(kind, bs, gens)
        opt.param_groups[0]["lr"] = (
            0.0015 * min(i / 70, 1.0) * (0.54 + 0.46 * math.cos(math.pi * i / steps))
        )
        opt.zero_grad(set_to_none=True)
        err = loss(x, cycle.pop())
        err.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        times.append(time.perf_counter() - t)
        if not bench and i % 300 == 0:
            with torch.no_grad():
                t = time.perf_counter()
                es = [loss(val, key).item() for key in mode]
                ve = float(np.mean(es))
                vt.append(time.perf_counter() - t)
                if ve < best:
                    best = ve
                    bi = i
                    torch.save(m.state_dict(), d / "model.pt")
                hist.append([i, err.item(), ve, es])
                print(i, err.item(), ve, flush=True)
    stats = dict(
        family=kind,
        scheme=scheme,
        seed=seed,
        branch=arch,
        params=count,
        batch=bs,
        steps=steps,
        **timing(times),
    )
    stats.update(tokens_s=bs * T * (2 if j is None else 1) * 1000 / stats["p50_ms"])
    if not bench:
        stats.update(
            best=best,
            best_step=bi,
            curve=hist,
            val_first_s=vt[0],
            val_ms=float(np.median(vt[1:]) * 1000),
        )
        (d / "train.json").write_text(json.dumps(stats))
    print(json.dumps({k: v for k, v in stats.items() if k != "curve"}))


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("motion", choices=("cycle", "uniform", "variable"))
    cli.add_argument("pretrain", choices=("full", "late"))
    cli.add_argument("model", choices=("mot", "A", "B"))
    cli.add_argument("seed", type=int)
    cli.add_argument("--bench-batch", type=int)
    a = cli.parse_args()
    if (
        not a.bench_batch
        and (folder(a.motion, a.pretrain, a.model, a.seed) / "train.json").exists()
    ):
        raise SystemExit("This run already exists. Move it to a separate directory to retrain.")
    fit(a.motion, a.pretrain, a.model, a.seed, a.bench_batch or 512, bool(a.bench_batch))
