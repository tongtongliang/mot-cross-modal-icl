"""Two views of the same circle trajectory. Different maps on each trajectory."""

import math, torch

T = 16
RADIUS = 0.30
TWOPI = 2 * math.pi
SEEDS = [11, 29, 41, 67, 83]
LENGTHS = (2, 3, 4, 6, 8, 16)
PLANS = [(T, k) for k in LENGTHS] + [(k, k) for k in LENGTHS if k < T]


def generators(s):
    return [torch.Generator().manual_seed(s + i) for i in (0, 100000, 200000)]


def _cycle(n, gens):

    step = 0.3 + 1.2 * torch.rand((n, 6), generator=gens[0], dtype=torch.float64)
    initial = TWOPI * torch.rand((n, 1), generator=gens[0], dtype=torch.float64)
    delta = step[:, torch.arange(T) % 6]
    theta = initial + torch.cat((torch.zeros_like(initial), delta.cumsum(dim=1)), dim=1)
    return theta, step


def sample(kind, n, gens, split="train", details=False):
    p = torch.rand((n, 4), generator=gens[1], dtype=torch.float64)
    phase = TWOPI * p[:, :2]
    sign = 2 * (p[:, 2:] > 0.5).long() - 1
    if kind == "cycle":
        theta, pars = _cycle(n, gens)
    else:
        u = torch.rand((n, 3), generator=gens[0], dtype=torch.float64)
        residue = (
            (2 + (2 * u[:, 2]).floor()) if split == "train" else {"val": 1, "test": 0}[split]
        )
        w = TWOPI * ((4 * u[:, 1]).floor() * 4 + residue + (4 * u[:, 1]).frac()) / 16
        if kind == "variable":
            # Draw two vectors independently and uniformly from disks given w.
            c = torch.rand((n, 4), generator=gens[2], dtype=torch.float64)
            r1 = 0.60 * w.div(2).sin() * c[:, 0].sqrt()
            r2 = 0.34 * w.div(2).sin() * c[:, 2].sqrt()
            b1, b2 = TWOPI * c[:, 1], TWOPI * c[:, 3]
            pars = torch.stack(
                [w, r1 * b1.cos(), r1 * b1.sin(), r2 * b2.cos(), r2 * b2.sin()], dim=-1
            )
            hist = [TWOPI * u[:, 0] - (T - 1) * w]
            for _ in range(T):
                z = hist[-1]
                hist.append(z + w + r1 * (z - b1).cos() + r2 * (2 * z - b2).cos())
            theta = torch.stack(hist, dim=1)
        else:
            assert kind == "uniform"
            travel = w[:, None] * torch.arange(1 - T, 2, dtype=torch.float64)
            theta = TWOPI * u[:, 0:1] + travel
            pars = w[:, None]
    travel = theta - theta[:, T - 1 : T]
    alpha = phase[:, None, :] + sign[:, None, :] * travel[:, :, None]
    rho = 1 + RADIUS * alpha.cos()
    x = (
        torch.stack(
            [
                rho * theta.cos()[:, :, None],
                rho * theta.sin()[:, :, None],
                RADIUS * alpha.sin(),
            ],
            -1,
        )
        .float()
        .contiguous()
    )
    return (x, theta, pars, phase, sign) if details else x


def masks(a, b, j=None):
    t = torch.arange(T)
    keep = t[:, None] >= T - torch.tensor([a, b])
    valid = t[:, None] > T - torch.tensor([a, b])
    weight = valid.float() / valid.sum(0)
    if j is None:
        ids = t.repeat_interleave(2)
        v = keep.flatten()
        weight = weight / 2
    else:
        keep = keep[:, j].contiguous()
        v = keep
        weight = weight[:, j].contiguous()
        ids = t
    causal = ids[:, None] >= ids[None, :]
    # Hidden queries have only a dummy self edge, never used for loss.
    attn = (causal & v[None, :] & v[:, None]) | torch.eye(len(v), dtype=torch.bool)
    assert not attn[v][:, ~v].any() and (weight.sum() - 1).abs() < 1e-6
    return keep.unsqueeze(-1).contiguous(), attn.contiguous(), weight.contiguous()
