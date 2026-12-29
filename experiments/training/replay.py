"""Counterfactual replay of A's complete per-time KV entries, no training.
Run from this folder using the CPU PyTorch build. Same held-out trajectories and checkpoints.
"""

import json, time, torch, numpy as np
from pathlib import Path
from torch import nn
from torch.nn import functional as F
from model import MoT, timing
from task import T
from task import sample, generators, SEEDS, RADIUS, masks
import csv

OUT = Path("output")


def data():
    x, theta, step, p, s = sample("cycle", 2048, generators(61031), "test", True)
    # Draw a fresh value specifically for t mod 6 == 3; work backwards from the
    # SAME theta_15. This gives a valid uniform initial angle on the circle.
    new = 0.3 + 1.2 * torch.rand(
        2048, generator=torch.Generator().manual_seed(791384), dtype=torch.float64
    )
    offset = new - step[:, 3]
    # Only t=9 changes in the observed 7-frame suffix; next point moves as well.
    t = theta.clone()
    t[:, :4] -= 2 * offset[:, None]
    t[:, 4:10] -= offset[:, None]
    t[:, 16] += offset
    steps = step.clone()
    steps[:, 3] = new
    assert torch.allclose(t.diff(), steps[:, torch.arange(16) % 6])

    def obs(z, sign):
        a = p[:, None, :] + sign[:, None, :] * (z - z[:, 15:16])[:, :, None]
        r = 1 + RADIUS * a.cos()
        return (
            torch.stack(
                [r * z.cos()[:, :, None], r * z.sin()[:, :, None], RADIUS * a.sin()], -1
            )
            .float()
            .contiguous()
        )

    changed = obs(t, s)
    assert torch.equal(changed[:, 10:16], x[:, 10:16])
    flip = s.clone()
    flip[:, 1] *= -1
    other = obs(theta, flip)
    assert torch.equal(x[:, :, 0], other[:, :, 0]) and torch.equal(other[:, 15], x[:, 15])
    assert torch.equal(obs(theta, s), x)
    return x, changed, other


class Replay(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model

    def tokenize(self, x, j):
        h = self.m.embed[j](x)
        q, k, v = (
            self.m.qkv[j](self.m.n1[j](h))
            .view(x.shape[0], T, 3, 4, 16)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        return h, self.m.rope(q), torch.stack((self.m.rope(k), v), dim=0)

    def record(self, xa):
        return self.tokenize(xa, 0)[2]

    def read(self, ac, xb, mask):
        h, q, bc = self.tokenize(xb, 1)
        kv = torch.stack([ac, bc], 4).flatten(3, 4)
        z = F.scaled_dot_product_attention(
            q[:, :, -1:, :], kv[0], kv[1], attn_mask=mask[-1:, :]
        )
        h = h[:, -1] + self.m.proj[1](z.reshape(xb.shape[0], 64))
        h = h + self.m.ff[1](self.m.n2[1](h))
        return xb[:, -1] + self.m.head[1](self.m.norm[1](h))


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=True)
    assert not torch.version.cuda
    old, new, flip = data()
    visible, mask, _ = masks(7, 2)
    m = MoT().eval()
    replay = Replay(m).eval()

    def compile_fn(f):
        return torch.compile(f, fullgraph=True, dynamic=False)

    forward = compile_fn(m)
    record = compile_fn(replay.record)
    read = compile_fn(replay.read)
    names = ["original", "replace_A9", "reverse_B"]
    results = []
    times = {k: [] for k in ["forward", "record", "read"]}

    def timed(k, f, *args):
        t = time.perf_counter()
        res = f(*args)
        times[k].append(time.perf_counter() - t)
        return res

    raw = {n + "_truth": u[:, 16, 1].numpy() for n, u in zip(names, [old, new, flip])}
    original = np.load("output/cycle.npz")
    assert np.array_equal(original["cycle"], old.numpy())
    prompts = [(z[:, :T] * visible).contiguous() for z in [old, new, flip]]
    for scheme in ["late", "full"]:
        for seed in SEEDS:
            d = Path("runs") / f"cycle-{scheme}-mot-{seed}"
            m.load_state_dict(torch.load(d / "model.pt", map_location="cpu", weights_only=True))
            predictions = [[] for _ in names]
            checks = []
            for x, y, b in zip(*(z.split(512) for z in prompts)):
                cache = timed("record", record, x[:, :, 0].contiguous())
                donor = timed("record", record, y[:, :, 0].contiguous())
                assert torch.equal(cache[:, :, :, 10:], donor[:, :, :, 10:])
                # Both halves of the entry and all four heads travel together.
                patched = cache.clone()
                patched[:, :, :, 9] = donor[:, :, :, 9]
                assert torch.equal(patched, donor)
                for i, (prompt, memory) in enumerate([(x, cache), (y, patched), (b, cache)]):
                    pred = timed("read", read, memory, prompt[:, :, 1].contiguous(), mask)
                    direct = timed("forward", forward, prompt, mask)[:, -1, 1]
                    checks.append((pred - direct).abs().max().item())
                    predictions[i].append(pred)
            assert max(checks) < 2e-5
            for label, parts in zip(names, predictions):
                yp = torch.cat(parts)
                if label == "original":
                    assert (
                        np.max(np.abs(yp.numpy() - original[f"cycle_{scheme}_{seed}_mot_7_2"]))
                        < 2e-5
                    )

                def mse(u):
                    return (yp.double() - u[:, 16, 1].double()).square().mean().item()

                row = dict(
                    pretrain=scheme,
                    seed=seed,
                    condition=label,
                    vs_original=mse(old),
                    vs_changed_motion=mse(new),
                    vs_changed_B=mse(flip),
                    max_replay_gap=max(checks),
                )
                results.append(row)
                raw[f"{scheme}_{seed}_{label}"] = yp.numpy()
            print("done", scheme, seed, max(checks), flush=True)
    with (OUT / "interventions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    np.savez_compressed(OUT / "replay.npz", **raw)
    (OUT / "timing.json").write_text(json.dumps({k: timing(v) for k, v in times.items()}))
    for scheme in ["late", "full"]:
        for name in names:
            rs = [v for v in results if v["pretrain"] == scheme and v["condition"] == name]
            print(
                scheme,
                name,
                [
                    float(np.mean([v[k] for v in rs]))
                    for k in ["vs_original", "vs_changed_motion", "vs_changed_B"]
                ],
            )
    print("OK")


if __name__ == "__main__":
    main()
