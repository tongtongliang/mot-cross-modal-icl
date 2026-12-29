"""Circle forecasting. All tensors on CPU."""

import resource
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

assert torch.get_default_device().type == "cpu"
from task import T


def branch(make):
    return nn.ModuleList([make() for _ in range(2)])


class MoT(nn.Module):
    """One input per time and modality. Explicit mask for interventions."""

    def __init__(self):
        super().__init__()
        self.embed = branch(lambda: nn.Linear(3, 64))
        self.n1 = branch(lambda: nn.LayerNorm(64))
        self.qkv = branch(lambda: nn.Linear(64, 192))
        self.proj = branch(lambda: nn.Linear(64, 64))
        self.n2 = branch(lambda: nn.LayerNorm(64))
        self.ff = branch(
            lambda: nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, 64))
        )
        self.norm = branch(lambda: nn.LayerNorm(64))
        self.head = branch(lambda: nn.Linear(64, 3))
        for h in self.head:
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)
        angle = torch.arange(T)[:, None] * (10000 ** (-torch.arange(0, 16, 2) / 16))
        self.register_buffer("c", angle.cos())
        self.register_buffer("s", angle.sin())

    def rope(self, x):
        a, b = x[..., ::2], x[..., 1::2]
        return torch.stack((a * self.c - b * self.s, a * self.s + b * self.c), -1).flatten(-2)

    def forward(self, x, mask):
        bs = x.shape[0]
        hs = []
        qs = []
        ks = []
        vs = []
        for j in range(2):
            h = self.embed[j](x[:, :, j])
            hs.append(h)
            q, k, v = (
                self.qkv[j](self.n1[j](h))
                .view(bs, T, 3, 4, 16)
                .permute(2, 0, 3, 1, 4)
                .unbind(0)
            )
            qs.append(self.rope(q))
            ks.append(self.rope(k))
            vs.append(v)

        def stack(v):
            return torch.stack(v, 3).reshape(bs, 4, 2 * T, 16)

        z = F.scaled_dot_product_attention(stack(qs), stack(ks), stack(vs), attn_mask=mask)
        z = z.reshape(bs, 4, T, 2, 16).permute(0, 2, 3, 1, 4).reshape(bs, T, 2, 64)
        ys = []
        for j in range(2):
            h = hs[j] + self.proj[j](z[:, :, j])
            h = h + self.ff[j](self.n2[j](h))
            ys.append(x[:, :, j] + self.head[j](self.norm[j](h)))
        return torch.stack(ys, 2)


def timing(times):
    med, p90 = np.percentile(times[3:], [50, 90])
    return dict(
        cold_s=times[0],
        p50_ms=med * 1000,
        p90_ms=p90 * 1000,
        peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )


"""One stand-alone, one-modality Transformer. No train-time dependencies across views."""


class Single(nn.Module):
    def __init__(self, j):
        super().__init__()
        base = MoT()
        for name in ("embed", "n1", "qkv", "proj", "n2", "ff", "norm", "head"):
            setattr(self, name, getattr(base, name)[j])
        self.register_buffer("c", base.c)
        self.register_buffer("s", base.s)

    rope = MoT.rope

    def forward(self, x, mask):
        h = self.embed(x)
        q, k, v = (
            self.qkv(self.n1(h)).view(x.shape[0], T, 3, 4, 16).permute(2, 0, 3, 1, 4).unbind(0)
        )
        z = F.scaled_dot_product_attention(self.rope(q), self.rope(k), v, attn_mask=mask)
        h = h + self.proj(z.transpose(1, 2).reshape(x.shape[0], T, 64))
        return x + self.head(self.norm(h + self.ff(self.n2(h))))
