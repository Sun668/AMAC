"""Recursive update of per-class scores and frozen reference loaders."""

from shared import *
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


class Fusion(nn.Module):
    def __init__(self, name, hidden, channels, labels, strength, power=0.0):
        super().__init__()
        if name not in C["architectures"]:
            raise ValueError("未知模型")
        self.name = name
        self.register_buffer(
            "strength", torch.tensor(float(strength), dtype=torch.float64)
        )
        self.register_buffer("power", torch.tensor(float(power), dtype=torch.float64))
        self.channels = channels
        self.cell = nn.GRUCell(channels * labels, hidden)
        self.head = nn.Linear(hidden, labels)

    def step(self, p, channel, state=None):
        # One channel's full distribution. Absent channels get zero blocks.
        mode = F.one_hot(channel, self.channels).to(p.dtype)
        x = (mode.unsqueeze(-1) * p.sqrt().unsqueeze(1)).flatten(1)
        prev, n = (None, 0) if state is None else state
        if self.name == "GRU" or not n:
            h = self.cell(x, prev)
        else:
            current = self.cell(x)
            if self.name == "Pool":
                h = (prev * n + current) / (n + 1)
            else:
                # Index 1 is the update gate already present in the GRU.
                gate = lambda w: w.chunk(3, dim=0)[1]
                a = F.linear(x, gate(self.cell.weight_ih), gate(self.cell.bias_ih))
                b = F.linear(prev, gate(self.cell.weight_hh), gate(self.cell.bias_hh))
                rate = 1 / (1 + n * torch.exp(self.strength * torch.tanh((a + b) / 2)))
                h = prev + rate * (current - prev)
        z = self.head(h)
        if self.name not in C["pairs"]:
            z = z * ((n + 1) ** self.power)
        return z, (h, n + 1)

    def forward(self, q, order):
        state = None
        rows = torch.arange(len(q))
        logits = []
        for ch in order.unbind(-1):
            z, state = self.step(q[rows, ch], ch, state)
            logits.append(z)
        return torch.stack(logits, 1)


def features(q):
    p = torch.as_tensor(q[..., :K], dtype=torch.float64)
    aux = torch.as_tensor(q[..., K : K + EXTRA], dtype=torch.float64).log1p()
    u = p.clamp(min=1e-12).log()
    logits = u - (1 - p).clamp(min=1e-12).log()
    peaks = p.topk(2, dim=-1).values
    gap = peaks[..., 0:1] - peaks[..., 1:2]
    entropy = -(p * u).sum(-1, keepdim=True)
    return torch.cat(
        [
            p.sqrt(),
            (u - u.mean(-1, keepdim=True)).clamp(-12, 12),
            logits.clamp(-12, 12),
            gap,
            entropy,
            aux,
        ],
        -1,
    )


def masks():
    return torch.tensor(
        [[float(j in s) for j in range(M)] for s in SUB], dtype=torch.float64
    )


def representation(q):
    return torch.as_tensor(
        q[:, P["channel"], K + EXTRA : K + EXTRA + P["reading"]], dtype=torch.float64
    ).contiguous()


class Residual(nn.Module):
    """Single local evidence encoder with frozen features and an analytic readout."""

    def __init__(self, name, h, data):
        super().__init__()
        self.name = name
        self.h = h
        for k, v in data.items():
            self.register_buffer(k, v.detach().clone())

    def local(self, q):
        # Single-observation map, zero incoming hidden vector.
        root = torch.as_tensor(q[..., :K], dtype=torch.float64).sqrt()
        a = (
            torch.einsum("nmi,rmi->nmr", root, self.encoder.reshape(-1, M, K))
            + self.offset
        )
        r, z, n = a.chunk(3, dim=-1)
        ar, az, an = self.recurrent.chunk(3, dim=-1)
        hidden = (1 - (z + az).sigmoid()) * (n + (r + ar).sigmoid() * an).tanh()
        return F.linear(hidden, self.readout, self.origin)

    def standard(self, q):
        x = ((features(q) - self.mu) / self.std).clamp(-self.clip, self.clip)
        v = ((representation(q) - self.center) / self.scale).clamp(
            -self.clip, self.clip
        )
        return x, v

    def pieces(self, q):
        x, v = self.standard(q)
        corrected = torch.einsum("nmi,mik->nmk", x, self.beta) + self.bias
        corrected[:, int(self.text_channel)] += v @ self.context
        s = masks()
        norm = s.sum(-1, keepdim=True).sqrt()
        return (s @ self.local(q)) / norm, (s @ corrected) / norm

    def encode(self, q):
        _, b, values = pack(self, q, (self.mid, self.unit))
        a = (
            torch.stack(
                [u @ self.map_c[ch, : u.shape[1]] for ch, u in enumerate(values)], 1
            )
            + self.map_b
        )
        return b, a

    def evolve(self, base, obs, gain):
        order = torch.as_tensor(PERM)[None].expand(len(base), -1, -1)
        return stream_core(
            base,
            obs,
            order,
            self.historical,
            self.arrivals,
            self.output,
            gain,
            self.settings[1],
        ).softmax(-1)

    def forward(self, q):
        if hasattr(self, "map_c") and self.strength_c[0] != 0:
            return self.evolve(*self.encode(q), self.strength_c[0])
        base, r = self.pieces(q)
        return ((base + self.settings[0] * r) * self.settings[1]).softmax(-1)[:, INDEX]


def stream_core(b, embed, order, U, V, R, gain, inv):
    # b,e are N x channel x logit/hidden. order is N x path x time
    rows = torch.arange(len(b))[:, None]
    out = []
    s = torch.zeros_like(b[:, 0:1])
    for t, ch in enumerate(order.unbind(-1)):
        a = embed[rows, ch]
        if t:
            old = s / np.sqrt(t)
            a = a + ((old - old.mean(-1, keepdim=True)) @ U + np.log1p(t) * V)
        s = s + b[rows, ch] + gain * (a.tanh() @ R)
        out.append(s * (inv / np.sqrt(t + 1)))
    return torch.stack(out, -2)


def pack(net, q, stats=None):
    mu = net.mu.new_zeros(M, DIM)
    unit = mu.new_ones(mu.shape)
    sizes = torch.tensor(
        [P["reading"] if ch == P["channel"] else 2 * P["widths"][ch] for ch in range(M)]
    )
    x, _ = net.standard(q)
    base, r = net.pieces(q)
    b = (base + net.settings[0] * r)[:, :M].contiguous()
    a = []
    for ch, d in enumerate(sizes.tolist()):
        v = torch.as_tensor(q[:, ch, K + EXTRA : K + EXTRA + d])
        if stats is None:
            mu[ch, :d] = v.mean(0)
            unit[ch, :d] = v.std(0, unbiased=False).clamp_min(P["epsilon"])
        else:
            mu[ch, :d] = stats[0][ch, :d]
            unit[ch, :d] = stats[1][ch, :d]
        aux = x[:, ch] / np.sqrt(x.shape[-1])
        raw = ((v - mu[ch, :d]) / unit[ch, :d]).clamp(-net.clip, net.clip) / np.sqrt(d)
        a.append(torch.cat([aux, raw], 1))
    return (mu, unit, sizes), b, a


@torch.no_grad()
def posteriors(q, model):
    if isinstance(model, Residual):

        def batch(a):
            return model(a).numpy()

        return np.concatenate(
            [batch(a) for a in np.array_split(q, max(1, len(q) // 1024))]
        )
    a = torch.as_tensor(q[..., :K], dtype=torch.float64)
    seq = [
        model(a, torch.tensor(order).expand(len(q), -1)).softmax(-1) for order in PERM
    ]
    prob = torch.stack(seq, 1).numpy()
    assert np.isfinite(prob).all() and np.allclose(prob.sum(-1), 1)
    return prob


def gap(v):
    top = np.partition(v, -2, axis=-1)
    return top[..., -1] - top[..., -2]


def confidence(v, mode):
    return gap(v) if mode == "gap" else v.max(-1)


def update(v, prior, t, policy, end=False):
    top = v.argmax(-1)
    known = prior >= 0
    old = np.take_along_axis(v, prior.clip(min=0)[..., None], axis=-1)[..., 0]
    keep = known & (old == v.max(-1))
    ask = (~known) & (not end) & (t < C["deadline"])
    wait = ask & (
        confidence(v, policy["mode"])
        < policy["gates"][min(t - 1, len(policy["gates"]) - 1)]
    )
    return np.where(keep | wait, prior, top)


def decide(p, policy):
    last = np.full(p.shape[:-2], -2)
    states = []
    for t in range(p.shape[-2]):
        last = update(p[..., t, :], last, t + 1, policy)
        states.append(last)
    return np.stack(states, -1)
