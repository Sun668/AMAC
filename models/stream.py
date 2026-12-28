"""Single utterance, one new observation at a time, NumPy with the normal CDF for GELU."""

from pathlib import Path
import numpy as np


def advance(w, state, p, ch):
    k = w["origin"].shape[0]
    end = k + len(w["std"][ch]) - 3 * k - 2
    aux = np.log1p(p[..., k:end])
    vector = p[..., end:]
    p = p[..., :k]
    root = np.sqrt(p)

    def mm(x, y):
        return np.einsum("...a,ab->...b", x, y, optimize=False)

    a = mm(root, w["encoder"][:, ch * k : (ch + 1) * k].T) + w["offset"]
    if "recurrent" in w:
        # Legacy amac-access-20261228 checkpoints use a zero-state GRU cell.
        r, z, n = np.split(a, 3, axis=-1)
        ar, az, an = np.split(w["recurrent"], 3, axis=-1)
        sig = lambda v: 1.0 / (1.0 + np.exp(-v))
        hidden = (1 - sig(z + az)) * np.tanh(n + sig(r + ar) * an)
    else:
        from scipy.special import ndtr

        hidden = a * ndtr(a)
    base = mm(hidden, w["readout"].T) + w["origin"]
    u = np.log(np.maximum(p, 1e-12))
    odds = u - np.log(np.maximum(1 - p, 1e-12))
    peak = np.sort(p, axis=-1)
    x = np.concatenate(
        (
            root,
            np.clip(u - u.mean(-1, keepdims=True), -12, 12),
            np.clip(odds, -12, 12),
            peak[..., -1:] - peak[..., -2:-1],
            -(p * u).sum(axis=-1, keepdims=True),
            aux,
        ),
        axis=-1,
    )
    clip = w["clip"]
    x = np.clip((x - w["mu"][ch]) / w["std"][ch], -clip, clip)
    extra = mm(x, w["beta"][ch]) + w["bias"][ch]
    width = int(w["widths"][ch])
    vector = vector[..., :width]
    if ch == int(w["text_channel"]):
        extra += mm(
            np.clip((vector - w["center"]) / w["scale"], -clip, clip), w["context"]
        )
    raw = np.clip((vector - w["mid"][ch, :width]) / w["unit"][ch, :width], -clip, clip)
    obs = np.concatenate([x / np.sqrt(x.shape[-1]), raw / np.sqrt(width)], -1)
    a = mm(obs, w["map_c"][ch, : obs.shape[-1]]) + w["map_b"][ch]
    score, count = (0.0, 0) if state is None else state
    if count:
        old = score / np.sqrt(count)
        a += (
            mm(old - old.mean(-1, keepdims=True), w["historical"])
            + np.log1p(count) * w["arrivals"]
        )
    amplitude, power = w["settings"]
    score = (
        score
        + (base + amplitude * extra)
        + w["strength_c"][0] * mm(np.tanh(a), w["output"])
    )
    count += 1
    z = power * score / np.sqrt(count)
    e = np.exp(z - z.max(-1, keepdims=True))
    return (score, count), e / e.sum(-1, keepdims=True)


class AMAC:
    def __init__(self, path):
        with np.load(Path(path), allow_pickle=False) as data:
            self.w = {k: data[k] for k in data.files}
        self.labels = tuple(self.w["labels"].tolist())
        self.channels = tuple(self.w["channels"].tolist())
        self.reset()

    def reset(self):
        self.state = None
        self.reported = None
        self.n = 0

    def observe_logits(self, channel, logits, metadata, features=None):
        a = (
            np.asarray(logits, dtype=float)
            / self.w["temperature"][self.channels.index(channel)]
        )
        a = np.exp(a - a.max(-1, keepdims=True))
        return self.observe(channel, a / a.sum(-1, keepdims=True), metadata, features)

    def observe(self, channel, probs, metadata, features=None):
        p = np.asarray(probs, dtype=float)
        if (
            p.ndim not in (1, 2)
            or p.shape[-1] != len(self.labels)
            or not np.isfinite(p).all()
            or np.any(p < 0)
            or not np.allclose(p.sum(-1), 1)
        ):
            raise ValueError("请传入一个或一批有效的类别概率")
        if self.state is not None and self.state[0].shape[:-1] != p.shape[:-1]:
            raise ValueError("需要先重置状态再切换样本维度")
        extra = np.asarray(metadata, dtype=float)
        n_extra = len(self.w["std"][0]) - 3 * len(self.labels) - 2
        if (
            extra.shape != p.shape[:-1] + (n_extra,)
            or (extra < 0).any()
            or not np.isfinite(extra).all()
        ):
            raise ValueError("传感器质量信息的维度或取值不正确")
        width = int(self.w["widths"][self.channels.index(channel)])
        vector = np.asarray(features, dtype=float)
        if (
            vector.ndim < 1
            or vector.shape[:-1] != p.shape[:-1]
            or vector.shape[-1] not in (width, self.w["mid"].shape[1])
            or not np.isfinite(vector).all()
        ):
            raise ValueError("本通道感知特征的维度或数值不正确")
        vector = vector[..., :width]
        p = np.concatenate((p, extra, vector), -1)
        self.state, a = advance(self.w, self.state, p, self.channels.index(channel))
        self.n += 1
        top = np.sort(a, axis=-1)
        margin = top[..., -1] - top[..., -2]
        ready = (
            np.ones_like(margin, dtype=bool)
            if self.n >= int(self.w["deadline"])
            else top[..., -1] >= self.w["gates"][self.n - 1]
        )
        # The threshold controls only the first report. Keep the old class on ties.
        best = a.argmax(-1)
        if self.reported is None:
            self.reported = np.full_like(best, -1)
        old = self.reported
        previous_score = np.take_along_axis(a, np.maximum(old, 0)[..., None], axis=-1)[
            ..., 0
        ]
        keep = (old >= 0) & (previous_score == top[..., -1])
        self.reported = np.where(keep | ((old < 0) & ~ready), old, best)
        return dict(
            reported=self.reported.copy(),
            scores=a,
            candidate=a.argmax(-1),
            step=self.n,
            margin=margin,
            ready_for_first_commit=ready,
        )
