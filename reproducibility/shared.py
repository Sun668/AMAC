"""Shared protocol, loaders and scoring. No corpus, class or modality identities."""

import os

for v in (
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[v] = "1"
import sys, time, hashlib, json, shutil, resource, itertools, signal, platform, subprocess
from pathlib import Path
import numpy as np
from scipy.special import softmax


from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent


def read(p):
    return json.loads(Path(p).read_bytes())


def write(p, x):
    with Path(p).open("x") as f:
        json.dump(x, f, ensure_ascii=False, indent=2, allow_nan=False)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def invariant(flag, reason):
    if not flag:
        raise ValueError(reason)


def guard():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


import argparse

parser = argparse.ArgumentParser(description="Grouped AMAC training and evaluation")
parser.add_argument("protocol", type=Path, help="JSON protocol under configs/")
parser.add_argument("data", type=Path, help="Local feature bundle (NPZ)")
parser.add_argument("out", type=Path, help="New directory for local results")
parser.add_argument(
    "--weights", type=Path, help="Replay published checkpoints instead of fitting"
)
args = parser.parse_args()
C = read(BASE / "configs/training.json")
S = read(args.protocol)
S["path"] = args.data.resolve()
K = len(S["labels"])
M = len(S["channels"])
SEEDS = C["seeds"]
FOLDS = S["folds"]
PERM = np.array([[S["channels"].index(k) for k in order] for order in S["orders"]], int)
invariant(
    sorted(map(tuple, PERM)) == list(itertools.permutations(range(M)))
    and K >= 2
    and M >= C["deadline"] >= 3,
    "类别、顺序或提交期限无效",
)
SUB = [s for size in range(1, M + 1) for s in itertools.combinations(range(M), size)]
INDEX = np.array(
    [[SUB.index(tuple(sorted(p[: i + 1]))) for i in range(M)] for p in PERM]
)
EXTRA = len(C["sensor"]["mask"]["full"])
P = C["projection"]
DIM = P["width"]


def data():
    with np.load(S["path"], allow_pickle=False) as a:
        d = SimpleNamespace(**{k: a[v] for k, v in S["columns"].items()})
    d.block = d.group
    n = len(d.id)
    assert n == S["usable"] == len(np.unique(d.id))
    assert d.label.shape == d.group.shape == (n,)
    assert d.evidence.shape == (n, M, K + EXTRA + DIM) and np.isfinite(d.evidence).all()
    assert np.issubdtype(d.label.dtype, np.integer) and set(d.label) == set(range(K))
    assert (d.evidence[:, :, K : K + EXTRA] >= 0).all()
    d.evidence = d.evidence.astype(np.float64, copy=False)
    return d


def split(d, i):
    g = FOLDS[i]["groups"]
    ix = [np.flatnonzero(np.isin(d.block, g[k])) for k in ("train", "cal", "test")]
    assert np.array_equal(np.sort(np.concatenate(ix)), np.arange(len(d.id)))
    for x, y in itertools.combinations(ix, 2):
        assert len(x) and len(y) and not set(d.group[x]) & set(d.group[y])
    return ix


def inputs(x, tau):
    y = x.copy()
    y[..., :K] = softmax(x[..., :K] / tau[None, :, None], axis=-1)
    return y


def controls(q, fixed):
    w = q[:, PERM, :K]
    mean = w.cumsum(2) / np.arange(1, M + 1)[None, None, :, None]
    x = mean.argmax(-1)
    held = np.full_like(x, -2)
    for t in range(M):
        old = held[..., t - 1] if t else np.full(x.shape[:2], -2)
        emit = (mean[:, :, t].max(-1) >= fixed) | ((t + 1 >= C["deadline"]) & (old < 0))
        held[:, :, t] = np.where(emit, x[:, :, t], old)
    return {"latest": w.argmax(-1), "mean": x, "fixed": held}
