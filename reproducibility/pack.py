"""Join local supervision to label-free evidence by ID without reordering evidence."""

import argparse, json
from pathlib import Path
import numpy as np


def pack(protocol, features, annotations, output):
    cfg = json.loads(protocol.read_bytes())

    def idx(v):
        return cfg["labels"].index(v)

    with np.load(features, allow_pickle=False) as d:
        ids, z = d["ids"], d["z"]
    if (
        ids.ndim != 1
        or len(np.unique(ids)) != len(ids)
        or len(ids) != cfg["usable"]
        or len(z) != len(ids)
    ):
        raise ValueError("特征编号或样本数错误")
    rows = [json.loads(x) for x in annotations.read_text().splitlines()]
    ref = {r["id"]: r for r in rows}
    if len(ref) != len(rows) or set(ref) != set(ids.tolist()):
        raise ValueError("标注与特征不匹配")
    ordered = [ref[i] for i in ids.tolist()]
    mono = [[idx(r["mono"][ch]) for ch in cfg["channels"]] for r in ordered]
    weights = np.array(
        [[float(r["reliability"][ch]) for ch in cfg["channels"]] for r in ordered]
    )
    if not ((0 <= weights) & (weights <= 1)).all():
        raise ValueError("辅助标签权重无效")
    groups = [r["group"] for r in ordered]
    if set(groups) != set(g for fold in cfg["folds"] for g in fold["groups"]["test"]):
        raise ValueError("分组与方案不一致")
    with output.open("xb") as f:
        np.savez_compressed(
            f,
            ids=ids,
            z=z,
            g=groups,
            y=[idx(r["label"]) for r in ordered],
            mono=mono,
            human=weights,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "features", "annotations", "output"):
        parser.add_argument(name, type=Path)
    pack(**vars(parser.parse_args()))
