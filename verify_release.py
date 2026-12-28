"""Check the distribution, all checkpoints and reported rates without raw data."""

from pathlib import Path
import hashlib, json, itertools
import numpy as np
from models import AMAC
from reproducibility.revision import verify_aggregates

ROOT = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(test, reason):
    if not test:
        raise ValueError(reason)


def verify(name, cfg, training):
    path = ROOT / "results" / name
    weights = ROOT / "weights" / name
    report = read(path / "result.json")
    valid = read(path / "validator.json")
    check(
        valid["status"] == "passed"
        and valid["result_sha256"] == digest(path / "result.json"),
        "结果摘要不一致",
    )
    summary = read(path / "comparisons.json")
    check(
        report["parameter_snapshot_sha256"]
        == summary["snapshot"]
        == valid["parameter_snapshot_sha256"],
        "验证版本不匹配",
    )
    seeds = training["seeds"]
    check(summary["seeds"] == seeds and summary["n"] == cfg["usable"], "实验配置不匹配")
    orders = cfg["orders"]
    check(
        sorted(map(tuple, orders)) == sorted(itertools.permutations(cfg["channels"])),
        "模态顺序缺失",
    )
    test = []
    for fold in cfg["folds"]:
        groups = fold["groups"]
        a, b, c = [set(groups[k]) for k in ("train", "cal", "test")]
        check(not (a & b or b & c or a & c), "划分重复")
        test.extend(c)
    check(len(set(test)) == len(test) == summary["units"], "测试分组重复")
    hashes = read(path / "checkpoints.json")
    expected = {
        f"fold_{i}/{filename}"
        for i in range(len(cfg["folds"]))
        for filename in ["frozen.json"]
        + [f"{model}{seed}.npz" for model in ("Pool", "AMAC") for seed in seeds]
    }
    check(set(hashes) == expected, "Incomplete checkpoint inventory")
    for f, h in hashes.items():
        check(digest(weights / f) == h, f)
    count = 0
    for i, fold in enumerate(report["folds"]):
        folder = weights / f"fold_{i}"
        frozen = read(folder / "frozen.json")
        for seed in seeds:
            key = f"AMAC{seed}"
            engine = AMAC(folder / (key + ".npz"))
            check(
                list(engine.labels) == cfg["labels"]
                and list(engine.channels) == cfg["channels"],
                "标签或模态不匹配",
            )
            np.testing.assert_array_equal(
                engine.w["gates"], frozen["models"][key]["gates"]
            )
            np.testing.assert_array_equal(
                engine.w["temperature"], frozen["temperature"]
            )
            check(int(engine.w["deadline"]) == training["deadline"], "提交期限错误")
            with np.load(folder / f"Pool{seed}.npz", allow_pickle=False) as ref:
                for a, b in [
                    ("encoder", "first.weight"),
                    ("offset", "first.bias"),
                    ("readout", "head.weight"),
                    ("origin", "head.bias"),
                ]:
                    np.testing.assert_array_equal(engine.w[a], ref[b])
            check(
                fold[key]["coverage"][1] >= training["coverage"]
                and fold[key]["coverage"][-1] == 1,
                "覆盖率不满足要求",
            )
            check(
                "recurrent" not in engine.w
                and engine.w["encoder"].shape
                == (
                    training["architectures"]["Pool"]["hidden"],
                    len(engine.labels) * len(orders[0]),
                ),
                "Unexpected local encoder",
            )
            for order in orders:
                engine.reset()
                for channel in order:
                    width = int(engine.w["widths"][engine.channels.index(channel)])
                    pred = engine.observe_logits(
                        channel,
                        np.zeros(len(engine.labels)),
                        np.zeros(3),
                        np.zeros(width),
                    )
                    np.testing.assert_allclose(pred["scores"].sum(), 1)
                check(pred["reported"] >= 0, "未在截止时间提交")
            count += 1
    check(count == len(seeds) * len(cfg["folds"]), "权重数量不足")
    for key, row in report["pooled"].items():
        totals = {}
        for field in ("issued", "hits"):
            totals[field] = np.sum(
                [fold[key][field] for fold in report["folds"]], axis=0
            )
            np.testing.assert_array_equal(totals[field], row[field])
            np.testing.assert_array_equal(
                totals[field],
                np.sum([r[key][field] for r in report["by_order"]], axis=0),
            )
        acc = totals["hits"] / totals["issued"]
        np.testing.assert_allclose(acc, row["accuracy"])
        np.testing.assert_allclose(1 - acc, row["error"])
        np.testing.assert_allclose(
            totals["issued"] / (cfg["usable"] * len(orders)), row["coverage"]
        )
    for key, row in summary["summary"].items():
        keys = [key] if key in report["pooled"] else [key + str(seed) for seed in seeds]
        for a, b in [("accuracy", "acc"), ("coverage", "cov")]:
            np.testing.assert_allclose(
                np.mean([report["pooled"][n][a] for n in keys], axis=0), row[b]
            )
    verify_aggregates(path, cfg, training, report)
    print(name, count, "AMAC and", count, "Pool checkpoints verified")


if __name__ == "__main__":
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        h, f = line.split("  ", 1)
        check(digest(ROOT / f) == h, f)
    for folder in sorted((ROOT / "results").iterdir()):
        if folder.is_dir():
            verify(
                folder.name,
                read(ROOT / "configs" / (folder.name + ".json")),
                read(ROOT / "configs/training.json"),
            )
