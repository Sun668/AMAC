"""Compare the first visible report with the final report on identical paths."""

import csv
import itertools
import numpy as np

FIELDS = ("first_correct", "final_correct", "corrected", "spoiled")


def counts_by_group_and_order(directory, pred, y, ix, seeds, orders):
    """Keep all seeds and permutations of each observation in the same group."""
    groups = np.bincount(ix)
    total = groups * len(seeds) * len(orders)
    header = ["paths"]
    columns = [total]
    rows = {}
    for name, p in pred.items():
        issued = p >= 0
        if not issued[..., -1].all() or (issued[..., :-1] & ~issued[..., 1:]).any():
            raise ValueError("Missing final prediction or a withdrawn report")
        first = np.take_along_axis(p, issued.argmax(-1)[..., None], axis=-1)[..., 0]
        a = first == y[None, :, None]
        b = p[..., -1] == y[None, :, None]
        stats = np.stack((a, b, ~a & b, a & ~b), axis=-1)
        grouped = np.zeros((len(groups), len(FIELDS)), dtype=np.int64)
        np.add.at(grouped, ix, stats.sum(axis=(0, 2)))
        columns.extend(grouped.T)
        header.extend(name + "_" + f for f in FIELDS)
        rows[name] = stats.sum(axis=1)
    with (directory / "revision_groups.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(np.column_stack(columns))
    with (directory / "revision_orders.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["seed", "order", "method", "paths", *FIELDS])
        for (i, seed), (j, order), name in itertools.product(
            enumerate(seeds), enumerate(orders), pred
        ):
            writer.writerow([seed, order, name, len(y), *rows[name][i, j]])


def evaluate(directory, trajectories, y, groups, src, config, results):
    """Run on the same out-of-fold trajectories as the stagewise comparison."""
    seeds = config["seeds"]
    orders = ["".join(i) for i in src["orders"]]
    n = len(y)
    shape = (len(seeds), n, len(orders), len(src["channels"]))
    pred = {}
    for name in ("latest", "mean", "fixed", "Pool", "AMAC"):
        pred[name] = np.stack(
            [
                trajectories[name if name in trajectories else name + str(seed)]
                for seed in seeds
            ]
        )
        if pred[name].shape != shape:
            raise ValueError("Trajectory shape differs from protocol")
    names, ix = np.unique(groups, return_inverse=True)
    ng = len(names)
    counts_by_group_and_order(directory, pred, y, ix, seeds, orders)
    cfg = config["bootstrap"]
    rng = np.random.default_rng(cfg["seed"])
    index = rng.integers(ng, size=(cfg["n"], ng))
    weights = np.stack([np.bincount(row, minlength=ng) for row in index])
    sizes = weights @ np.bincount(ix)

    def estimate(array):
        # Each source carries all its utterances, permutations and seeds.
        per_item = array.mean(axis=(0, 2))
        group_sums = np.bincount(ix, weights=per_item)
        assert (sizes > 0).all()
        samples = 100 * (weights * group_sums[None, :]).sum(axis=1) / sizes
        assert np.isfinite(samples).all()
        return [
            float(per_item.mean() * 100),
            *np.percentile(samples, [2.5, 97.5]).tolist(),
        ]

    out = {"rows": n, "paths_by_seed": n * len(orders), "groups": ng, "methods": {}}
    # Describe an observed, repeated visible transition without exporting raw examples.
    # Select by total frequency, including both beneficial and harmful changes.
    labels = src["labels"]
    k = len(labels)
    current = pred["AMAC"]
    a, b, c = np.moveaxis(current, -1, 0)
    mask = (a >= 0) & (a == b) & (b != c)
    oi = np.broadcast_to(np.arange(len(orders)), mask.shape)
    rows = (oi[mask] * k + a[mask]) * k + c[mask]
    counts = np.bincount(rows, minlength=len(orders) * k * k).reshape(len(orders), k, k)
    if counts.sum():
        order, old, new = np.unravel_index(counts.argmax(), counts.shape)
        where = mask[:, :, order] & (a[:, :, order] == old) & (c[:, :, order] == new)
        out["most_frequent_visible_A_A_B_by_order_and_labels"] = {
            "order": orders[order],
            "first_two": labels[old],
            "final": labels[new],
            "total": int(where.sum()),
            "corrected": int((where & (y == new)).sum()),
            "spoiled": int((where & (y == old)).sum()),
            "both_wrong": int((where & (y != old) & (y != new)).sum()),
        }
    gains = {}
    first_correct = {}
    last_correct = {}
    for m, p in pred.items():
        issued = p >= 0
        assert issued[..., -1].all() and (issued[..., :-1] <= issued[..., 1:]).all()
        ok = p == y[None, :, None, None]
        observed = (ok.sum((1, 2)) / issued.sum((1, 2))).mean(0)
        assert np.allclose(observed, results["summary"][m]["acc"], rtol=0, atol=1e-12)
        assert np.allclose(issued.mean((0, 1, 2)), results["summary"][m]["cov"])
        first_step = issued.argmax(-1)
        first = np.take_along_axis(p, first_step[..., None], axis=-1)[..., 0]
        final = p[..., -1]
        start_ok = first == y[None, :, None]
        end_ok = final == y[None, :, None]
        gain = end_ok.astype(int) - start_ok.astype(int)
        gains[m] = gain
        first_correct[m], last_correct[m] = start_ok.astype(int), end_ok.astype(int)
        step_deltas = np.diff(ok.astype(int), axis=3) * issued[..., :-1]
        assert np.array_equal(gain, step_deltas.sum(3))
        out["methods"][m] = {
            "frozen_first_accuracy": float(start_ok.mean() * 100),
            "actual_final_accuracy": float(end_ok.mean() * 100),
            "first_wrong_final_correct": float((gain == 1).mean() * 100),
            "first_correct_final_wrong": float((gain == -1).mean() * 100),
            "first_and_final_differ": float((first != final).mean() * 100),
            "counts_all_seeds": {
                "path_seed_pairs": int(first.size),
                "corrected": int((gain == 1).sum()),
                "spoiled": int((gain == -1).sum()),
                "first_step_histogram": np.bincount(
                    first_step.ravel(), minlength=shape[-1]
                ).tolist(),
            },
            "net_pp_and_group_ci": estimate(gain),
            "net_pp_by_order": dict(
                zip(orders, (100 * gain.mean(axis=(0, 1))).tolist())
            ),
            "final_differs_across_orders_pct": float(
                (np.ptp(final, axis=2) > 0).mean() * 100
            ),
            "same_order_seed_minimum_pp": float(gain.mean(1).min() * 100),
        }
    out["AMAC_minus_Pool_pp"] = {}
    for metric, values in [
        ("first", first_correct),
        ("gain", gains),
        ("final", last_correct),
    ]:
        out["AMAC_minus_Pool_pp"][metric] = estimate(values["AMAC"] - values["Pool"])
    parts = out["AMAC_minus_Pool_pp"]
    assert abs(parts["first"][0] + parts["gain"][0] - parts["final"][0]) < 1e-10
    pair = results["margins"]["Pool"]["mean"]
    assert np.allclose(parts["final"], [pair["diff"][-1], *pair["ci"][-1]])
    return out


def verify_aggregates(path, cfg, training, report):
    """Recompute intervals from anonymous group totals without licensed inputs."""
    import json

    with (path / "revision_groups.csv").open(newline="") as f:
        grouped = list(csv.DictReader(f))
    with (path / "revision_orders.csv").open(newline="") as f:
        orders = list(csv.DictReader(f))
    data = json.loads((path / "revision.json").read_text())
    seeds = training["seeds"]
    labels = ["".join(o) for o in cfg["orders"]]
    methods = set(data["methods"])
    n = cfg["usable"]
    g = len(grouped)
    if not (g == data["groups"] == sum(len(f["groups"]["test"]) for f in cfg["folds"])):
        raise ValueError("Group counts do not match the test partitions")
    keys = set(itertools.product(seeds, labels, methods))
    if (
        len(orders) != len(keys)
        or {(int(r["seed"]), r["order"], r["method"]) for r in orders} != keys
    ):
        raise ValueError("Incomplete or duplicate order counts")
    boot = training["bootstrap"]
    draw = np.random.default_rng(boot["seed"]).integers(g, size=(boot["n"], g))

    def total(col):
        x = np.array([int(row[col]) for row in grouped])
        return np.r_[x.sum(), x[draw].sum(1)]

    def check_interval(values, target):
        np.testing.assert_allclose(
            [values[0], *np.percentile(values[1:], [2.5, 97.5])],
            target,
            rtol=0,
            atol=1e-10,
        )

    paths = total("paths")
    if paths[0] != n * len(seeds) * len(labels) or (paths <= 0).any():
        raise ValueError("Wrong path count")
    endpoints = {}
    for method, values in data["methods"].items():
        rows = [r for r in orders if r["method"] == method]
        totals = np.stack([total(method + "_" + k) for k in FIELDS])
        np.testing.assert_array_equal(
            totals[:, 0], [sum(int(r[k]) for r in rows) for k in FIELDS]
        )
        start, end, plus, minus = totals
        np.testing.assert_array_equal(end - start, plus - minus)
        rates = 100 * totals / paths
        np.testing.assert_allclose(
            rates[:, 0],
            [
                values[k]
                for k in (
                    "frozen_first_accuracy",
                    "actual_final_accuracy",
                    "first_wrong_final_correct",
                    "first_correct_final_wrong",
                )
            ],
            atol=1e-10,
            rtol=0,
        )
        endpoints[method] = {
            "first": rates[0],
            "final": rates[1],
            "gain": rates[1] - rates[0],
        }
        check_interval(endpoints[method]["gain"], values["net_pp_and_group_ci"])
        delta = {}
        for row in rows:
            key = method if method in report["pooled"] else method + row["seed"]
            j = labels.index(row["order"])
            a, b, c, d = [int(row[k]) for k in FIELDS]
            if int(row["paths"]) != n or b != report["by_order"][j][key]["hits"][-1]:
                raise ValueError("Final hit counts do not match the replay")
            if b - a != c - d or not (
                0 <= c <= min(n - a, b) and 0 <= d <= min(a, n - b)
            ):
                raise ValueError("Inconsistent transitions")
            delta.setdefault(row["order"], []).append(100 * (c - d) / n)
        for order, scores in delta.items():
            np.testing.assert_allclose(
                np.mean(scores), values["net_pp_by_order"][order], atol=1e-10
            )
        np.testing.assert_allclose(
            np.min(list(delta.values())),
            values["same_order_seed_minimum_pp"],
            atol=1e-10,
        )
    for field, interval in data["AMAC_minus_Pool_pp"].items():
        check_interval(endpoints["AMAC"][field] - endpoints["Pool"][field], interval)
