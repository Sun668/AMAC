"""Separate group CV. No external weights or model selection."""

from model import *
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp


def temp(x, y):
    def fit(z):
        def nll(t):
            scores = z / t
            return (logsumexp(scores, axis=1) - scores[np.arange(len(y)), y]).mean()

        res = minimize_scalar(
            nll, bounds=C["training"]["temperature"], method="bounded"
        )
        assert res.success
        return res.x

    return np.array([fit(z) for z in x[..., :K].transpose(1, 0, 2)])


def threshold(q, g):
    mean = q[:, PERM, :K].cumsum(2) / np.arange(1, M + 1)[None, None, :, None]
    high = mean[:, :, :2].max((2, 3))
    h = C["policy"]
    v = []
    for block in np.unique(g):
        z = np.sort(high[g == block].reshape(-1))
        v.append(z[int(len(z) * h["fixed_quantile"])])
    return float(np.floor(min(v) / h["step"]) * h["step"])


def gates(p, mode):
    v = confidence(p, mode)
    h = C["policy"]
    a = float(np.quantile(v[:, :, 0], h["initial_quantile"]))
    wait = v[:, :, 0] < a
    remain = np.sort(v[:, :, 1][wait])
    b = (
        float(remain[min(len(remain) - 1, int(wait.size * (1 - h["design_coverage"])))])
        if len(remain)
        else 0.0
    )
    return dict(mode=mode, gates=[a, b])


def optimize(params, settings, count, seed, step):
    opt = C["training"]
    rng = np.random.default_rng(seed)
    optim = torch.optim.AdamW(
        params, lr=settings["lr"], weight_decay=opt["weight_decay"]
    )
    phase = rng.integers(len(PERM), size=count)
    assert settings["epochs"] % len(PERM) == 0
    for j in range(settings["epochs"]):
        seq = torch.as_tensor(PERM[(phase + j) % len(PERM)])
        for idx in torch.as_tensor(rng.permutation(count)).split(opt["batch"]):
            optim.zero_grad(set_to_none=True)
            loss = step(idx, seq[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(params, opt["clip"], error_if_nonfinite=True)
            optim.step()


def training_only(d, fold, ids):
    train_indices = split(d, fold)[0]
    assert np.array_equal(train_indices, ids)
    keys = S["auxiliary"]
    with np.load(BASE / S["path"], allow_pickle=False) as src:
        assert np.array_equal(src[S["columns"]["id"]][ids], d.id[ids])
        labels = src[keys["labels"]][ids]
        rel = src[keys["reliability"]][ids]
    assert labels.shape == rel.shape == (len(ids), M)
    assert (
        np.issubdtype(labels.dtype, np.integer)
        and labels.min() >= 0
        and labels.max() < K
    )
    assert np.isfinite(rel).all() and rel.min() >= 0 and rel.max() <= 1
    return torch.as_tensor(labels, dtype=torch.long), torch.as_tensor(
        rel, dtype=torch.float32
    )


def extra_loss(scores, order, ids, aux):
    labels, weights = aux
    first = order[:, 0]
    values = F.cross_entropy(scores[:, 0], labels[ids, first], reduction="none")
    return (
        (values * weights[ids, first]).mean()
        * C["auxiliary"]["coefficient"]
        / scores.shape[1]
    )


def fit(q, y, seed, aux_targets):
    torch.manual_seed(seed)
    args = C["architectures"]
    base = args["Pool"]
    if base["activation"] != "gelu":
        raise ValueError("The checkpoint protocol requires GELU")
    # The archived experiment shared its second-stage initialization and dropout
    # sequence across local architectures. Recreate the reference RNG position.
    with torch.random.fork_rng(devices=[]):
        nn.GRUCell(M * K, base["hidden"])
        nn.Linear(base["hidden"], K)
        phase_two_rng = torch.get_rng_state()
    net = LocalPool(M * K, base["hidden"], K)
    prob = torch.tensor(q[..., :K], dtype=torch.float32)
    label = torch.tensor(y, dtype=torch.long)

    def risk(z, idx):
        return F.cross_entropy(
            z.flatten(0, 1), label[idx].repeat_interleave(z.shape[1])
        )

    optimize(
        list(net.parameters()),
        base,
        len(q),
        seed,
        lambda idx, s: risk(net(prob[idx], s), idx),
    )
    net = net.double().eval()
    w = {
        k: v.detach().clone()
        for k, v in [
            ("encoder", net.first.weight),
            ("offset", net.first.bias),
            ("readout", net.head.weight),
            ("origin", net.head.bias),
        ]
    }
    torch.set_rng_state(phase_two_rng)
    x = features(q)
    v = representation(q)
    dim = x.shape[-1]
    cfg = args["AMAC"]
    h = cfg["hidden"]
    w.update(
        mu=x.mean(0),
        std=x.std(0, unbiased=False).clamp_min(1e-6),
        center=v.mean(0),
        scale=v.std(0, unbiased=False).clamp_min(1e-6),
        clip=torch.tensor(float(P["clip"])),
        text_channel=torch.tensor(P["channel"]),
        settings=torch.ones(2),
        strength_c=torch.ones(1),
        beta=torch.zeros(M, dim, K, dtype=x.dtype),
        bias=torch.zeros(M, K, dtype=x.dtype),
        context=torch.zeros(v.shape[1], K, dtype=x.dtype),
    )
    core = Residual("AMAC", {}, w).double()
    (mid, unit, width), b, obs = pack(core, q)
    b = b.float()
    w.update(mid=mid, unit=unit, widths=width)
    aux, txt = [t.float() for t in core.standard(q)]
    obs = [t.float() for t in obs]
    pars = {key: nn.Parameter(w[key].float()) for key in ("beta", "bias", "context")}
    pars.update(
        map_c=nn.Parameter(torch.randn(M, max(t.shape[1] for t in obs), h) * 0.08),
        map_b=nn.Parameter(torch.zeros(M, h)),
        output=nn.Parameter(torch.randn(h, K) * 0.08),
        historical=nn.Parameter(torch.randn(K, h) * 0.03),
        arrivals=nn.Parameter(torch.zeros(h)),
    )

    def step(ids, order):
        rate = cfg["dropout"]
        a = pars
        z = (
            torch.stack(
                [
                    F.dropout(t[ids], rate) @ a["map_c"][j, : t.shape[1]]
                    for j, t in enumerate(obs)
                ],
                1,
            )
            + a["map_b"]
        )
        correction = torch.einsum("bmi,mik->bmk", aux[ids], a["beta"]) + a["bias"]
        correction[:, P["channel"]] += (
            F.dropout(txt[ids], rate) @ a["context"] / np.sqrt(txt.shape[-1])
        )
        raw = stream_core(
            b[ids] + correction,
            z,
            order[:, None],
            a["historical"],
            a["arrivals"],
            a["output"],
            1.0,
            1.0,
        )
        return risk(raw[:, 0], ids) + extra_loss(raw[:, 0], order, ids, aux_targets)

    optimize(list(pars.values()), cfg, len(q), seed, step)
    w.update({k: t.detach().double() for k, t in pars.items()})
    w["context"] /= np.sqrt(txt.shape[-1])
    return net, Residual("AMAC", {}, w).double().eval()


def record(y, z):
    n = (z >= 0).sum((0, 1))
    ok = (z == y[:, None, None]).sum((0, 1))
    assert (n > 0).all() and n[-1] == len(y) * z.shape[1]
    return dict(
        issued=n.tolist(),
        hits=ok.tolist(),
        accuracy=(ok / n).tolist(),
        error=(1 - ok / n).tolist(),
        coverage=(n / (len(y) * z.shape[1])).tolist(),
    )


def run(out):
    d = data()
    rows = []
    for i in range(len(FOLDS)):
        ix, ca, te = split(d, i)
        assert len(np.unique(d.label[ix])) == K
        if args.weights:
            rows.append([len(ix), len(ca), len(te)])
            continue
        tau = temp(d.evidence[ix, :, :K], d.label[ix])
        q, c = [inputs(d.evidence[idx], tau) for idx in (ix, ca)]
        fixed = threshold(c, d.block[ca])
        home = out / f"fold_{i}"
        home.mkdir()
        meta = dict(temperature=tau.tolist(), fixed=fixed, models={})
        aux = training_only(d, i, ix)
        for seed in SEEDS:
            pool, amac = fit(q, d.label[ix], seed, aux)
            for name, net, mode in [("Pool", pool, "gap"), ("AMAC", amac, "top")]:
                key = name + str(seed)
                rule = gates(posteriors(c, net), mode)
                w = {k: v.numpy() for k, v in net.state_dict().items()}
                if name == "AMAC":
                    w.update(
                        gates=np.array(rule["gates"]),
                        temperature=tau,
                        deadline=np.array(C["deadline"]),
                        labels=np.array(S["labels"]),
                        channels=np.array(S["channels"]),
                    )
                np.savez_compressed(home / (key + ".npz"), **w)
                meta["models"][key] = rule
            print("已完成折和种子", i + 1, seed, guard(), flush=True)
        write(home / "frozen.json", meta)
        rows.append([len(ix), len(ca), len(te)])
    # Entire training and calibration finish before any outer scoring.
    for i in range(len(FOLDS)):
        home = (args.weights or out) / f"fold_{i}"
        meta = read(home / "frozen.json")
        _, _, te = split(d, i)
        q = inputs(d.evidence[te], np.array(meta["temperature"]))
        zz = controls(q, meta["fixed"])
        for key, rule in meta["models"].items():
            with np.load(home / (key + ".npz"), allow_pickle=False) as f:
                w = {
                    n: torch.from_numpy(f[n])
                    for n in f
                    if n
                    not in ("gates", "temperature", "deadline", "labels", "channels")
                }
            if key.startswith("Pool"):
                net = LocalPool(M * K, w["head.weight"].shape[1], K).double()
                net.load_state_dict(w)
            else:
                net = Residual("AMAC", {}, w).double()
            posterior = posteriors(q, net)
            zz[key] = decide(posterior, rule)
            zz[key + "_raw"] = posterior.argmax(-1)
        (out / f"fold_{i}").mkdir(exist_ok=True)
        np.savez_compressed(out / f"fold_{i}" / "pred.npz", idx=te, **zz)
    return summarize(d, out, rows)


def summarize(d, out, rows):
    allpred = {}
    folds = []
    seen = []
    for i in range(len(FOLDS)):
        with np.load(out / f"fold_{i}" / "pred.npz") as f:
            ix = f["idx"]
            seen.extend(ix)
            folds.append({n: record(d.label[ix], f[n]) for n in f if n != "idx"})
            for n in folds[-1]:
                if n not in allpred:
                    allpred[n] = np.full((len(d.id), len(PERM), M), -2)
                allpred[n][ix] = f[n]
    assert np.array_equal(np.sort(seen), np.arange(len(d.id)))
    return dict(
        splits=rows,
        folds=folds,
        pooled={n: record(d.label, z) for n, z in allpred.items()},
        by_order=[
            {n: record(d.label, z[:, j : j + 1]) for n, z in allpred.items()}
            for j in range(len(PERM))
        ],
    )


def paired(out, result):
    valid = {"parameter_snapshot_sha256": None, "streams_verified": None}
    d = data()
    z = {}
    seen = []
    for i in range(len(FOLDS)):
        loc = out / f"fold_{i}"
        with np.load(loc / "pred.npz") as f:
            ids = f["idx"]
            seen.extend(ids)
            assert np.array_equal(ids, split(d, i)[2])
            for n in f:
                if n != "idx":
                    z.setdefault(n, np.full((len(d.id), len(PERM), M), -2, dtype=int))[
                        ids
                    ] = f[n]
    assert np.array_equal(np.sort(seen), np.arange(len(d.id)))
    blocks, ix = np.unique(d.block, return_inverse=True)
    B = len(blocks)
    rng = np.random.default_rng(C["bootstrap"]["seed"])
    draws = rng.integers(B, size=(C["bootstrap"]["n"], B))
    weights = np.vstack(
        (np.ones(B, int), *[np.bincount(u, minlength=B) for u in draws])
    )

    def score(p):
        known = p >= 0
        hit = p == d.label[:, None, None]
        a = np.zeros((B, M, 2), dtype=int)
        np.add.at(a, ix, np.stack([hit.sum(1), known.sum(1)], -1))
        counts = (weights @ a.reshape(B, -1)).reshape(len(weights), M, 2)
        assert np.all(counts[..., 1] > 0)
        return counts[..., 0] / counts[..., 1]

    def desc(delta):
        return dict(
            diff=(100 * delta[0]).tolist(),
            ci=(100 * np.quantile(delta[1:], [0.025, 0.975], axis=0)).T.tolist(),
        )

    rules = ["latest", "mean", "fixed"]
    ctrl = rules + ["Pool"]
    names = ["AMAC", *ctrl]

    def key(n, s):
        return n + str(s) if n not in rules else n

    def matrix(row, n, what):
        return np.array([row[key(n, s)][what] for s in SEEDS])

    scores = {n: np.array([score(z[key(n, s)]) for s in SEEDS]) for n in names}
    summary = {}
    margins = {}
    ordered = []
    extra = {}
    pool = result["pooled"]
    for n in names:
        assert np.allclose(matrix(pool, n, "accuracy"), scores[n][:, 0])
        low = min(matrix(row, n, "coverage")[:, 1].min() for row in result["folds"])
        summary[n] = dict(
            acc=scores[n][:, 0].mean(0).tolist(),
            cov=matrix(pool, n, "coverage").mean(0).tolist(),
            minc=float(low),
        )
    used = scores["AMAC"]
    for n in ctrl:
        delta = used - scores[n]
        margins[n] = dict(mean=desc(delta.mean(0)), seeds=[desc(v) for v in delta])
        a = []
        b = []
        overlap = []
        own = []
        raw = []
        for seed in SEEDS:
            x = key("AMAC", seed)
            r = key(n, seed)
            mask = (z[x] >= 0) & (z[r] >= 0)
            a.append(score(np.where(mask, z[x], -2)))
            b.append(score(np.where(mask, z[r], -2)))
            overlap.append(mask.mean((0, 1)))
            own.append(score(z[x + "_raw"]))
            raw.append(
                score(
                    z[r + "_raw"]
                    if n == "Pool"
                    else z["mean"] if n == "fixed" else z[r]
                )
            )
        extra[n] = dict(
            common=desc(np.mean(a, 0) - np.mean(b, 0)),
            overlap=np.mean(overlap, 0).tolist(),
            all_answer=desc(np.mean(own, 0) - np.mean(raw, 0)),
        )
    for order, row in zip(S["orders"], result["by_order"]):
        ordered.append(
            dict(
                order="".join(order),
                acc={n: matrix(row, n, "accuracy").mean(0).tolist() for n in names},
                cov={n: matrix(row, n, "coverage").mean(0).tolist() for n in names},
            )
        )
    checks = {}
    for id0, refs in [("simple", rules), ("all", ctrl)]:
        point = np.stack([used[:, 0] - scores[n][:, 0] for n in refs])
        low = np.stack([[item["ci"] for item in margins[n]["seeds"]] for n in refs])[
            ..., 0
        ]
        high = np.stack(
            [[margins[n]["mean"]["ci"][t][0] for t in range(M)] for n in refs]
        )
        orderwin = np.stack(
            [
                np.array(o["acc"]["AMAC"]) > np.max([o["acc"][n] for n in refs], 0)
                for o in ordered
            ]
        )
        validcov = bool(
            summary["AMAC"]["minc"] >= C["coverage"]
            and (matrix(pool, "AMAC", "coverage")[:, -1] == 1).all()
        )
        checks[id0] = dict(
            strict=((point > 0).all((0, 1)) & validcov).tolist(),
            clear=(
                ((point >= 0.02).all((0, 1)))
                & (low > 0).all((0, 1))
                & (high > 0).all(0)
                & validcov
            ).tolist(),
            weakest=(100 * point.min((0, 1))).tolist(),
            minlow=low.min((0, 1)).tolist(),
            meanlead=(100 * point.mean(1).min(0)).tolist(),
            orders=orderwin.sum(0).tolist(),
        )
    results = dict(
        dataset=S["name"],
        n=len(d.id),
        units=B,
        dialogue=len(np.unique(d.group)),
        summary=summary,
        margins=margins,
        checks=checks,
        order=ordered,
        extra=extra,
        seeds=SEEDS,
        split=result["splits"],
        member={
            n: pool[n] for n in pool if n.startswith("AMAC") and not n.endswith("_raw")
        },
        snapshot=valid["parameter_snapshot_sha256"],
        states=valid["streams_verified"],
    )

    from revision import evaluate

    revision = evaluate(out, z, d.label, d.block, S, C, results)
    write(out / "revision.json", revision)
    return results


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("请勿禁用校验")
    args.out.mkdir(parents=True, exist_ok=False)
    result = run(args.out)
    write(args.out / "result.json", result)
    comparisons = paired(args.out, result)
    for name in ("snapshot", "states"):
        comparisons.pop(name)
    write(args.out / "comparisons.json", comparisons)
    print(json.dumps(comparisons["summary"], indent=2))
