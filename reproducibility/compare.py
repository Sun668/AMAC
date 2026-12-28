"""Compare a local replay or refit with the frozen aggregate evidence."""

import json, argparse
from pathlib import Path
from math import isclose


def compare(a, b, path):
    if isinstance(a, dict):
        if set(a) != set(b):
            raise ValueError(path)
        for k, v in a.items():
            compare(v, b[k], path + "/" + k)
    elif isinstance(a, list):
        if len(a) != len(b):
            raise ValueError(path)
        for i, v in enumerate(a):
            compare(v, b[i], path + "/" + str(i))
    elif isinstance(a, float):
        if not isclose(a, b, abs_tol=1e-12, rel_tol=1e-12):
            raise ValueError(path)
    elif a != b:
        raise ValueError(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("local", type=Path)
    args = p.parse_args()
    for name, skip in [
        ("result.json", ["parameter_snapshot_sha256", "run_id", "status", "schema"]),
        ("comparisons.json", ["snapshot", "states"]),
        ("revision.json", []),
    ]:
        ref = json.loads((args.reference / name).read_bytes())
        for key in skip:
            ref.pop(key)
        compare(ref, json.loads((args.local / name).read_bytes()), name)
        print(name, "matches")
    for name in ("revision_groups.csv", "revision_orders.csv"):
        if (args.reference / name).read_text() != (args.local / name).read_text():
            raise ValueError(name)
        print(name, "matches")
