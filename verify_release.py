"""Check the AMAC distribution using only the Python standard library."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "paper" / "evidence"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(path, expected):
    label = path.relative_to(ROOT)
    require(path.is_file(), f"缺少文件 {label}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    require(actual == expected, f"文件摘要不匹配 {label}")


def check_package():
    package = ROOT / "reproducibility"
    release = read(package / "release.json")
    provenance = read(package / "provenance.json")
    require(release["release_id"] == provenance["release_id"], "复现程序的版本不一致")
    for name, expected in release["source_files"].items():
        verify(package / name, expected)
    for name, expected in provenance["go_source_hashes"].items():
        verify(ROOT / "models" / "go" / name, expected)

    weights = ROOT / "weights"
    checksums = {}
    for line in (weights / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        require(name not in checksums, f"重复的权重摘要 {name}")
        checksums[name] = expected
    entries = read(weights / "manifest.json")["checkpoints"]
    require(len(entries) == len(checksums) == 23, "权重文件数量与发布清单不符")
    require(set(checksums) == {entry["file"] for entry in entries}
            == {p.name for p in weights.glob("*.pt")}, "权重文件集合与发布清单不符")
    for entry in entries:
        name = entry["file"]
        require(entry["source_run"] and checksums[name] == entry["sha256"],
                f"权重来源或摘要记录不一致 {name}")
        verify(weights / name, checksums[name])

    snapshots = sorted(EVIDENCE.glob("*/parameters.json"))
    require(len(snapshots) == 12, "参数快照数量与发布版本不符")
    for params in snapshots:
        folder = params.parent
        report = read(folder / "validator.json")
        verify(params, report["parameter_snapshot_sha256"])
        require(report["status"] in ("passed", "accepted"), f"校验未通过 {folder.name}")
        manifest = folder / "manifest.json"
        if manifest.is_file():
            record = read(manifest)
            # The original inventories also contain hashes for non-distributed outputs.
            for name, expected in record.get("artifacts", record).items():
                if (folder / name).is_file():
                    verify(folder / name, expected)

    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        verify(ROOT / name, expected)
    return {"code": 0, "message": "发布文件与存档摘要一致", "release": release["release_id"],
            "checkpoints": len(entries), "validated_snapshots": len(snapshots)}


if __name__ == "__main__":
    try:
        print(json.dumps(check_package(), ensure_ascii=False))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(json.dumps({"code": 1, "message": f"发布校验失败，请核对文件和清单。{exc}"},
                         ensure_ascii=False), file=sys.stderr)
        sys.exit(1)
