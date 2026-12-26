"""Export the 15 nonfull H0 checkpoints from a closed information-block run.

Run from the publication repository with ``python3 -m models.export_information``.
The condition directory must retain parameters, passed validator/decision,
output manifest, closed snapshot manifest and all five folds. The original run
ID is not required. No training, evaluation, raw-data access or full-checkpoint
replacement is performed. Serialization/provenance bytes may differ between
runs; learned tensors and fitted scalers are copied without conversion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys


BLOCKS = {
    "full": [0, 1, 8, 9, 10, 11, 12, 13, 14],
    "prediction": [0, 1, 12, 13, 14],
    "prediction_stage": [0, 1, 8, 12, 13, 14],
    "availability": [8, 9, 10, 11],
}
SEEDS = [1, 12, 123, 1234, 12345]


class ExportError(Exception):
    """An already localized release-input error."""


class JsonParser(argparse.ArgumentParser):
    def error(self, message):
        raise ExportError("命令参数不正确，请提供条件目录和全新输出目录")


def require(condition, message):
    if not condition:
        raise ExportError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    require(path.is_file(), "缺少正式结果文件：" + path.name)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError):
        raise ExportError("正式结果文件不是有效 JSON：" + path.name)
    require(isinstance(value, dict), "正式结果文件结构不正确：" + path.name)
    return value


def artifact_path(root, name):
    require(isinstance(name, str) and "\\" not in name,
            "产物清单包含无效文件名")
    relative = PurePosixPath(name)
    require(bool(relative.parts) and not relative.is_absolute()
            and all(part not in (".", "..") for part in relative.parts),
            "产物清单包含越界路径")
    path = root.joinpath(*relative.parts)
    require(path.resolve().is_relative_to(root), "产物清单包含越界链接")
    return path


def check_manifest(root, manifest):
    artifacts = manifest.get("artifacts")
    require(isinstance(artifacts, dict) and bool(artifacts), "产物哈希清单为空或格式不正确")
    for name, expected in artifacts.items():
        require(isinstance(expected, str) and len(expected) == 64
                and all(char in "0123456789abcdef" for char in expected),
                "产物清单包含无效 SHA-256")
        path = artifact_path(root, name)
        require(path.is_file(), "缺少已冻结产物：" + name)
        require(sha256(path) == expected, "已冻结产物哈希不一致：" + name)
    return artifacts


def checked_members(path, np, torch, model_class):
    # These are the locally produced, hash-bound model artifacts accepted by
    # the formal validator, rather than an arbitrary downloaded pickle.
    members = torch.load(path, map_location="cpu", weights_only=False)
    require(isinstance(members, dict) and set(members) == {str(seed) for seed in SEEDS},
            "检查点必须包含预定的五个种子成员")
    for seed in SEEDS:
        item = members[str(seed)]
        require(isinstance(item, dict) and all(
            name in item for name in ("state_dict", "scaler_mean", "scaler_scale")),
            "检查点成员缺少权重或缩放参数")
        for name in ("scaler_mean", "scaler_scale"):
            values = np.asarray(item[name])
            require(values.shape == (25,) and np.issubdtype(values.dtype, np.floating)
                    and bool(np.isfinite(values).all()), "检查点缩放参数无效")
        require(bool((np.asarray(item["scaler_scale"]) > 0).all()), "检查点缩放尺度必须为正")
        model = model_class(25, (64, 32), .1)
        model.load_state_dict(item["state_dict"], strict=True)
        require(all(bool(torch.isfinite(value).all()) for value in model.state_dict().values()),
                "检查点含有非有限权重")
    return members


def export(condition_dir, output_dir):
    import numpy as np
    import torch
    from .architectures import CorrectnessMLP

    root = Path(condition_dir).resolve()
    destination = Path(output_dir).absolute()
    require(root.is_dir(), "条件目录不存在")
    require(not destination.exists() and not destination.is_symlink(), "输出目录已经存在，禁止覆盖")
    require(destination.parent.is_dir(), "输出目录的父目录不存在")
    require(not destination.resolve().is_relative_to(root), "输出目录不能位于正式输入目录内")
    cfg = read_json(root / "parameters.json")
    snapshot_sha = sha256(root / "parameters.json")
    require(cfg.get("status") == "frozen" and cfg.get("condition") == "information_ablation",
            "参数必须是已冻结的信息块消融条件")
    require(isinstance(cfg.get("run_id"), str) and bool(cfg["run_id"].strip()), "参数缺少运行标识")
    require(cfg.get("sampling", {}).get("outer_folds") == 5, "参数必须采用五个外层折")
    require(cfg.get("randomness", {}).get("h0_seeds") == SEEDS, "参数种子列表不符合发布协议")
    require(cfg.get("ablation", {}).get("blocks") == BLOCKS, "参数信息块不符合发布协议")
    h0 = cfg.get("models", {}).get("H0", {})
    require(h0.get("architecture") == [25, 64, 32, 2] and h0.get("dropout") == .1,
            "模型结构不符合发布协议")

    validator = read_json(root / "validator.json")
    decision = read_json(root / "decision.json")
    result = read_json(root / "result.json")
    manifest = read_json(root / "manifest.json")
    snapshot = read_json(root / "snapshot_manifest.json")
    source_manifest = read_json(root / "source_manifest.json")
    require(source_manifest.get("file_hashes") == cfg.get("source", {}).get("file_hashes")
            and bool(source_manifest.get("file_hashes")), "源码清单与冻结参数不一致")
    for record in (validator, decision, result, manifest):
        require(record.get("parameter_snapshot_sha256") == snapshot_sha, "参数快照哈希绑定不一致")
    require(validator.get("status") == "passed" and validator.get("errors") == [],
            "正式独立校验尚未通过")
    checks = validator.get("checks", {})
    require(isinstance(checks, dict) and bool(checks) and all(value is True for value in checks.values()),
            "正式独立校验存在未通过的检查")
    require(all(checks.get(name) is True for name in (
        "source_input_output_hashes", "excluded_information_zero_before_scaling",
        "fit_only_scaler_identity", "independent_saved_model_inference")),
        "正式独立校验缺少检查点来源核对")
    require(decision.get("status") == "completed_valid" and decision.get("valid_result") is True,
            "正式结果尚未有效闭合")
    require(result.get("schema") == "amac-information-block-ablation-v1"
            and result.get("run_id") == cfg["run_id"], "结果标识与参数不一致")
    artifact_hashes = check_manifest(root, manifest)
    snapshot_hashes = check_manifest(root, snapshot)
    require(all(snapshot_hashes.get(name) == sha256(root / name) for name in (
        "parameters.json", "manifest.json", "validator.json", "decision.json", "result.json",
        "source_manifest.json", "source.tar.gz")),
        "闭合快照缺少必要的来源绑定")
    require(all(snapshot_hashes.get(name) == expected for name, expected in artifact_hashes.items()),
            "输出清单与闭合快照的产物哈希不一致")

    loaded = {}
    for fold in range(5):
        for block in BLOCKS:
            name = f"fold_{fold}/h0_{block}_models.pt"
            require(name in artifact_hashes, "产物清单缺少预定的信息块检查点")
            loaded[fold, block] = checked_members(root / name, np, torch, CorrectnessMLP)
            require(sha256(root / name) == artifact_hashes[name], "读取过程中检查点发生变化")

    destination.mkdir(exist_ok=False)
    entries = []
    for fold in range(5):
        for block, active in BLOCKS.items():
            if block == "full":
                continue
            source_name = f"fold_{fold}/h0_{block}_models.pt"
            name = f"chsimsv2_information_{block}_fold{fold}_correctness.pt"
            payload = {
                "models": loaded[fold, block],
                "architecture": {
                    "type": "dual_output_mlp_with_duplicated_correctness_target",
                    "input_dim": 25, "hidden": [64, 32], "dropout": .1,
                    "outputs": 2, "used_output": 0, "input_mask_indices": active,
                },
                "active_indices": active, "feature_block": block,
                "input_contract": "Before scaling, retain exactly architecture.input_mask_indices and zero every other input coordinate; the compatible loader applies this mask automatically.",
                "source_run": cfg["run_id"], "outer_fold": fold,
                "parameter_snapshot_sha256": snapshot_sha,
                "source_checkpoint_sha256": artifact_hashes[source_name],
            }
            torch.save(payload, destination / name)
            entries.append({
                "file": name, "sha256": sha256(destination / name),
                "source_run": cfg["run_id"], "outer_fold": fold,
                "feature_block": block, "active_indices": active,
                "input_mask_indices": active,
                "parameter_snapshot_sha256": snapshot_sha,
                "source_checkpoint_sha256": artifact_hashes[source_name],
                "contents": "Five individual H0 member state dictionaries and original fitted scalers; retained-coordinate mask applied before scaling.",
            })
    exported = {
        "schema": "amac-information-checkpoint-export-v1",
        "source_run": cfg["run_id"], "parameter_snapshot_sha256": snapshot_sha,
        "validation_sha256": sha256(root / "validator.json"),
        "decision_sha256": sha256(root / "decision.json"),
        "output_manifest_sha256": sha256(root / "manifest.json"),
        "source_manifest_sha256": sha256(root / "source_manifest.json"),
        "source_snapshot_manifest_sha256": sha256(root / "snapshot_manifest.json"),
        "exporter_sha256": sha256(Path(__file__)),
        "seed_order": SEEDS, "checkpoints": entries,
        "full_checkpoint_policy": "Reuse the five full-block checkpoints; no full or zero-margin weights are exported.",
        "equivalence": "Member tensors and fitted scalers are copied without conversion. Serialization bytes and provenance hashes may differ across validated runs; compare tensors and loader predictions rather than checkpoint-file bytes.",
    }
    (destination / "manifest.json").write_text(
        json.dumps(exported, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (destination / "SHA256SUMS").write_text("".join(
        entry["sha256"] + "  " + entry["file"] + "\n" for entry in entries), encoding="utf-8")
    return {"code": 0, "message": "检查点导出完成，原始输入和已有权重未修改",
            "checkpoints": len(entries), "members": len(entries) * len(SEEDS),
            "source_run": cfg["run_id"], "parameter_snapshot_sha256": snapshot_sha}


def main(argv=None):
    parser = JsonParser(description="从已验证的信息块正式结果导出十五个非 full 检查点")
    parser.add_argument("--condition-dir", required=True, help="已验证并闭合的条件目录")
    parser.add_argument("--output-dir", required=True, help="尚不存在的输出目录")
    try:
        args = parser.parse_args(argv)
        response = export(args.condition_dir, args.output_dir)
    except ExportError as error:
        response = {"code": 1, "message": str(error)}
    except Exception:
        response = {"code": 1, "message": "检查点导出失败，请检查依赖版本、输入格式和文件权限"}
    print(json.dumps(response, ensure_ascii=False, allow_nan=False))
    return response["code"]


if __name__ == "__main__":
    sys.exit(main())
