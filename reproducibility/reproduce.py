"""Portable, isolated reproduction of the published supplementary conditions."""
import argparse
import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile

SOURCE = Path(__file__).resolve().parent
RUNS = {
    'nested': 'nested_source_revocable_v2',
    'positive-cost': 'nested_source_positive_cost_v1',
    'replay': 'current_go_nested_replay_v1',
    'ablation': 'information_blocks_v1',
}
EXPECTED = {
    'unaligned.pkl': 'c5327d86ff1521395935d7b2929a3d3a56a9770a32edeb1feb16eac89177f8c5',
    'pooled_v1.npz': 'fa9fdb6c366886355e44a3f382dee9215a92638fac5982c3ce1d48d07c75ea56',
    'folds_v1.json': 'f4c2cd49681a2bf7d463f2be4774c2f0f641d3d7d28f44577abe214c1699aad9',
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8388608), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def environment():
    env = os.environ.copy()
    for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'GOMAXPROCS']:
        env[name] = '1'
    env['GOMEMLIMIT'] = '1GiB'
    return env


def invoke(root, script, *args):
    subprocess.run([sys.executable, str(root / 'scripts' / script), *map(str, args)],
                   cwd=root, env=environment(), check=True)


def init(args, root):
    if root.exists():
        raise RuntimeError('复现工作目录已存在，禁止覆盖')
    original = Path(args.input).resolve()
    if digest(original) != EXPECTED['unaligned.pkl']:
        raise RuntimeError('处理后原始输入的 SHA-256 不匹配')
    go_source = Path(args.go_source).resolve() if args.go_source else SOURCE.parent / 'models/go'
    if not go_source.exists():
        go_source = SOURCE.parent / 'current_go'
    expected_go = json.loads((SOURCE / 'provenance.json').read_text())['go_source_hashes']
    if any(digest(go_source / name) != value for name, value in expected_go.items()):
        raise RuntimeError('Go 源码与发布版本不一致')
    shutil.copytree(SOURCE, root, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', 'data', 'outputs', 'cache'))
    for name in expected_go:
        target = root / 'current_go' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(go_source / name, target)
    processed = root / 'data/processed'
    processed.mkdir(parents=True)
    # A read-only input reference avoids duplicating the 3.62 GB container.
    (processed / 'unaligned.pkl').symlink_to(original)
    if args.pooled_dir:
        for name in ['pooled_v1.npz', 'folds_v1.json']:
            source = Path(args.pooled_dir) / name
            if digest(source) != EXPECTED[name]:
                raise RuntimeError('已恢复的池化缓存或分组 SHA-256 不匹配')
            shutil.copy2(source, processed / name)
    else:
        invoke(root, 'prepare_data.py')
    for name, value in EXPECTED.items():
        if digest(processed / name) != value:
            raise RuntimeError('输入准备后的 SHA-256 不匹配')
    write(root / 'reports/input_identity.json', EXPECTED)


def code_hashes(root):
    result = {}
    for name in ['scripts', 'vendor', 'protocols', 'current_go']:
        for path in sorted((root / name).rglob('*')):
            if path.is_file() and '__pycache__' not in str(path) and path.suffix != '.pyc':
                result[str(path.relative_to(root))] = digest(path)
    for name in ['reproduce.py', 'provenance.json', 'requirements-lock.txt']:
        result[name] = digest(root / name)
    return result


def freeze(args, root):
    snapshot = root / 'snapshots' / args.run_id
    if snapshot.exists() or (root / 'outputs' / args.run_id).exists():
        raise RuntimeError('运行编号已存在，请使用新的编号')
    cfg = json.loads((root / 'protocols' / (RUNS[args.condition] + '.json')).read_text())
    for package, version in cfg['environment']['packages'].items():
        if importlib.metadata.version(package) != version:
            raise RuntimeError('依赖版本与已验证环境不一致：' + package)
    cfg['run_id'] = args.run_id
    cfg['status'] = 'frozen'
    cfg['created_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    cfg['reproduction_of'] = RUNS[args.condition]
    cfg['environment'].update({'python': platform.python_version(),
                               'platform': platform.platform(), 'machine': platform.machine()})
    cfg['source'] = {'binding': 'Portable reproduction; exact hashes replace historical operational source set',
                     'file_hashes': code_hashes(root)}
    if args.condition == 'ablation':
        if not args.source_run or not re.fullmatch(r'[A-Za-z0-9_-]+', args.source_run):
            raise RuntimeError('信息块实验需要合法的已验证上游运行编号')
        upstream = root / 'outputs' / args.source_run
        decision = json.loads((upstream / 'decision.json').read_text())
        validator = json.loads((upstream / 'validator.json').read_text())
        upstream_cfg = json.loads((upstream / 'parameters.json').read_text())
        snapshot_sha = digest(upstream / 'parameters.json')
        if (not decision.get('valid_result') or validator.get('status') != 'passed'
                or decision.get('parameter_snapshot_sha256') != snapshot_sha
                or validator.get('parameter_snapshot_sha256') != snapshot_sha
                or upstream_cfg.get('condition') != 'nested_source_comparison'):
            raise RuntimeError('信息块实验的上游结果没有通过源码绑定的完整验收')
        manifest = json.loads((upstream / 'manifest.json').read_text())
        for name, value in manifest['artifacts'].items():
            if digest(upstream / name) != value:
                raise RuntimeError('上游实验产物已被修改：' + name)
        link = root / 'data/upstream'
        if link.exists() or link.is_symlink():
            if link.resolve() != upstream.resolve():
                raise RuntimeError('信息块输入已指向另一个上游运行，请使用新的工作目录')
        else:
            link.symlink_to(upstream, target_is_directory=True)
        for artifact in cfg['dataset']['artifacts'].values():
            if artifact['path'].startswith('data/upstream/'):
                artifact['sha256'] = digest(root / artifact['path'])
        cfg['dataset']['upstream_parameter_snapshot_sha256'] = snapshot_sha
        cfg['dataset']['upstream_condition'] = upstream_cfg.get('reproduction_of', args.source_run)
    if args.condition == 'replay':
        if not args.source_run:
            raise RuntimeError('Go 回放需要已通过校验的上游运行编号')
        invoke(root, 'prepare_go_input.py', '--source-condition', root / 'outputs' / args.source_run)
        replay = json.loads((root / 'data/replay/manifest.json').read_text())
        cfg['dataset']['upstream_snapshot_sha256'] = replay['upstream_parameter_snapshot_sha256']
        cfg['dataset']['artifacts']['replay']['sha256'] = replay['sha256']
        cfg['dataset']['artifacts']['replay_manifest']['sha256'] = digest(root / 'data/replay/manifest.json')
        validation = 'outputs/' + args.source_run + '/validator.json'
        cfg['dataset']['artifacts']['upstream_validation'] = {
            'path': validation, 'sha256': digest(root / validation)}
        cache = root / 'cache'
        cache.mkdir(exist_ok=True)
        env = environment()
        env['GOCACHE'] = str(cache / 'go-build')
        subprocess.run(['go', 'build', '-trimpath', '-o', str(cache / 'current-go-replay'), './cmd/replay'],
                       cwd=root / 'current_go', env=env, check=True)
        cfg['models']['binary_sha256'] = digest(cache / 'current-go-replay')
        cfg['environment']['go_version'] = subprocess.check_output(['go', 'version'], text=True).strip()
    write(snapshot / 'parameters.json', cfg)
    write(snapshot / 'source_manifest.json', cfg['source'])
    with tarfile.open(snapshot / 'source.tar.gz', 'w:gz') as archive:
        for name in cfg['source']['file_hashes']:
            archive.add(root / name, arcname=name, recursive=False)


def check(root, cfg):
    for name, value in cfg['source']['file_hashes'].items():
        if digest(root / name) != value:
            raise RuntimeError('冻结源码哈希不匹配：' + name)
    for artifact in cfg['dataset']['artifacts'].values():
        if digest(root / artifact['path']) != artifact['sha256']:
            raise RuntimeError('冻结输入哈希不匹配：' + artifact['path'])


def execute(args, root):
    snapshot = root / 'snapshots' / args.run_id
    cfg = json.loads((snapshot / 'parameters.json').read_text())
    check(root, cfg)
    output = root / 'outputs' / args.run_id
    if args.command == 'run' and output.exists():
        raise RuntimeError('正式输出目录已存在，禁止覆盖或续跑')
    invoke(root, 'formal.py' if args.command == 'run' else 'validate.py',
           '--parameter-snapshot', snapshot / 'parameters.json', '--condition-dir', output)
    if args.command == 'validate':
        if not json.loads((output / 'decision.json').read_text())['valid_result']:
            raise RuntimeError('独立校验未通过')
        for name in ['parameters.json', 'source_manifest.json', 'source.tar.gz']:
            shutil.copy2(snapshot / name, output / name)
        write(output / 'snapshot_manifest.json', {'artifacts': {
            str(p.relative_to(output)): digest(p) for p in sorted(output.rglob('*'))
            if p.is_file() and p.name != 'snapshot_manifest.json'}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['init', 'freeze', 'run', 'validate'])
    parser.add_argument('--work-dir', required=True)
    parser.add_argument('--input')
    parser.add_argument('--pooled-dir')
    parser.add_argument('--go-source')
    parser.add_argument('--condition', choices=list(RUNS))
    parser.add_argument('--run-id')
    parser.add_argument('--source-run')
    args = parser.parse_args()
    root = Path(args.work_dir).resolve()
    if root == SOURCE or SOURCE in root.parents:
        raise RuntimeError('请在发布源码目录之外选择独立的复现工作目录')
    if args.command == 'init':
        if not args.input:
            raise RuntimeError('初始化需要提供处理后原始特征路径')
        init(args, root)
    else:
        if not args.run_id or not re.fullmatch(r'[A-Za-z0-9_-]+', args.run_id):
            raise RuntimeError('运行编号只能包含字母、数字、下划线和短横线')
        if args.command == 'freeze':
            if args.condition is None:
                raise RuntimeError('冻结参数需要指定条件')
            freeze(args, root)
        else:
            execute(args, root)
    print(json.dumps({'code': 0, 'message': '复现步骤完成', 'step': args.command}, ensure_ascii=False))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        message = '复现步骤失败：' + str(exc) if isinstance(exc, RuntimeError) else '复现步骤失败，已保留现有输出；请检查输入路径、依赖与子步骤日志'
        print(json.dumps({'code': 1, 'message': message}, ensure_ascii=False), file=sys.stderr)
        sys.exit(1)
