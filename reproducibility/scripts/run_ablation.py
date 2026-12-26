"""Run the frozen, retrospective information-block study.

Required configuration follows the nested-source protocol plus:
  dataset.artifacts: pooled, folds, upstream_fold_0 ... upstream_fold_4;
  ablation.blocks: name -> ordered coordinate list (full/prediction/
      prediction_stage/availability);
  evaluation: threshold_grid, margin_grid, bootstrap_repetitions,
      bootstrap_seed, calibration_bins, logloss_clip,
      matched_exposure_tolerance, primary_contrast, contrasts (left/right pairs).

H0 is evaluated member by member. Probability diagnostics concern the current
candidate at all preterminal observations; they do not concern retained states,
an ensemble of member scores, or an independently calibrated model.
"""
import argparse
import hashlib
import json
import pickle
import resource
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common import (
    ROOT, aggregate_components, base_module, components, contract,
    event_features, select_contract, sha, states, trajectories,
    write_json,
)
from run_nested import h0_scores, train_h0


EXPECTED_BLOCKS = {
    'full': [0, 1, 8, 9, 10, 11, 12, 13, 14],
    'prediction': [0, 1, 12, 13, 14],
    'prediction_stage': [0, 1, 8, 12, 13, 14],
    'availability': [8, 9, 10, 11],
}
METRIC_FIELDS = ('E', 'R', 'C1', 'C2', 'Cs')


class ChineseArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise RuntimeError('命令参数不完整或无效，请检查快照路径和输出目录选项')


def array_sha(values):
    """Hash exact dtype/shape-known matrix bytes, without serialization noise."""
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def apply_block(features, active_indices):
    values = np.zeros(np.asarray(features).shape, dtype=np.float32)
    values[:, active_indices] = np.asarray(features, dtype=np.float32)[:, active_indices]
    return values


def probability_diagnostics(scores, target, bins, clipping):
    probability = np.asarray(scores, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    if probability.shape != target.shape or not len(target):
        raise RuntimeError('概率诊断的分数和目标形状不一致或为空')
    if (not np.isfinite(probability).all() or np.any(probability < 0)
            or np.any(probability > 1) or not np.isin(target, [0, 1]).all()):
        raise RuntimeError('概率诊断存在非法分数或二元目标')
    bounded = np.clip(probability, clipping, 1 - clipping)
    index = np.minimum(np.floor(probability * bins).astype(int), bins - 1)
    records = []
    calibration_error = 0.0
    for bucket in range(bins):
        mask = index == bucket
        count = int(mask.sum())
        prediction_mean = float(probability[mask].mean()) if count else None
        accuracy = float(target[mask].mean()) if count else None
        if count:
            calibration_error += count / len(target) * abs(prediction_mean - accuracy)
        records.append({
            'lower': bucket / bins, 'upper': (bucket + 1) / bins,
            'count': count, 'prediction_mean': prediction_mean, 'accuracy': accuracy,
        })
    return {
        'events': len(target),
        'brier': float(np.mean((probability - target) ** 2)),
        'log_loss': float(-np.mean(target * np.log(bounded)
                                    + (1 - target) * np.log(1 - bounded))),
        'ece10': float(calibration_error),
        'reliability_bins': records,
    }


def summarize_probabilities(scores_by_fold, targets_by_fold, seed_ids, bins, clipping):
    """Compute each trained member's diagnostics, then average scalar scores."""
    values = np.concatenate(scores_by_fold, axis=1)
    target = np.concatenate(targets_by_fold, axis=0)
    members = []
    for member in values:
        members.append({
            'all': probability_diagnostics(member, target, bins, clipping),
            'stage1': probability_diagnostics(member[:, 0], target[:, 0], bins, clipping),
            'stage2': probability_diagnostics(member[:, 1], target[:, 1], bins, clipping),
        })
    result = {'seed_ids': list(seed_ids), 'seeds': members, 'mean': {}, 'std': {}}
    for stage in ('all', 'stage1', 'stage2'):
        result['mean'][stage] = {}
        result['std'][stage] = {}
        for field in ('brier', 'log_loss', 'ece10'):
            scalars = [member[stage][field] for member in members]
            result['mean'][stage][field] = float(np.mean(scalars))
            result['std'][stage][field] = (float(np.std(scalars, ddof=1))
                                           if len(scalars) > 1 else None)
    return result


def summarize_conditions(arrays, blocks, seeds, evaluation):
    """Shared source-group resamples preserve every clip/order and seed member."""
    ids = np.concatenate([row['ids'] for row in arrays])
    groups = np.asarray([value.split('$_$')[0] for value in ids])
    unique_groups = sorted(set(groups))
    group_index = np.asarray([unique_groups.index(group) for group in groups])
    reference_states = [states(row['z'][:, 2]) for row in arrays]
    methods = [family + '_' + block for block in blocks for family in ('H0', 'LR')]
    methods += ['H0_full_zero_margin', 'LR_full_zero_margin']
    seed_ids = {method: seeds if method.startswith('H0_') else [0] for method in methods}
    components_by_method = {}
    conditions = {}
    for method in methods:
        member_values = []
        for member_index in range(len(seed_ids[method])):
            parts = []
            for row, terminal in zip(arrays, reference_states):
                trace = row[method + '_commits']
                if method.startswith('H0_'):
                    trace = trace[member_index]
                parts.append(components(trace, row['gold'], terminal))
            member_values.append(np.concatenate(parts))
        values = np.asarray(member_values)
        components_by_method[method] = values
        scalar_records = [aggregate_components(member) for member in values]
        condition = {
            'seed_ids': seed_ids[method], 'seeds': scalar_records,
            'mean': {}, 'std': {},
        }
        for field in scalar_records[0]:
            if field == 'paths':
                continue
            scalars = [member[field] for member in scalar_records]
            if any(value is None for value in scalars):
                condition['mean'][field] = None
                condition['std'][field] = None
            else:
                condition['mean'][field] = float(np.mean(scalars))
                condition['std'][field] = (float(np.std(scalars, ddof=1))
                                             if len(scalars) > 1 else None)
        if method.endswith('_zero_margin'):
            condition['probability_score_source'] = method.replace('_zero_margin', '')
        conditions[method] = condition

    repetitions = evaluation['bootstrap_repetitions']
    rng = np.random.default_rng(evaluation['bootstrap_seed'])
    weights = rng.multinomial(len(unique_groups), np.full(len(unique_groups),
                                                        1 / len(unique_groups)),
                              size=repetitions)
    counts = weights @ np.bincount(group_index, minlength=len(unique_groups))
    bootstraps = {}
    for method, values in components_by_method.items():
        grouped = np.zeros((len(values), len(unique_groups), 9), dtype=np.float64)
        for member_index, member in enumerate(values):
            np.add.at(grouped[member_index], group_index, member)
        totals = np.einsum('bg,sgd->bsd', weights, grouped, optimize=True)
        if np.any(totals[:, :, 0] == 0):
            raise RuntimeError('来源组重采样出现零承诺分母')
        bootstraps[method] = {
            'E': np.mean(totals[:, :, 1] / totals[:, :, 0], axis=1),
            'R': np.mean(totals[:, :, 2] / counts[:, None], axis=1),
            'C1': np.mean(totals[:, :, 3] / counts[:, None], axis=1),
            'C2': np.mean(totals[:, :, 4] / counts[:, None], axis=1),
            'Cs': np.mean(totals[:, :, 0] / (2 * counts[:, None]), axis=1),
        }
    differences = {}
    for left, right in evaluation['contrasts']:
        name = left + '-' + right
        difference = {}
        for field in METRIC_FIELDS:
            point = conditions[left]['mean'][field] - conditions[right]['mean'][field]
            interval = np.quantile(bootstraps[left][field] - bootstraps[right][field],
                                   [.025, .975])
            difference[field] = {'estimate': point, 'ci95': interval.tolist()}
        difference['coverage_gaps'] = {field: difference[field]['estimate']
                                       for field in ('C1', 'C2', 'Cs')}
        difference['matched_exposure'] = all(
            abs(gap) <= evaluation['matched_exposure_tolerance']
            for gap in difference['coverage_gaps'].values())
        difference['primary'] = name == evaluation['primary_contrast']
        differences[name] = difference

    probabilities = {}
    targets = [row['candidate_correctness'] for row in arrays]
    for block in blocks:
        for family in ('H0', 'LR'):
            name = family + '_' + block
            scores = [row[name + '_scores'] if family == 'H0'
                      else row[name + '_scores'][None] for row in arrays]
            probabilities[name] = summarize_probabilities(
                scores, targets, seed_ids[name], evaluation['calibration_bins'],
                evaluation['logloss_clip'])

    return {
        'sample_count': len(set(ids)), 'paths': len(ids),
        'source_groups': len(unique_groups),
        'conditions': conditions,
        'probability_diagnostics': probabilities,
        'paired_source_group_differences': differences,
        'bootstrap': {
            'repetitions': repetitions, 'seed': evaluation['bootstrap_seed'],
            'unit': 'source-ID-prefix group; all clips and six orders retained',
            'primary_contrast': evaluation['primary_contrast'] + ' E',
            'secondary_scope': 'Remaining intervals are nominal descriptive contrasts',
            'inference_scope': 'Conditional on fitted models and fixed upstream predictions',
        },
        'probability_diagnostic_protocol': {
            'events': 'Every preterminal candidate, including uncommitted observations',
            'seed_aggregation': 'Scalar proper scores averaged over individual H0 members; no score ensemble',
            'fixed_bins': evaluation['calibration_bins'],
            'logloss_clipping': evaluation['logloss_clip'],
            'posthoc_probability_mapping': False,
        },
    }


def peak_rss_bytes():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == 'darwin' else peak * 1024)


def validate_configuration(cfg):
    blocks = {key: list(value) for key, value in cfg['ablation']['blocks'].items()}
    if blocks != EXPECTED_BLOCKS:
        raise RuntimeError('冻结的信息块定义与本实验协议不一致')
    evaluation = cfg['evaluation']
    if evaluation['calibration_bins'] != 10 or evaluation['logloss_clip'] != 1e-7:
        raise RuntimeError('概率诊断分桶或截断设置与协议不一致')
    if evaluation['primary_contrast'] != 'H0_prediction-H0_full':
        raise RuntimeError('主比较与冻结的信息块协议不一致')
    if cfg['randomness']['h0_seeds'] != [1, 12, 123, 1234, 12345]:
        raise RuntimeError('正确性模型种子与原分组实验不一致')
    required = ['threshold_grid', 'margin_grid', 'bootstrap_repetitions',
                'bootstrap_seed', 'matched_exposure_tolerance', 'contrasts']
    if any(key not in evaluation for key in required):
        raise RuntimeError('冻结评价参数不完整')
    if evaluation['threshold_grid'] != [round(value / 100, 2) for value in range(101)]:
        raise RuntimeError('阈值搜索网格与原分组实验不一致')
    if evaluation['margin_grid'] != [round(value / 20, 2) for value in range(7)]:
        raise RuntimeError('修订余量搜索网格与原分组实验不一致')
    if evaluation['bootstrap_repetitions'] != 10000:
        raise RuntimeError('来源组重采样次数与冻结协议不一致')
    if ['H0_prediction', 'H0_full'] not in evaluation['contrasts']:
        raise RuntimeError('冻结比较列表未包含主比较')
    return blocks


def main():
    parser = ChineseArgumentParser(description=__doc__)
    parser.add_argument('--parameter-snapshot', required=True)
    parser.add_argument('--condition-dir', required=True)
    args = parser.parse_args()
    snapshot = Path(args.parameter_snapshot).resolve()
    cfg = json.loads(snapshot.read_text())
    blocks = validate_configuration(cfg)
    output = Path(args.condition_dir).resolve()
    if output.exists():
        raise RuntimeError('正式输出目录已存在，禁止覆盖或续跑')
    if cfg.get('status') != 'frozen':
        raise RuntimeError('运行参数尚未冻结')
    for name, expected in cfg['source']['file_hashes'].items():
        if sha(ROOT / name) != expected:
            raise RuntimeError('冻结源码哈希不一致：' + name)
    for name, item in cfg['dataset']['artifacts'].items():
        if sha(ROOT / item['path']) != item['sha256']:
            raise RuntimeError('冻结输入哈希不一致：' + name)

    output.mkdir(parents=True)
    started = time.monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    def enforce_limit(*unused):
        raise RuntimeError('实验达到冻结时间上限')

    signal.signal(signal.SIGALRM, enforce_limit)
    signal.alarm(cfg['resources']['max_wall_seconds'])

    def progress(message, **extra):
        elapsed = time.monotonic() - started
        if elapsed > cfg['resources']['max_wall_seconds']:
            raise RuntimeError('实验达到冻结时间上限')
        if peak_rss_bytes() > cfg['resources']['max_process_rss_bytes']:
            raise RuntimeError('实验达到冻结内存上限')
        write_json(output / 'progress.json', {'stage': message,
                                              'elapsed_seconds': elapsed, **extra})
        print(json.dumps({'code': 0, 'message': message, **extra}, ensure_ascii=False),
              flush=True)

    data = np.load(ROOT / cfg['dataset']['artifacts']['pooled']['path'], allow_pickle=False)
    folds = json.loads((ROOT / cfg['dataset']['artifacts']['folds']['path']).read_text())['folds']
    base = base_module()
    seeds = cfg['randomness']['h0_seeds']
    thresholds = cfg['evaluation']['threshold_grid']
    margins = cfg['evaluation']['margin_grid']
    arrays = []
    for fold in folds:
        number = fold['fold']
        folder = output / ('fold_' + str(number))
        folder.mkdir()
        pools = {key: np.asarray(value, dtype=int) for key, value in fold['pools'].items()}
        group_sets = {key: set(data['groups'][index]) for key, index in pools.items()}
        if any(group_sets[left] & group_sets[right] for left in pools for right in pools
               if left != right):
            raise RuntimeError('拟合、早停、选择和测试来源组不互斥')
        upstream_artifact = cfg['dataset']['artifacts']['upstream_fold_' + str(number)]
        upstream_path = ROOT / upstream_artifact['path']
        upstream = np.load(upstream_path, allow_pickle=False)
        predictions = {
            pool: {subset: upstream[pool + '_' + subset]
                   for subset in ('T', 'A', 'V', 'TA', 'TV', 'AV', 'TAV')}
            for pool in pools
        }
        paths = {}
        for pool, index in pools.items():
            if any(len(value) != len(index) for value in predictions[pool].values()):
                raise RuntimeError('上游预测样本数与冻结池索引不一致')
            if not all(np.isfinite(value).all() for value in predictions[pool].values()):
                raise RuntimeError('上游预测包含非有限值')
            paths[pool] = trajectories(data['ids'][index], data['labels'][index],
                                       predictions[pool])
        original_features = {pool: event_features(row) for pool, row in paths.items()}
        targets = {
            pool: (states(row['z'][:, :2]) == row['gold'][:, None]).astype(np.float32).reshape(-1)
            for pool, row in paths.items()
        }
        test = paths['test']
        row = {key: value for key, value in test.items()}
        row['candidate_correctness'] = targets['test'].reshape(-1, 2)
        selected = {}
        pool_scores = {}
        scaler_records = {}
        identities = {}
        for block, active_indices in blocks.items():
            features = {pool: apply_block(value, active_indices)
                        for pool, value in original_features.items()}
            identities[block] = {
                'active_indices': active_indices,
                'pools': {pool: {'shape': list(value.shape), 'dtype': str(value.dtype),
                                 'feature_sha256': array_sha(value),
                                 'target_sha256': array_sha(targets[pool])}
                          for pool, value in features.items()},
            }
            checkpoints = {}
            member_scores = {'selection': [], 'test': []}
            member_commits = []
            zero_margin_commits = []
            for seed in seeds:
                progress('拟合信息块正确性模型', fold=number, block=block, seed=seed)
                model, scaler, training = train_h0(
                    base, features['fit'], targets['fit'], features['early_stop'],
                    targets['early_stop'], seed, cfg['training'])
                selection_score = h0_scores(base, model, scaler, features['selection'])
                choice = select_contract(paths['selection'], selection_score, thresholds, margins)
                score = h0_scores(base, model, scaler, features['test'])
                member_scores['selection'].append(selection_score)
                member_scores['test'].append(score)
                member_commits.append(contract(states(test['z']), score,
                                                choice['threshold'], choice['margin']))
                selected['H0_' + block + '_' + str(seed)] = {**choice, 'training': training}
                checkpoints[str(seed)] = {
                    'state_dict': model.state_dict(), 'scaler_mean': scaler.mean_,
                    'scaler_scale': scaler.scale_, 'training': training,
                }
                mean_key, scale_key = 'H0_' + block + '_mean', 'H0_' + block + '_scale'
                if mean_key in scaler_records:
                    if (not np.array_equal(scaler_records[mean_key], scaler.mean_)
                            or not np.array_equal(scaler_records[scale_key], scaler.scale_)):
                        raise RuntimeError('相同拟合特征的种子成员标准化参数不一致')
                else:
                    scaler_records[mean_key] = scaler.mean_
                    scaler_records[scale_key] = scaler.scale_
                if block == 'full':
                    zero = select_contract(paths['selection'], selection_score, thresholds, [0.0])
                    selected['H0_full_zero_margin_' + str(seed)] = zero
                    zero_margin_commits.append(contract(states(test['z']), score,
                                                        zero['threshold'], zero['margin']))
            row['H0_' + block + '_scores'] = np.asarray(member_scores['test'])
            row['H0_' + block + '_commits'] = np.asarray(member_commits)
            if block == 'full':
                row['H0_full_zero_margin_commits'] = np.asarray(zero_margin_commits)
            for pool, value in member_scores.items():
                pool_scores['H0_' + block + '_' + pool + '_scores'] = np.asarray(value)
            torch.save(checkpoints, folder / ('h0_' + block + '_models.pt'))

            lr_scaler = StandardScaler().fit(features['fit'][:, active_indices])
            lr_model = LogisticRegression(C=1, max_iter=2000, random_state=0).fit(
                lr_scaler.transform(features['fit'][:, active_indices]), targets['fit'])
            selection_score = lr_model.predict_proba(
                lr_scaler.transform(features['selection'][:, active_indices]))[:, 1].reshape(-1, 2)
            score = lr_model.predict_proba(
                lr_scaler.transform(features['test'][:, active_indices]))[:, 1].reshape(-1, 2)
            choice = select_contract(paths['selection'], selection_score, thresholds, margins)
            selected['LR_' + block] = choice
            row['LR_' + block + '_scores'] = score
            row['LR_' + block + '_commits'] = contract(states(test['z']), score,
                                                       choice['threshold'], choice['margin'])
            pool_scores['LR_' + block + '_selection_scores'] = selection_score
            pool_scores['LR_' + block + '_test_scores'] = score
            scaler_records['LR_' + block + '_mean'] = lr_scaler.mean_
            scaler_records['LR_' + block + '_scale'] = lr_scaler.scale_
            with (folder / ('lr_' + block + '_model.pkl')).open('wb') as handle:
                pickle.dump((lr_scaler, lr_model), handle, protocol=4)
            if block == 'full':
                zero = select_contract(paths['selection'], selection_score, thresholds, [0.0])
                selected['LR_full_zero_margin'] = zero
                row['LR_full_zero_margin_commits'] = contract(states(test['z']), score,
                                                              zero['threshold'], zero['margin'])
            progress('单个信息块完成', fold=number, block=block)
        np.savez_compressed(folder / 'test_paths.npz', **row)
        np.savez_compressed(folder / 'pool_scores.npz', **pool_scores)
        np.savez_compressed(folder / 'scalers.npz', **scaler_records)
        write_json(folder / 'feature_identity.json', identities)
        write_json(folder / 'selected_parameters.json', selected)
        write_json(folder / 'pool_indices.json', fold)
        write_json(folder / 'upstream_identity.json', {
            'path': upstream_artifact['path'], 'sha256': sha(upstream_path),
            'kind': 'Unchanged previously validated fitting-pool OOF and held-out predictions',
        })
        arrays.append(row)
        progress('单折信息块实验完成', fold=number)
    summary = summarize_conditions(arrays, blocks, seeds, cfg['evaluation'])
    summary.update({
        'schema': 'amac-information-block-ablation-v1',
        'status': 'completed_unvalidated', 'run_id': cfg['run_id'],
        'parameter_snapshot_sha256': sha(snapshot), 'external_api_usd': 0,
        'elapsed_seconds': time.monotonic() - started,
        'peak_rss_bytes': peak_rss_bytes(),
        'scope': 'Retrospective information-block and zero-margin policy comparisons under fixed upstream predictions; no causal feature attribution, risk guarantee or new independent test.',
    })
    write_json(output / 'result.json', summary)
    progress('信息块实验执行完成，等待独立校验')
    write_json(output / 'manifest.json', {
        'parameter_snapshot_sha256': sha(snapshot),
        'artifacts': {str(path.relative_to(output)): sha(path)
                      for path in output.rglob('*') if path.is_file()},
    })
    signal.alarm(0)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(json.dumps({'code': 1, 'message': '信息块实验执行失败，已保留现有输出',
                          'exception_type': type(exc).__name__}, ensure_ascii=False),
              file=sys.stderr)
        sys.exit(1)
