"""独立核对信息块消融；不导入执行器的特征、选择器、指标或重采样实现。"""
import argparse
import hashlib
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
ORDERS = ('TAV', 'TVA', 'ATV', 'AVT', 'VTA', 'VAT')
BLOCKS = {
    'full': [0, 1, 8, 9, 10, 11, 12, 13, 14],
    'prediction': [0, 1, 12, 13, 14],
    'prediction_stage': [0, 1, 8, 12, 13, 14],
    'availability': [8, 9, 10, 11],
}
METRICS = ('E', 'R', 'C1', 'C2', 'Cs')


class ChineseArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise RuntimeError('命令行参数无效，请检查快照路径和输出目录参数')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for part in iter(lambda: handle.read(8388608), b''):
            h.update(part)
    return h.hexdigest()


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def equal(a, b, message):
    require(np.array_equal(a, b), message)


def close(a, b, message, tolerance=1e-10):
    if a is None or b is None:
        require(a is None and b is None, message)
    else:
        require(bool(np.allclose(a, b, rtol=0, atol=tolerance)), message)


def states(value):
    x = np.asarray(value)
    # The source arrays are float32: compare boundaries in the same dtype.
    return np.where(x < np.float32(-.1), -1, np.where(x > np.float32(.1), 1, 0)).astype(np.int8)


def reconstruct_pool(data, indices, upstream, pool):
    n = len(indices)
    z = np.empty((6 * n, 3), dtype=np.float32)
    for position, order in enumerate(ORDERS):
        for stage in range(3):
            subset = ''.join(m for m in 'TAV' if m in order[:stage + 1])
            raw = upstream[pool + '_' + subset]
            require(raw.shape == (n,), '上游预测长度与分组池不一致')
            z[position::6, stage] = raw
    ids = np.repeat(data['ids'][indices].astype(str), 6)
    orders = np.tile(ORDERS, n)
    gold = np.repeat(states(data['labels'][indices]), 6)
    candidate = states(z)
    x = np.zeros((6 * n, 2, 25), dtype=np.float32)
    x[:, :, 0] = z[:, :2]
    x[:, :, 1] = abs(z[:, :2])
    x[:, 1, 8] = .5
    for position, order in enumerate(ORDERS):
        for stage in range(2):
            for offset, modality in enumerate('TAV'):
                x[position::6, stage, 9 + offset] = modality in order[:stage + 1]
    for offset, label in enumerate((-1, 0, 1)):
        x[:, :, 12 + offset] = candidate[:, :2] == label
    target = (candidate[:, :2] == gold[:, None]).astype(np.float32)
    return {'ids': ids, 'orders': orders, 'gold': gold, 'z': z,
            'candidate': candidate, 'features': x.reshape(-1, 25),
            'targets': target.reshape(-1), 'candidate_correctness': target}


def masked_features(features, active):
    result = np.zeros(features.shape, dtype=np.float32)
    result[:, active] = features[:, active]
    return result


def reference_contract(candidates, probabilities, threshold, margin):
    candidates = np.asarray(candidates)
    probability = np.asarray(probabilities, dtype=np.float64)
    require(candidates.ndim == 2 and candidates.shape[1] == 3, '候选状态形状错误')
    require(probability.shape == (len(candidates), 2), '正确性分数形状错误')
    first = np.where(probability[:, 0] >= threshold, candidates[:, 0], -2)
    second = first.copy()
    empty = first == -2
    new = empty & (probability[:, 1] >= threshold)
    change = (~empty) & (candidates[:, 1] != first) & (probability[:, 1] >= threshold + margin)
    second[new | change] = candidates[new | change, 1]
    return np.column_stack((first, second, candidates[:, 2])).astype(np.int8)


def independent_components(commits, gold, terminal):
    c = np.asarray(commits)
    active = c != -2
    require(np.all(active[:, 2]), '终态承诺缺失')
    require(not np.any(active[:, 0] & ~active[:, 1]), '已暴露状态被撤销为未承诺')
    pre = active[:, :2]
    errors = np.logical_and(pre, c[:, :2] != np.asarray(gold)[:, None]).sum(axis=1)
    revisions = (active[:, 0] & (c[:, 0] != c[:, 1])).astype(int)
    revisions += (active[:, 1] & (c[:, 1] != c[:, 2])).astype(int)
    first_stage = 3 - active[:, 0].astype(int) - active[:, 1].astype(int)
    last_stage = first_stage.copy()
    last_stage[active[:, 0] & (c[:, 0] != c[:, 1])] = 2
    last_stage[active[:, 1] & (c[:, 1] != c[:, 2])] = 3
    return np.column_stack((pre.sum(axis=1), errors, revisions, active[:, 0], active[:, 1],
                            first_stage, c[:, 2] == terminal, c[:, 2] != gold, last_stage)).astype(float)


def summarize(values):
    s = np.sum(values, axis=0)
    n = len(values)
    present, incorrect, revisions = s[:3]
    e = float(incorrect / present) if present else None
    r, tf = float(revisions / n), float(s[5] / n)
    return {'paths': n, 'prefinal_commits': int(present), 'prefinal_errors': int(incorrect),
            'E': e, 'R': r, 'C1': float(s[3] / n), 'C2': float(s[4] / n),
            'Cs': float(present / (2 * n)), 'Tf': tf, 'terminal_identity': float(s[6] / n),
            'last_error': float(s[7] / n), 'last_decision_stage': float(s[8] / n),
            'U': e + .25 * r + .05 * (tf - 1) if e is not None else None,
            'reference_last_cost': float(s[7] / n + .25 * r + .05 * (s[8] / n - 1)),
            'Ro': float(revisions / np.sum(3 - values[:, 5])) if present else None}


def reference_selection(candidates, probabilities, thresholds, margins):
    """穷举选择池，单独计算选择所需量，避免复用执行器指标。"""
    best = None
    p = np.asarray(probabilities, dtype=np.float64)
    c0, c1, final = np.asarray(candidates).T
    for threshold in thresholds:
        has0 = p[:, 0] >= threshold
        held0 = np.where(has0, c0, -2)
        for margin in margins:
            if threshold + margin > 1 + 1e-12:
                continue
            take = ((~has0) & (p[:, 1] >= threshold)) | (has0 & (c1 != held0) & (p[:, 1] >= threshold + margin))
            held1 = np.where(take, c1, held0)
            has1 = held1 != -2
            coverage = float(np.mean(has1))
            if coverage < .9:
                continue
            present = int(has0.sum() + has1.sum())
            if not present:
                continue
            # Gold-independent terms are computed here; errors are filled by caller.
            yield float(threshold), float(margin), held0, held1, has0, has1


def verify_selected(pool, probabilities, selected, thresholds, margins):
    best = None
    gold = pool['gold']
    final = pool['candidate'][:, 2]
    for threshold, margin, held0, held1, has0, has1 in reference_selection(pool['candidate'], probabilities, thresholds, margins):
        denominator = int(has0.sum() + has1.sum())
        e = float(((has0 & (held0 != gold)).sum() + (has1 & (held1 != gold)).sum()) / denominator)
        r = float(np.mean((has0 & (held0 != held1)).astype(int) + (has1 & (held1 != final)).astype(int)))
        tf = float(np.mean(3 - has0.astype(int) - has1.astype(int)))
        c2 = float(np.mean(has1))
        key = (e + .25 * r + .05 * (tf - 1), abs(c2 - .9), e, r, -threshold, margin)
        if best is None or key < best[0]:
            best = (key, threshold, margin)
    require(best is not None, '独立选择器没有可行参数')
    close(selected['threshold'], best[1], '冻结阈值不是选择池的字典序最优值')
    close(selected['margin'], best[2], '冻结修订边际不是选择池的字典序最优值')
    calculated = summarize(independent_components(reference_contract(pool['candidate'], probabilities,
                                      selected['threshold'], selected['margin']), pool['gold'], final))
    for name, value in calculated.items():
        close(value, selected['selection_metrics'][name], '选择池指标不一致：' + name)


def proper_scores(probabilities, labels):
    p = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    require(len(p) == len(y) and len(p) > 0, '概率诊断样本数错误')
    require(np.isfinite(p).all() and np.all((p >= 0) & (p <= 1)), '概率诊断发现非法分数')
    require(np.all((y == 0) | (y == 1)), '候选正确性标签不是二元标签')
    clipped = np.clip(p, 1e-7, 1 - 1e-7)
    # The frozen numerical convention is float64 multiplication then floor.
    # Independent scalar truncation avoids the execution function's vectorized bins.
    edges = np.asarray([index / 10 for index in range(11)])
    membership = np.asarray([min(int(float(value) * 10), 9) for value in p])
    bins, ece = [], 0.
    for index in range(10):
        take = membership == index
        count = int(take.sum())
        predicted = float(p[take].mean()) if count else None
        accuracy = float(y[take].mean()) if count else None
        if count:
            ece += count / len(p) * abs(predicted - accuracy)
        bins.append({'lower': float(edges[index]), 'upper': float(edges[index + 1]),
                     'count': count, 'prediction_mean': predicted, 'accuracy': accuracy})
    return {'events': len(p), 'brier': float(np.mean((p - y) ** 2)),
            'log_loss': float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))),
            'ece10': float(ece), 'reliability_bins': bins}


def probability_diagnostics(probabilities, labels):
    p = np.asarray(probabilities)
    return {'all': proper_scores(p, labels),
            'stage1': proper_scores(p[:, 0], labels[:, 0]),
            'stage2': proper_scores(p[:, 1], labels[:, 1])}


def h0_forward(state, scaler, features, head=None):
    values = scaler.transform(features).astype(np.float32)
    values = np.nan_to_num(values, nan=0., posinf=20., neginf=-20.)
    values = np.clip(values, -20., 20.)
    x = torch.from_numpy(values)
    with torch.no_grad():
        x = torch.relu(torch.nn.functional.linear(x, state['network.0.weight'], state['network.0.bias']))
        x = torch.relu(torch.nn.functional.linear(x, state['network.3.weight'], state['network.3.bias']))
        x = torch.nn.functional.linear(x, state['network.6.weight'], state['network.6.bias'])
        if head is None:
            return x
        return torch.sigmoid(x)[:, head].numpy().reshape(-1, 2)


def compare_probability_record(actual, expected):
    for subset in ('all', 'stage1', 'stage2'):
        a, e = actual[subset], expected[subset]
        require(a['events'] == e['events'], '概率诊断事件数不一致')
        for name in ('brier', 'log_loss', 'ece10'):
            close(a[name], e[name], '概率诊断不一致：' + subset + '/' + name)
        require(len(a['reliability_bins']) == 10, '可靠性分桶数不是十')
        for a_bin, e_bin in zip(a['reliability_bins'], e['reliability_bins']):
            require(a_bin['count'] == e_bin['count'], '可靠性桶计数不一致')
            for name in ('lower', 'upper', 'prediction_mean', 'accuracy'):
                close(a_bin[name], e_bin[name], '可靠性桶记录不一致：' + name)


def bootstrap(values, groups, repetitions, seed):
    unique, group_index = np.unique(groups, return_inverse=True)
    counts = np.bincount(group_index, minlength=len(unique))
    weights = np.random.default_rng(seed).multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=repetitions)
    denominator = weights.dot(counts)
    draws = {}
    for name, v in values.items():
        # Sum independent per-path sufficient statistics within every source group.
        grouped = np.stack([v[:, group_index == group, :].sum(axis=1) for group in range(len(unique))], axis=1)
        totals = np.einsum('rg,sgd->rsd', weights, grouped, optimize=True)
        require(np.all(totals[:, :, 0] > 0), '重采样中出现零承诺分母')
        draws[name] = {'E': np.mean(totals[:, :, 1] / totals[:, :, 0], axis=1),
                       'R': np.mean(totals[:, :, 2] / denominator[:, None], axis=1),
                       'C1': np.mean(totals[:, :, 3] / denominator[:, None], axis=1),
                       'C2': np.mean(totals[:, :, 4] / denominator[:, None], axis=1),
                       'Cs': np.mean(totals[:, :, 0] / (2 * denominator[:, None]), axis=1)}
    return draws


def main():
    parser = ChineseArgumentParser(description=__doc__)
    parser.add_argument('--parameter-snapshot', required=True)
    parser.add_argument('--condition-dir', required=True)
    args = parser.parse_args()
    snapshot, out = Path(args.parameter_snapshot), Path(args.condition_dir)
    cfg = json.loads(snapshot.read_text())
    require(cfg.get('status') == 'frozen', '参数快照未冻结')
    digest = sha(snapshot)
    result = json.loads((out / 'result.json').read_text())
    manifest = json.loads((out / 'manifest.json').read_text())
    require(result['parameter_snapshot_sha256'] == digest == manifest['parameter_snapshot_sha256'], '结果未绑定冻结参数')
    for name, value in manifest['artifacts'].items():
        require(sha(out / name) == value, '输出产物哈希不一致：' + name)
    for name, value in cfg['source']['file_hashes'].items():
        require(sha(ROOT / name) == value, '冻结源码哈希不一致：' + name)
    for name, artifact in cfg['dataset']['artifacts'].items():
        require(sha(ROOT / artifact['path']) == artifact['sha256'], '冻结输入哈希不一致：' + name)
    actual_blocks = cfg['ablation']['blocks']
    if isinstance(actual_blocks, list):
        actual_blocks = {v['name']: v['active_indices'] for v in actual_blocks}
    actual_blocks = {k: v['active_indices'] if isinstance(v, dict) else v for k, v in actual_blocks.items()}
    require(actual_blocks == BLOCKS, '信息块与预定义坐标不同')
    seeds = cfg['randomness']['h0_seeds']
    require(seeds == [1, 12, 123, 1234, 12345], '模型种子改变')
    require(cfg['evaluation']['bootstrap_repetitions'] == 10000, '重采样次数改变')
    require(cfg['evaluation']['bootstrap_seed'] == 20261028, '重采样种子改变')
    require(cfg['evaluation']['calibration_bins'] == 10 and cfg['evaluation']['logloss_clip'] == 1e-7, '概率诊断定义改变')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = np.load(ROOT / 'data/processed/pooled_v1.npz', allow_pickle=False)
    folds = json.loads((ROOT / 'data/processed/folds_v1.json').read_text())['folds']
    upstream_root = ROOT / cfg['dataset'].get('upstream_path', 'data/upstream')
    collected, score_parts, label_parts, all_ids = {}, {}, [], []
    n_parameter_checks = n_feature_checks = n_model_score_checks = 0
    for fold in folds:
        f = fold['fold']
        folder = out / ('fold_' + str(f))
        require(json.loads((folder / 'pool_indices.json').read_text()) == fold, '记录的分组索引改变')
        gsets = {name: set(data['groups'][index]) for name, index in fold['pools'].items()}
        require(not any(gsets[a] & gsets[b] for a in gsets for b in gsets if a != b), '四个池之间存在来源组交叉')
        up = np.load(upstream_root / ('fold_' + str(f)) / 'upstream_predictions.npz', allow_pickle=False)
        pools = {name: reconstruct_pool(data, indices, up, name) for name, indices in fold['pools'].items()}
        output = np.load(folder / 'test_paths.npz', allow_pickle=False)
        scorefile = np.load(folder / 'pool_scores.npz', allow_pickle=False)
        scalers = np.load(folder / 'scalers.npz', allow_pickle=False)
        identities = json.loads((folder / 'feature_identity.json').read_text())
        selected = json.loads((folder / 'selected_parameters.json').read_text())
        test = pools['test']
        for name in ('ids', 'orders', 'gold', 'z', 'candidate_correctness'):
            equal(output[name], test[name], '测试路径或候选标签不一致：' + name)
        all_ids.extend(test['ids'].tolist())
        label_parts.append(test['candidate_correctness'])
        for block, active in BLOCKS.items():
            x = {name: masked_features(pool['features'], active) for name, pool in pools.items()}
            identity = identities[block]
            require(identity['active_indices'] == active, '特征身份记录的坐标不同')
            excluded = sorted(set(range(25)) - set(active))
            for name, values in x.items():
                require(np.all(values[:, excluded] == 0), '应屏蔽的信息泄漏到特征中')
                record = identity['pools'][name]
                require(record['shape'] == list(values.shape) and record['dtype'] == 'float32', '特征形状或类型不一致')
                require(record['feature_sha256'] == array_sha(values), '冻结特征字节身份不一致')
                require(record['target_sha256'] == array_sha(pools[name]['targets']), '冻结候选正确性目标不一致')
                n_feature_checks += 1
            fit_scaler = StandardScaler().fit(x['fit'])
            equal(scalers['H0_' + block + '_mean'], fit_scaler.mean_, 'H0 标准化均值没有仅拟合训练池')
            equal(scalers['H0_' + block + '_scale'], fit_scaler.scale_, 'H0 标准化尺度没有仅拟合训练池')
            saved = torch.load(folder / ('h0_' + block + '_models.pt'), map_location='cpu', weights_only=False)
            h0_components = []
            h0_scores = output['H0_' + block + '_scores']
            require(h0_scores.shape == (len(seeds), len(test['ids']), 2), 'H0 得分维度不一致')
            for index, seed in enumerate(seeds):
                entry = saved[str(seed)]
                equal(entry['scaler_mean'], fit_scaler.mean_, '检查点 H0 标准化均值不一致')
                equal(entry['scaler_scale'], fit_scaler.scale_, '检查点 H0 标准化尺度不一致')
                for pool_name in ('selection', 'test'):
                    independently_scored = h0_forward(entry['state_dict'], fit_scaler, x[pool_name], head=0)
                    recorded = scorefile['H0_' + block + '_' + pool_name + '_scores'][index]
                    equal(independently_scored, recorded, 'H0 选择或测试分数与独立加载不一致')
                    n_model_score_checks += 1
                equal(h0_scores[index], scorefile['H0_' + block + '_test_scores'][index], '两处 H0 测试分数不同')
                parameters = selected['H0_' + block + '_' + str(seed)]
                early_logits = h0_forward(entry['state_dict'], fit_scaler, x['early_stop'])
                early_target = torch.from_numpy(np.repeat(pools['early_stop']['targets'][:, None], 2, axis=1))
                with torch.no_grad():
                    early_loss = float(torch.nn.functional.binary_cross_entropy_with_logits(early_logits, early_target))
                close(parameters['training']['early_stop_loss'], early_loss, 'H0 早停损失与独立复算不同', tolerance=1e-7)
                require(0 <= parameters['training']['best_epoch'] < cfg['training']['epochs'], 'H0 早停轮次非法')
                verify_selected(pools['selection'], scorefile['H0_' + block + '_selection_scores'][index],
                                parameters, cfg['evaluation']['threshold_grid'], cfg['evaluation']['margin_grid'])
                n_parameter_checks += 1
                commits = reference_contract(test['candidate'], h0_scores[index], parameters['threshold'], parameters['margin'])
                equal(commits, output['H0_' + block + '_commits'][index], 'H0 承诺轨迹与独立参照不同')
                h0_components.append(independent_components(commits, test['gold'], test['candidate'][:, 2]))
            collected.setdefault('H0_' + block, []).append(np.asarray(h0_components))
            score_parts.setdefault('H0_' + block, []).append(h0_scores)
            lr_scaler = StandardScaler().fit(x['fit'][:, active])
            equal(scalers['LR_' + block + '_mean'], lr_scaler.mean_, 'LR 标准化均值不一致')
            equal(scalers['LR_' + block + '_scale'], lr_scaler.scale_, 'LR 标准化尺度不一致')
            with (folder / ('lr_' + block + '_model.pkl')).open('rb') as handle:
                saved_scaler, lr = pickle.load(handle)
            equal(saved_scaler.mean_, lr_scaler.mean_, '检查点 LR 标准化均值不一致')
            equal(saved_scaler.scale_, lr_scaler.scale_, '检查点 LR 标准化尺度不一致')
            for pool_name in ('selection', 'test'):
                independently_scored = expit(lr_scaler.transform(x[pool_name][:, active]).dot(lr.coef_[0]) + lr.intercept_[0]).reshape(-1, 2)
                close(independently_scored, scorefile['LR_' + block + '_' + pool_name + '_scores'], 'LR 分数与独立加载不一致', tolerance=1e-12)
                n_model_score_checks += 1
            parameters = selected['LR_' + block]
            verify_selected(pools['selection'], scorefile['LR_' + block + '_selection_scores'],
                            parameters, cfg['evaluation']['threshold_grid'], cfg['evaluation']['margin_grid'])
            n_parameter_checks += 1
            lr_scores = output['LR_' + block + '_scores']
            equal(lr_scores, scorefile['LR_' + block + '_test_scores'], '两处 LR 测试分数不同')
            commits = reference_contract(test['candidate'], lr_scores, parameters['threshold'], parameters['margin'])
            equal(commits, output['LR_' + block + '_commits'], 'LR 承诺轨迹与独立参照不同')
            collected.setdefault('LR_' + block, []).append(independent_components(commits, test['gold'], test['candidate'][:, 2])[None])
            score_parts.setdefault('LR_' + block, []).append(lr_scores[None])
        for method in ('H0', 'LR'):
            values = []
            for index, seed in enumerate(seeds if method == 'H0' else [None]):
                key = method + '_full_zero_margin' + ('_' + str(seed) if seed is not None else '')
                parameters = selected[key]
                require(parameters['margin'] == 0., '零修订边际对照的边际不为零')
                score = scorefile[method + '_full_selection_scores'][index] if method == 'H0' else scorefile[method + '_full_selection_scores']
                verify_selected(pools['selection'], score, parameters, cfg['evaluation']['threshold_grid'], [0.])
                n_parameter_checks += 1
                score = output[method + '_full_scores'][index] if method == 'H0' else output[method + '_full_scores']
                commits = reference_contract(test['candidate'], score, parameters['threshold'], 0.)
                recorded = output[method + '_full_zero_margin_commits'][index] if method == 'H0' else output[method + '_full_zero_margin_commits']
                equal(commits, recorded, '零修订边际对照轨迹不一致')
                values.append(independent_components(commits, test['gold'], test['candidate'][:, 2]))
            collected.setdefault(method + '_full_zero_margin', []).append(np.asarray(values))
        original = np.load(upstream_root / ('fold_' + str(f)) / 'test_paths.npz', allow_pickle=False)
        prior_selected = json.loads((upstream_root / ('fold_' + str(f)) / 'selected_parameters.json').read_text())
        for method in ('H0', 'LR'):
            equal(output[method + '_full_scores'], original[method + '_scores'], '完整信息块分数没有逐位恢复原条件')
            equal(output[method + '_full_commits'], original[method + '_commits'], '完整信息块承诺没有逐位恢复原条件')
            for seed in seeds if method == 'H0' else [None]:
                new_name = method + '_full' + ('_' + str(seed) if seed is not None else '')
                old_name = method + ('_' + str(seed) if seed is not None else '')
                for name in ('threshold', 'margin', 'selection_metrics'):
                    require(selected[new_name][name] == prior_selected[old_name][name], '完整信息块选择结果没有恢复原条件')
    require(len(all_ids) == 6 * len(data['ids']) and set(all_ids) == set(data['ids']), '外层测试覆盖不完整')
    values = {name: np.concatenate(parts, axis=1) for name, parts in collected.items()}
    require(set(result['conditions']) == set(values), '结果中的策略集合与执行协议不同')
    for name, arrays in values.items():
        entry = result['conditions'][name]
        expected_seeds = [summarize(v) for v in arrays]
        require(len(expected_seeds) == len(entry['seeds']), '指标中的种子数量错误')
        for actual, expected in zip(entry['seeds'], expected_seeds):
            for metric, value in expected.items():
                close(actual[metric], value, '策略指标不一致：' + name + '/' + metric)
        for metric in entry['mean']:
            raw = [v[metric] for v in expected_seeds]
            expected = np.mean(raw) if all(v is not None for v in raw) else None
            close(entry['mean'][metric], expected, '平均策略指标不一致：' + name + '/' + metric)
            expected_std = float(np.std(raw, ddof=1)) if expected is not None and len(raw) > 1 else None
            close(entry['std'][metric], expected_std, '策略指标标准差不一致：' + name + '/' + metric)
        require(all(v['terminal_identity'] == 1. for v in expected_seeds), '终态身份不一致')
        if name.endswith('_zero_margin'):
            require(entry['probability_score_source'] == name.replace('_zero_margin', ''), '零边际策略的得分来源错误')
    labels = np.concatenate(label_parts, axis=0)
    require(set(result['probability_diagnostics']) == set(score_parts), '概率诊断的策略集合不同')
    for name, parts in score_parts.items():
        scores = np.concatenate(parts, axis=1)
        expected = [probability_diagnostics(seed_score, labels) for seed_score in scores]
        recorded = result['probability_diagnostics'][name]
        require(len(recorded['seeds']) == len(expected), '概率诊断种子数量错误')
        for actual, ref in zip(recorded['seeds'], expected):
            compare_probability_record(actual, ref)
        for subset in ('all', 'stage1', 'stage2'):
            for metric in ('brier', 'log_loss', 'ece10'):
                vals = [v[subset][metric] for v in expected]
                close(recorded['mean'][subset][metric], float(np.mean(vals)), '平均概率诊断不一致')
                expected_std = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
                close(recorded['std'][subset][metric], expected_std, '概率诊断标准差不一致')
    groups = np.asarray([value.split('$_$')[0] for value in all_ids])
    require(result['sample_count'] == len(data['ids']) and result['paths'] == len(all_ids), '结果样本总数错误')
    require(result['source_groups'] == len(set(groups)), '结果来源组总数错误')
    require(result['bootstrap']['repetitions'] == cfg['evaluation']['bootstrap_repetitions'], '结果重采样次数记录错误')
    require(result['bootstrap']['seed'] == cfg['evaluation']['bootstrap_seed'], '结果重采样种子记录错误')
    diagnostic_protocol = result['probability_diagnostic_protocol']
    require(diagnostic_protocol['fixed_bins'] == 10 and diagnostic_protocol['logloss_clipping'] == 1e-7, '结果概率诊断定义错误')
    require(diagnostic_protocol['posthoc_probability_mapping'] is False, '结果误报为独立概率校准映射')
    draws = bootstrap(values, groups, cfg['evaluation']['bootstrap_repetitions'], cfg['evaluation'].get('bootstrap_seed', 20261028))
    expected_contrasts = {left + '-' + right for left, right in cfg['evaluation']['contrasts']}
    require(set(result['paired_source_group_differences']) == expected_contrasts, '实际比较集合与冻结列表不同')
    for name, contrast in result['paired_source_group_differences'].items():
        left, right = name.split('-', 1)
        for metric in METRICS:
            estimate = result['conditions'][left]['mean'][metric] - result['conditions'][right]['mean'][metric]
            ci = np.quantile(draws[left][metric] - draws[right][metric], [.025, .975])
            close(contrast[metric]['estimate'], estimate, '对照差值方向不一致')
            close(contrast[metric]['ci95'], ci, '来源组区间不一致')
        gaps = {metric: result['conditions'][left]['mean'][metric] - result['conditions'][right]['mean'][metric] for metric in ('C1', 'C2', 'Cs')}
        for metric, value in gaps.items():
            close(contrast['coverage_gaps'][metric], value, '暴露差值记录不一致')
        if 'matched_exposure' in contrast:
            require(contrast['matched_exposure'] == all(abs(v) <= cfg['evaluation']['matched_exposure_tolerance'] for v in gaps.values()), '暴露匹配判断不一致')
        require(contrast['primary'] == (name == cfg['evaluation']['primary_contrast']), '主次比较标记不一致')
    primary = result['paired_source_group_differences']['H0_prediction-H0_full']['E']
    report = {'status': 'passed', 'parameter_snapshot_sha256': digest, 'errors': [],
              'checks': {'source_input_output_hashes': True, 'all_four_pools_group_disjoint': True,
                         'all_clips_six_orders_once': True, 'independent_visible_features_and_targets': True,
                         'excluded_information_zero_before_scaling': True, 'fit_only_scaler_identity': True,
                         'independent_saved_model_inference': True, 'independent_exhaustive_selection': True,
                         'independent_contract_metrics': True, 'candidate_probability_diagnostics': True,
                         'independent_source_group_bootstrap': True, 'full_condition_bit_identical_to_source': True,
                         'forced_terminal_identity': True},
              'feature_pool_checks': n_feature_checks, 'parameter_optimum_checks': n_parameter_checks,
              'model_score_checks': n_model_score_checks, 'paths': len(all_ids), 'groups': len(set(groups)),
              'scope': '回顾性固定上游预测的信息块策略消融及候选正确性诊断；负结果有效，不提供因果归因或概率校准保证'}
    write_json(out / 'validator.json', report)
    write_json(out / 'decision.json', {'status': 'completed_valid', 'valid_result': True,
               'parameter_snapshot_sha256': digest,
               'primary_full_benefit_observed': primary['estimate'] > 0 and primary['ci95'][0] > 0,
               'negative_result_is_valid': True, 'scope': report['scope']})
    print(json.dumps({'code': 0, 'message': '信息块消融的独立校验通过', 'paths': len(all_ids)}, ensure_ascii=False))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        detail = str(exc)
        message = detail if isinstance(exc, RuntimeError) and re.search(r'[\u4e00-\u9fff]', detail) else '独立校验失败，请检查输入路径、依赖和日志'
        print(json.dumps({'code': 1, 'message': message}, ensure_ascii=False), file=sys.stderr)
        sys.exit(1)
