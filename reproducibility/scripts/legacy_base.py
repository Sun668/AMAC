"""Only definitions used by the supplementary runs, extracted unchanged from the historical source."""

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

SUBSETS = ("T", "A", "V", "TA", "TV", "AV", "TAV")
MODALITIES = ("T", "A", "V")

def source_group(value):
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return str(value).split("$_$", 1)[0]

def pool_modality(array):
    array = np.asarray(array, dtype=np.float32)
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    np.clip(array, -10000.0, 10000.0, out=array)
    return np.concatenate((array.mean(axis=1), array.std(axis=1)), axis=1).astype(np.float32)

def stable_transform(scaler, values):
    transformed = scaler.transform(values).astype(np.float32)
    transformed = np.nan_to_num(transformed, nan=0.0, posinf=20.0, neginf=-20.0)
    return np.clip(transformed, -20.0, 20.0)

def stable_linear_predict(model, values):
    values = np.asarray(values, dtype=np.float64)
    coefficients = np.asarray(model.coef_, dtype=np.float64)
    return np.einsum("ij,j->i", values, coefficients, optimize=False) + float(model.intercept_)

def build_subset_features(pooled, subset):
    return np.concatenate([pooled[m] for m in MODALITIES if m in subset], axis=1)

def grouped_ridge_predictions(train_pooled, valid_pooled, labels, groups, alpha, folds, solver):
    oof = {}
    valid = {}
    for subset in SUBSETS:
        x_train = build_subset_features(train_pooled, subset)
        x_valid = build_subset_features(valid_pooled, subset)
        subset_oof = np.empty(len(labels), dtype=np.float32)
        splitter = GroupKFold(n_splits=folds)
        for train_index, holdout_index in splitter.split(x_train, labels, groups):
            scaler = StandardScaler().fit(x_train[train_index])
            label_mean = float(np.mean(labels[train_index], dtype=np.float64))
            model = Ridge(alpha=alpha, solver=solver, fit_intercept=False).fit(stable_transform(scaler, x_train[train_index]).astype(np.float64), labels[train_index].astype(np.float64) - label_mean)
            subset_oof[holdout_index] = (stable_linear_predict(model, stable_transform(scaler, x_train[holdout_index])) + label_mean).astype(np.float32)
        scaler = StandardScaler().fit(x_train)
        label_mean = float(np.mean(labels, dtype=np.float64))
        model = Ridge(alpha=alpha, solver=solver, fit_intercept=False).fit(stable_transform(scaler, x_train).astype(np.float64), labels.astype(np.float64) - label_mean)
        oof[subset] = subset_oof
        valid[subset] = (stable_linear_predict(model, stable_transform(scaler, x_valid)) + label_mean).astype(np.float32)
        if not np.isfinite(oof[subset]).all() or not np.isfinite(valid[subset]).all():
            raise RuntimeError(f"{subset} 基础预测包含非有限值")
    return oof, valid

class DualHeadMLP(torch.nn.Module):
    def __init__(self, input_dim, hidden, dropout):
        super().__init__()
        self.network = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden[0]),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden[0], hidden[1]),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden[1], 2),
        )

    def forward(self, values):
        return self.network(values)
