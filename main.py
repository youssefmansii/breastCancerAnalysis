"""
Breast Cancer Risk Analytics - Improved ML Backend

Uses all 30 WDBC features, stratified evaluation, standard scaling, L2
regularization, class weighting, correlated-feature filtering, and model
metadata for the React dashboard.

Run:  python main.py
Test: python main.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any



APP_TITLE = "Breast Cancer Risk Analytics"
MODEL_VERSION = "wdbc-logistic-v3"
DATASET_PATH = Path(__file__).with_name("wdbc.data")
HOST, PORT = "127.0.0.1", 8000
CORRELATION_THRESHOLD = 0.95

_MEASUREMENTS = [
    "radius",
    "texture",
    "perimeter",
    "area",
    "smoothness",
    "compactness",
    "concavity",
    "concave_points",
    "symmetry",
    "fractal_dimension",
]

FEATURE_KEYS: list[str] = (
    [f"{m}_mean" for m in _MEASUREMENTS]
    + [f"{m}_se" for m in _MEASUREMENTS]
    + [f"{m}_worst" for m in _MEASUREMENTS]
)
DATASET_COLUMNS = ["id", "diagnosis"] + FEATURE_KEYS

FEATURE_META: dict[str, str] = {
    "radius_mean": "Radius (mean)",
    "texture_mean": "Texture (mean)",
    "perimeter_mean": "Perimeter (mean)",
    "area_mean": "Area (mean)",
    "smoothness_mean": "Smoothness (mean)",
    "compactness_mean": "Compactness (mean)",
    "concavity_mean": "Concavity (mean)",
    "concave_points_mean": "Concave points (mean)",
    "symmetry_mean": "Symmetry (mean)",
    "fractal_dimension_mean": "Fractal dimension (mean)",
    "radius_se": "Radius (SE)",
    "texture_se": "Texture (SE)",
    "perimeter_se": "Perimeter (SE)",
    "area_se": "Area (SE)",
    "smoothness_se": "Smoothness (SE)",
    "compactness_se": "Compactness (SE)",
    "concavity_se": "Concavity (SE)",
    "concave_points_se": "Concave points (SE)",
    "symmetry_se": "Symmetry (SE)",
    "fractal_dimension_se": "Fractal dimension (SE)",
    "radius_worst": "Radius (worst)",
    "texture_worst": "Texture (worst)",
    "perimeter_worst": "Perimeter (worst)",
    "area_worst": "Area (worst)",
    "smoothness_worst": "Smoothness (worst)",
    "compactness_worst": "Compactness (worst)",
    "concavity_worst": "Concavity (worst)",
    "concave_points_worst": "Concave points (worst)",
    "symmetry_worst": "Symmetry (worst)",
    "fractal_dimension_worst": "Fractal dimension (worst)",
}


@dataclass
class Dataset:
    X: list[list[float]]
    y: list[int]
    feature_keys: list[str]
    raw_rows: list[dict[str, float]] = field(default_factory=list)


@dataclass
class Scaler:
    means: list[float]
    stds: list[float]

    @staticmethod
    def fit(X: list[list[float]]) -> "Scaler":
        means: list[float] = []
        stds: list[float] = []
        for col in zip(*X):
            vals = list(col)
            means.append(statistics.fmean(vals))
            stds.append(statistics.pstdev(vals) or 1.0)
        return Scaler(means, stds)

    def transform(self, X: list[list[float]]) -> list[list[float]]:
        return [
            [(value - mean) / std for value, mean, std in zip(row, self.means, self.stds)]
            for row in X
        ]


@dataclass
class TrainedModel:
    weights: list[float]
    bias: float
    scaler: Scaler
    metrics: dict[str, float]
    feat_stats: dict[str, dict[str, float]]
    dataset_summary: dict[str, int]
    examples: dict[str, dict[str, float]]
    selected_features: list[str]
    selected_indices: list[int]
    dropped_correlated_features: list[dict[str, Any]]
    feature_ranking: list[dict[str, Any]]
    training_config: dict[str, Any]
    preprocessing_summary: dict[str, Any]


_MODEL_CACHE: TrainedModel | None = None


def load_dataset() -> Dataset:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    X: list[list[float]] = []
    y: list[int] = []
    raw_rows: list[dict[str, float]] = []

    with DATASET_PATH.open(newline="", encoding="utf-8") as fh:
        for lineno, cols in enumerate(csv.reader(fh), 1):
            if not cols:
                continue
            if len(cols) != len(DATASET_COLUMNS):
                raise ValueError(
                    f"Line {lineno}: expected {len(DATASET_COLUMNS)} columns, got {len(cols)}"
                )

            diagnosis = cols[1].strip().upper()
            if diagnosis not in {"M", "B"}:
                raise ValueError(f"Line {lineno}: unknown diagnosis '{diagnosis}'")

            row: dict[str, float] = {}
            skip = False
            for idx, key in enumerate(FEATURE_KEYS):
                raw = cols[idx + 2].strip()
                if raw in {"", "?", "NA", "nan"}:
                    skip = True
                    break
                try:
                    value = float(raw)
                except ValueError:
                    skip = True
                    break
                if not math.isfinite(value):
                    skip = True
                    break
                row[key] = value

            if skip:
                continue

            X.append([row[key] for key in FEATURE_KEYS])
            y.append(1 if diagnosis == "M" else 0)
            raw_rows.append(row)

    if not X:
        raise ValueError("Dataset is empty after cleaning.")
    return Dataset(X=X, y=y, feature_keys=FEATURE_KEYS, raw_rows=raw_rows)


def stratified_train_test_split(
    X: list[list[float]], y: list[int], test_ratio: float = 0.2, seed: int = 42
) -> tuple[list[list[float]], list[int], list[list[float]], list[int]]:
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {0: [], 1: []}
    for idx, label in enumerate(y):
        by_class[label].append(idx)

    train_idx: list[int] = []
    test_idx: list[int] = []
    for class_indices in by_class.values():
        rng.shuffle(class_indices)
        test_count = max(1, round(len(class_indices) * test_ratio))
        test_idx.extend(class_indices[:test_count])
        train_idx.extend(class_indices[test_count:])

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return (
        [X[i] for i in train_idx],
        [y[i] for i in train_idx],
        [X[i] for i in test_idx],
        [y[i] for i in test_idx],
    )


def select_columns(X: list[list[float]], indices: list[int]) -> list[list[float]]:
    return [[row[idx] for idx in indices] for row in X]


def pearson_corr(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0

    mean_a = statistics.fmean(a)
    mean_b = statistics.fmean(b)
    num = den_a = den_b = 0.0
    for value_a, value_b in zip(a, b):
        da = value_a - mean_a
        db = value_b - mean_b
        num += da * db
        den_a += da * da
        den_b += db * db

    den = math.sqrt(den_a * den_b)
    return num / den if den else 0.0


def correlation_filter(
    X: list[list[float]],
    y: list[int],
    feature_keys: list[str],
    threshold: float = CORRELATION_THRESHOLD,
) -> tuple[list[int], list[dict[str, Any]]]:
    cols = [list(col) for col in zip(*X)]
    labels = [float(label) for label in y]
    label_scores = [abs(pearson_corr(col, labels)) for col in cols]
    variances = [statistics.pvariance(col) for col in cols]
    active = set(range(len(feature_keys)))
    correlated_pairs: list[tuple[float, int, int]] = []

    for i in range(len(feature_keys)):
        for j in range(i + 1, len(feature_keys)):
            corr = abs(pearson_corr(cols[i], cols[j]))
            if corr > threshold:
                correlated_pairs.append((corr, i, j))

    dropped: list[dict[str, Any]] = []
    for corr, i, j in sorted(correlated_pairs, reverse=True):
        if i not in active or j not in active:
            continue

        score_i = (label_scores[i], variances[i], -i)
        score_j = (label_scores[j], variances[j], -j)
        keep, drop = (i, j) if score_i >= score_j else (j, i)
        active.remove(drop)

        dropped.append(
            {
                "feature": feature_keys[drop],
                "label": FEATURE_META.get(feature_keys[drop], feature_keys[drop]),
                "correlatedWith": feature_keys[keep],
                "correlatedWithLabel": FEATURE_META.get(feature_keys[keep], feature_keys[keep]),
                "correlation": round(corr, 5),
                "targetAssociation": round(label_scores[drop], 5),
                "keptTargetAssociation": round(label_scores[keep], 5),
                "reason": (
                    f"Removed because it had >{threshold:.2f} absolute correlation "
                    "with a stronger retained feature."
                ),
            }
        )

    return sorted(active), dropped


def sigmoid(z: float) -> float:
    if z >= 0:
        exp_neg = math.exp(-z)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(z)
    return exp_pos / (1.0 + exp_pos)


def logistic_regression(
    X: list[list[float]],
    y: list[int],
    epochs: int = 2500,
    lr: float = 0.1,
    l2: float = 0.01,
    tolerance: float = 1e-6,
    patience: int = 15,
    class_weight: str | None = "balanced",
) -> tuple[list[float], float, dict[str, Any]]:
    n_features = len(X[0])
    n_samples = len(X)
    weights = [0.0] * n_features
    bias = 0.0
    last_loss = math.inf
    stale_epochs = 0
    loss_start = 0.0
    loss_end = 0.0
    class_weights = {0: 1.0, 1: 1.0}

    if class_weight == "balanced":
        positives = sum(y)
        negatives = n_samples - positives
        class_weights = {
            0: n_samples / max(2 * negatives, 1),
            1: n_samples / max(2 * positives, 1),
        }

    completed_epochs = 0
    for epoch in range(epochs):
        grad_w = [0.0] * n_features
        grad_b = 0.0
        loss = 0.0

        for row, label in zip(X, y):
            prob = sigmoid(sum(w * value for w, value in zip(weights, row)) + bias)
            row_weight = class_weights[label]
            error = prob - label
            loss -= row_weight * (
                label * math.log(max(prob, 1e-9))
                + (1 - label) * math.log(max(1 - prob, 1e-9))
            )
            for idx, value in enumerate(row):
                grad_w[idx] += row_weight * error * value
            grad_b += row_weight * error

        loss = loss / n_samples + 0.5 * l2 * sum(w * w for w in weights)
        if epoch == 0:
            loss_start = loss

        for idx in range(n_features):
            weights[idx] -= lr * (grad_w[idx] / n_samples + l2 * weights[idx])
        bias -= lr * (grad_b / n_samples)

        completed_epochs = epoch + 1
        loss_end = loss
        if last_loss - loss < tolerance:
            stale_epochs += 1
            if stale_epochs >= patience:
                break
        else:
            stale_epochs = 0
        last_loss = loss

    return weights, bias, {
        "epochsRequested": epochs,
        "epochsCompleted": completed_epochs,
        "learningRate": lr,
        "l2": l2,
        "tolerance": tolerance,
        "patience": patience,
        "classWeight": class_weight or "none",
        "lossStart": loss_start,
        "lossEnd": loss_end,
    }


def roc_auc(scored: list[tuple[float, int]]) -> float:
    positives = sum(1 for _, label in scored if label == 1)
    negatives = len(scored) - positives
    if positives == 0 or negatives == 0:
        return 0.0

    ranked = sorted(scored, key=lambda item: item[0])
    rank_sum = 0.0
    idx = 0
    while idx < len(ranked):
        end = idx
        while end + 1 < len(ranked) and ranked[end + 1][0] == ranked[idx][0]:
            end += 1
        avg_rank = (idx + 1 + end + 1) / 2
        for rank_idx in range(idx, end + 1):
            if ranked[rank_idx][1] == 1:
                rank_sum += avg_rank
        idx = end + 1

    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def evaluate(
    X: list[list[float]], y: list[int], weights: list[float], bias: float
) -> dict[str, float]:
    tp = tn = fp = fn = 0
    loss = 0.0
    scored: list[tuple[float, int]] = []

    for row, label in zip(X, y):
        prob = sigmoid(sum(w * value for w, value in zip(weights, row)) + bias)
        scored.append((prob, label))
        pred = 1 if prob >= 0.5 else 0
        loss -= label * math.log(max(prob, 1e-9)) + (1 - label) * math.log(
            max(1 - prob, 1e-9)
        )

        if pred == 1 and label == 1:
            tp += 1
        elif pred == 0 and label == 0:
            tn += 1
        elif pred == 1 and label == 0:
            fp += 1
        else:
            fn += 1
    print(f"TP: {tp}, TN: {tn}, FP: {fp}, FN: {fn}, Loss: {loss:.4f}")
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    return {
        "accuracy": (tp + tn) / len(y),
        "precision": tp / max(tp + fp, 1),
        "recall": recall,
        "specificity": specificity,
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "logLoss": loss / len(y),
        "balancedAccuracy": (recall + specificity) / 2,
        "rocAuc": roc_auc(scored),
        "truePositives": float(tp),
        "trueNegatives": float(tn),
        "falsePositives": float(fp),
        "falseNegatives": float(fn),
        "testCount": float(len(y)),
    }


def feature_stats(raw_rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for key in FEATURE_KEYS:
        vals = sorted(row[key] for row in raw_rows)
        n = len(vals)

        def pct(fraction: float) -> float:
            pos = (n - 1) * fraction
            lo = math.floor(pos)
            hi = math.ceil(pos)
            return vals[lo] if lo == hi else vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)

        stats[key] = {
            "min": vals[0],
            "q1": pct(0.25),
            "median": pct(0.50),
            "q3": pct(0.75),
            "max": vals[-1],
            "mean": statistics.fmean(vals),
            "std": statistics.pstdev(vals),
        }
    return stats


def rank_features(selected_features: list[str], weights: list[float]) -> list[dict[str, Any]]:
    ranked = sorted(
        (
            {
                "key": feature,
                "feature": feature,
                "label": FEATURE_META.get(feature, feature),
                "weight": weight,
                "absWeight": abs(weight),
                "direction": (
                    "Raises risk" if weight > 0 else "Lowers risk" if weight < 0 else "Neutral"
                ),
            }
            for feature, weight in zip(selected_features, weights)
        ),
        key=lambda row: row["absWeight"],
        reverse=True,
    )
    for idx, row in enumerate(ranked, 1):
        row["rank"] = idx
    return ranked


def selected_feature_pair_max_corr(X: list[list[float]], selected_indices: list[int]) -> float:
    if len(selected_indices) < 2:
        return 0.0

    selected_cols = [list(col) for col in zip(*select_columns(X, selected_indices))]
    max_corr = 0.0
    for i in range(len(selected_cols)):
        for j in range(i + 1, len(selected_cols)):
            max_corr = max(max_corr, abs(pearson_corr(selected_cols[i], selected_cols[j])))
    return max_corr


def build_model() -> TrainedModel:
    ds = load_dataset()

    X_train, y_train, X_test, y_test = stratified_train_test_split(ds.X, ds.y)
    X_sub, y_sub, X_val, y_val = stratified_train_test_split(
        X_train, y_train, test_ratio=0.2, seed=99
    )

    inner_indices, _ = correlation_filter(X_sub, y_sub, ds.feature_keys)
    inner_scaler = Scaler.fit(select_columns(X_sub, inner_indices))
    X_sub_scaled = inner_scaler.transform(select_columns(X_sub, inner_indices))
    X_val_scaled = inner_scaler.transform(select_columns(X_val, inner_indices))

    search_space = [
        {"lr": 0.05, "l2": 0.001},
        {"lr": 0.05, "l2": 0.01},
        {"lr": 0.1, "l2": 0.001},
        {"lr": 0.1, "l2": 0.01},
    ]
    search_results: list[dict[str, Any]] = []
    best_config = search_space[0]
    best_score = (-1.0, -math.inf)

    for config in search_space:
        weights, bias, history = logistic_regression(
            X_sub_scaled,
            y_sub,
            lr=config["lr"],
            l2=config["l2"],
            class_weight="balanced",
        )
        metrics = evaluate(X_val_scaled, y_val, weights, bias)
        score = (metrics["f1"], -metrics["logLoss"])
        search_results.append(
            {
                **config,
                "f1": metrics["f1"],
                "logLoss": metrics["logLoss"],
                "epochsCompleted": history["epochsCompleted"],
            }
        )
        if score > best_score:
            best_score = score
            best_config = config

    eval_indices, eval_dropped = correlation_filter(X_train, y_train, ds.feature_keys)
    eval_scaler = Scaler.fit(select_columns(X_train, eval_indices))
    eval_weights, eval_bias, eval_history = logistic_regression(
        eval_scaler.transform(select_columns(X_train, eval_indices)),
        y_train,
        lr=best_config["lr"],
        l2=best_config["l2"],
        class_weight="balanced",
    )
    metrics = evaluate(
        eval_scaler.transform(select_columns(X_test, eval_indices)),
        y_test,
        eval_weights,
        eval_bias,
    )

    selected_indices, dropped_correlated = correlation_filter(ds.X, ds.y, ds.feature_keys)
    selected_features = [ds.feature_keys[idx] for idx in selected_indices]
    full_scaler = Scaler.fit(select_columns(ds.X, selected_indices))
    final_weights, final_bias, final_history = logistic_regression(
        full_scaler.transform(select_columns(ds.X, selected_indices)),
        ds.y,
        lr=best_config["lr"],
        l2=best_config["l2"],
        class_weight="balanced",
    )

    malignant = sum(ds.y)
    return TrainedModel(
        weights=final_weights,
        bias=final_bias,
        scaler=full_scaler,
        metrics=metrics,
        feat_stats=feature_stats(ds.raw_rows),
        dataset_summary={
            "total": len(ds.y),
            "malignant": malignant,
            "benign": len(ds.y) - malignant,
        },
        examples={
            "benign": next(row for row, label in zip(ds.raw_rows, ds.y) if label == 0),
            "malignant": next(row for row, label in zip(ds.raw_rows, ds.y) if label == 1),
        },
        selected_features=selected_features,
        selected_indices=selected_indices,
        dropped_correlated_features=dropped_correlated,
        feature_ranking=rank_features(selected_features, final_weights),
        training_config={
            "correlationThreshold": CORRELATION_THRESHOLD,
            "bestHyperparameters": best_config,
            "hyperparameterSearch": search_results,
            "validationSelectionFeatureCount": len(inner_indices),
            "evalSelectionFeatureCount": len(eval_indices),
            "evalDroppedCorrelatedCount": len(eval_dropped),
            "evalTraining": eval_history,
            "finalTraining": final_history,
        },
        preprocessing_summary={
            "missingValueStrategy": "drop_row",
            "scaling": "standard_score",
            "split": "stratified_holdout",
            "inputFeatureCount": len(FEATURE_KEYS),
            "selectedFeatureCount": len(selected_features),
            "droppedCorrelatedCount": len(dropped_correlated),
            "maxSelectedAbsCorrelation": round(
                selected_feature_pair_max_corr(ds.X, selected_indices), 5
            ),
        },
    )


def get_model() -> TrainedModel:
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        _MODEL_CACHE = build_model()
    return _MODEL_CACHE


def _risk_category(prob: float) -> dict[str, str]:
    if prob < 0.35:
        return {
            "level": "Lower risk",
            "tone": "low",
            "recommendation": "Routine clinical review is reasonable if symptoms, imaging, and history agree.",
        }
    if prob < 0.65:
        return {
            "level": "Intermediate risk",
            "tone": "medium",
            "recommendation": "Review imaging and history, then consider additional diagnostic workup.",
        }
    return {
        "level": "Higher risk",
        "tone": "high",
        "recommendation": "Prioritize clinician review and confirmatory diagnostic follow-up.",
    }


def _percentile(value: float, stats: dict[str, float]) -> float:
    if value <= stats["min"]:
        return 2.0
    if value >= stats["max"]:
        return 98.0

    segments = [
        (stats["min"], stats["q1"], 2, 25),
        (stats["q1"], stats["median"], 25, 50),
        (stats["median"], stats["q3"], 50, 75),
        (stats["q3"], stats["max"], 75, 98),
    ]
    for lo, hi, p_lo, p_hi in segments:
        if value <= hi:
            span = hi - lo or 1.0
            return p_lo + (value - lo) / span * (p_hi - p_lo)
    return 98.0


def predict_case(measurements: dict[str, Any]) -> dict[str, Any]:
    model = get_model()

    values: list[float] = []
    for key in FEATURE_KEYS:
        if key in measurements:
            try:
                value = float(measurements[key])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid value for '{key}'.") from exc
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"'{key}' must be a non-negative finite number.")
            values.append(value)
        else:
            values.append(model.feat_stats[key]["mean"])

    selected_values = [values[idx] for idx in model.selected_indices]
    scaled = model.scaler.transform([selected_values])[0]
    prob = sigmoid(sum(w * value for w, value in zip(model.weights, scaled)) + model.bias)
    category = _risk_category(prob)

    insights: list[dict[str, Any]] = []
    for model_idx, feature_idx in enumerate(model.selected_indices):
        key = FEATURE_KEYS[feature_idx]
        stats = model.feat_stats[key]
        contribution = scaled[model_idx] * model.weights[model_idx]
        insights.append(
            {
                "key": key,
                "label": FEATURE_META.get(key, key),
                "value": values[feature_idx],
                "contribution": contribution,
                "percentile": round(_percentile(values[feature_idx], stats), 1),
                "cohortPosition": (
                    "Below Q1"
                    if values[feature_idx] < stats["q1"]
                    else "Above Q3"
                    if values[feature_idx] > stats["q3"]
                    else "Middle 50%"
                ),
                "signal": (
                    "Raises risk"
                    if contribution > 0.35
                    else "Lowers risk"
                    if contribution < -0.35
                    else "Neutral"
                ),
            }
        )

    top_drivers = sorted(insights, key=lambda row: abs(row["contribution"]), reverse=True)[:5]
    selected_set = set(model.selected_features)
    ignored_features = [
        {
            "key": row["feature"],
            "label": row["label"],
            "correlatedWith": row["correlatedWith"],
            "correlation": row["correlation"],
        }
        for row in model.dropped_correlated_features
        if row["feature"] not in selected_set
    ]

    return {
        "probability": prob,
        "riskLevel": category["level"],
        "riskTone": category["tone"],
        "recommendation": category["recommendation"],
        "insights": insights,
        "topDrivers": top_drivers,
        "selectedFeatureCount": len(model.selected_features),
        "ignoredCorrelatedFeatures": ignored_features,
    }


def model_payload() -> dict[str, Any]:
    model = get_model()
    return {
        "modelVersion": MODEL_VERSION,
        "features": [{"key": key, "label": FEATURE_META[key]} for key in FEATURE_KEYS],
        "selectedFeatures": [
            {"key": key, "label": FEATURE_META[key]} for key in model.selected_features
        ],
        "droppedCorrelatedFeatures": model.dropped_correlated_features,
        "featureRanking": model.feature_ranking,
        "trainingConfig": model.training_config,
        "preprocessingSummary": model.preprocessing_summary,
        "validation": model.metrics,
        "datasetSummary": model.dataset_summary,
        "examples": model.examples,
    }


class ApiHandler(BaseHTTPRequestHandler):
    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._headers()

    def do_GET(self) -> None:
        routes = {
            "/api/health": lambda: {"ok": True, "app": APP_TITLE},
            "/api/model": model_payload,
        }
        handler = routes.get(self.path)
        if handler:
            self._ok(handler())
        else:
            self._err("Not found.", 404)

    def do_POST(self) -> None:
        try:
            body = self._read_json()
            if self.path == "/api/predict":
                self._ok(predict_case(body.get("measurements", {})))
            elif self.path == "/api/batch":
                rows = body.get("rows", [])
                if not isinstance(rows, list):
                    raise ValueError("'rows' must be a list.")
                self._ok(
                    {
                        "rows": [
                            {"id": idx + 1, "measurements": row, "result": predict_case(row)}
                            for idx, row in enumerate(rows)
                        ]
                    }
                )
            else:
                self._err("Not found.", 404)
        except ValueError as exc:
            self._err(str(exc), 400)
        except Exception as exc:
            self._err(str(exc), 500)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length)) if length else {}

    def _ok(self, payload: dict) -> None:
        self._write(payload, 200)

    def _err(self, message: str, status: int) -> None:
        self._write({"error": message}, status)

    def _write(self, payload: dict, status: int) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self._headers(len(data))
        self.wfile.write(data)

    def _headers(self, content_length: int = 0) -> None:
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        if content_length:
            self.send_header("Content-Length", str(content_length))
        self.end_headers()

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[api] {self.address_string()} {fmt % args}")


def self_test() -> None:
    model = get_model()
    payload = model_payload()
    benign = predict_case(model.examples["benign"])
    malignant = predict_case(model.examples["malignant"])
    validation = payload["validation"]
    prep = payload["preprocessingSummary"]

    if len(model.selected_features) > len(FEATURE_KEYS):
        raise AssertionError("Selected feature count cannot exceed input feature count.")
    if prep["maxSelectedAbsCorrelation"] > CORRELATION_THRESHOLD + 1e-9:
        raise AssertionError("Correlation filter left a highly correlated selected pair.")
    if not payload["featureRanking"]:
        raise AssertionError("Feature ranking is empty.")

    print(f"\n{APP_TITLE}  ({MODEL_VERSION})")
    print(
        f"  Dataset     : {payload['datasetSummary']['total']} records "
        f"({payload['datasetSummary']['malignant']} malignant / {payload['datasetSummary']['benign']} benign)"
    )
    print(f"  Features    : {len(FEATURE_KEYS)} input / {len(model.selected_features)} selected")
    print(f"  Corr filter : dropped {prep['droppedCorrelatedCount']} redundant features")
    print(f"  Accuracy    : {validation['accuracy']:.2%}")
    print(f"  Precision   : {validation['precision']:.2%}")
    print(f"  Recall      : {validation['recall']:.2%}")
    print(f"  Specificity : {validation['specificity']:.2%}")
    print(f"  F1          : {validation['f1']:.2%}")
    print(f"  ROC AUC     : {validation['rocAuc']:.2%}")
    print(f"  Top feature : {payload['featureRanking'][0]['label']}")
    print(f"  Benign prob : {benign['probability']:.2%}  ({benign['riskLevel']})")
    print(f"  Malignant p : {malignant['probability']:.2%}  ({malignant['riskLevel']})")


def main() -> int:
    parser = argparse.ArgumentParser(description=APP_TITLE)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return 0

    get_model()
    server = ThreadingHTTPServer((args.host, args.port), ApiHandler)
    print(f"{APP_TITLE} API -> http://{args.host}:{args.port}")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
