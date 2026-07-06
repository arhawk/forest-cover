from __future__ import annotations

import math
import pickle
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from .data import Record
from .metrics import ClassificationSummary, classification_summary
from .schema import DatasetSchema


def _softmax(logits: Sequence[float]) -> list[float]:
    if not logits:
        return []
    max_logit = max(logits)
    exps = [math.exp(value - max_logit) for value in logits]
    total = sum(exps)
    if total == 0:
        return [1.0 / len(logits)] * len(logits)
    return [value / total for value in exps]


@dataclass
class FeatureVectorizer:
    schema: DatasetSchema
    feature_min: dict[str, float] = field(default_factory=dict)
    feature_max: dict[str, float] = field(default_factory=dict)

    def fit(self, records: Sequence[Record]) -> "FeatureVectorizer":
        for name in self.schema.numeric_features:
            values = [record.features.get(name, 0.0) for record in records]
            if values:
                self.feature_min[name] = min(values)
                self.feature_max[name] = max(values)
            else:
                self.feature_min[name] = 0.0
                self.feature_max[name] = 1.0
        for name in self.schema.binary_features:
            self.feature_min[name] = 0.0
            self.feature_max[name] = 1.0
        return self

    def transform_record(self, record: Record | dict[str, float]) -> list[float]:
        features = record.features if isinstance(record, Record) else record
        vector: list[float] = []
        for name in self.schema.feature_names:
            value = float(features.get(name, 0.0))
            min_value = self.feature_min.get(name, 0.0)
            max_value = self.feature_max.get(name, 1.0)
            if max_value == min_value:
                scaled = 0.0
            else:
                scaled = (value - min_value) / (max_value - min_value)
            vector.append(max(0.0, min(1.0, scaled)))
        return vector

    def transform_many(self, records: Sequence[Record]) -> list[list[float]]:
        return [self.transform_record(record) for record in records]


@dataclass
class PrototypeClassifier:
    schema: DatasetSchema
    class_labels: tuple[str, ...]
    centroids: dict[str, list[float]]
    class_priors: dict[str, float]
    feature_weights: list[float]

    @classmethod
    def fit(
        cls,
        X: Sequence[Sequence[float]],
        y: Sequence[str],
        schema: DatasetSchema,
        class_labels: Sequence[str],
        feature_names: Sequence[str],
    ) -> "PrototypeClassifier":
        label_to_rows: dict[str, list[list[float]]] = defaultdict(list)
        for row, label in zip(X, y):
            label_to_rows[label].append(list(row))

        centroids: dict[str, list[float]] = {}
        class_priors: dict[str, float] = {}
        n_rows = len(X)

        for label in class_labels:
            rows = label_to_rows.get(label, [])
            class_priors[label] = len(rows) / n_rows if n_rows else 0.0
            if not rows:
                centroids[label] = [0.0] * len(feature_names)
                continue
            centroid = [sum(values[i] for values in rows) / len(rows) for i in range(len(feature_names))]
            centroids[label] = centroid

        # Between-class variance as a simple feature importance proxy.
        global_mean = [
            sum(row[i] for row in X) / len(X) if X else 0.0
            for i in range(len(feature_names))
        ]
        feature_weights: list[float] = []
        for i in range(len(feature_names)):
            score = 0.0
            for label in class_labels:
                prior = class_priors.get(label, 0.0)
                delta = centroids[label][i] - global_mean[i]
                score += prior * delta * delta
            feature_weights.append(score)

        max_score = max(feature_weights) if feature_weights else 0.0
        if max_score > 0:
            feature_weights = [score / max_score for score in feature_weights]
        else:
            feature_weights = [1.0 for _ in feature_weights]

        return cls(
            schema=schema,
            class_labels=tuple(class_labels),
            centroids=centroids,
            class_priors=class_priors,
            feature_weights=feature_weights,
        )

    def predict_proba(self, row: Sequence[float]) -> list[float]:
        scores = []
        for label in self.class_labels:
            centroid = self.centroids[label]
            distance = 0.0
            for idx, value in enumerate(row):
                weight = self.feature_weights[idx] if idx < len(self.feature_weights) else 1.0
                delta = value - centroid[idx]
                distance += weight * delta * delta
            prior = self.class_priors.get(label, 0.0)
            scores.append(-(distance ** 0.5) + math.log(prior + 1e-9))
        return _softmax(scores)

    def predict(self, row: Sequence[float]) -> tuple[str, list[float]]:
        probabilities = self.predict_proba(row)
        index = max(range(len(probabilities)), key=lambda i: probabilities[i])
        return self.class_labels[index], probabilities


@dataclass
class ForestCoverPipeline:
    schema: DatasetSchema
    vectorizer: FeatureVectorizer
    model_kind: str
    class_labels: tuple[str, ...]
    feature_names: tuple[str, ...]
    backend_name: str
    model: object
    feature_importance: list[tuple[str, float]]

    @classmethod
    def fit(
        cls,
        records: Sequence[Record],
        schema: DatasetSchema,
        backend: str = "auto",
        seed: int = 42,
    ) -> "ForestCoverPipeline":
        vectorizer = FeatureVectorizer(schema=schema).fit(records)
        X = vectorizer.transform_many(records)
        y = [record.target for record in records]
        class_labels = tuple(sorted(set(y)))
        feature_names = schema.feature_names

        backend_name, model = _fit_backend(X, y, schema, class_labels, feature_names, backend=backend, seed=seed)
        feature_importance = _extract_feature_importance(model, feature_names, X, y, class_labels, backend_name)

        return cls(
            schema=schema,
            vectorizer=vectorizer,
            model_kind="forest_cover_classifier",
            class_labels=class_labels,
            feature_names=feature_names,
            backend_name=backend_name,
            model=model,
            feature_importance=feature_importance,
        )

    def predict_features(self, features: dict[str, float]) -> tuple[str, list[tuple[str, float]]]:
        row = Record(row_id="input", features=features, target="Unknown")
        vector = self.vectorizer.transform_record(row)
        probabilities = _predict_backend(self.model, vector, self.class_labels, self.backend_name)
        pairs = list(zip(self.class_labels, probabilities))
        pairs.sort(key=lambda item: item[1], reverse=True)
        return pairs[0][0], pairs

    def predict_record(self, record: Record) -> tuple[str, list[tuple[str, float]]]:
        return self.predict_features(record.features)

    def batch_predict(self, records: Sequence[Record]) -> list[str]:
        return [self.predict_record(record)[0] for record in records]

    def evaluate(self, records: Sequence[Record]) -> ClassificationSummary:
        y_true = [record.target for record in records]
        y_pred = self.batch_predict(records)
        return classification_summary(y_true, y_pred)

    def top_features(self, limit: int = 10) -> list[tuple[str, float]]:
        return sorted(self.feature_importance, key=lambda item: item[1], reverse=True)[:limit]

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as fh:
            pickle.dump(self, fh)

    @classmethod
    def load(cls, path: str | Path) -> "ForestCoverPipeline":
        with Path(path).open("rb") as fh:
            return pickle.load(fh)


def _fit_backend(
    X: Sequence[Sequence[float]],
    y: Sequence[str],
    schema: DatasetSchema,
    class_labels: Sequence[str],
    feature_names: Sequence[str],
    backend: str,
    seed: int,
) -> tuple[str, object]:
    backend = backend.lower().strip()
    if backend not in {"auto", "prototype", "rf", "xgboost"}:
        raise ValueError(f"Unsupported backend: {backend}")

    if backend in {"auto", "xgboost"}:
        try:
            from xgboost import XGBClassifier  # type: ignore

            label_to_index = {label: index for index, label in enumerate(class_labels)}
            y_index = [label_to_index[label] for label in y]
            model = XGBClassifier(
                n_estimators=240,
                max_depth=6,
                learning_rate=0.08,
                subsample=0.9,
                colsample_bytree=0.85,
                objective="multi:softprob",
                eval_metric="mlogloss",
                random_state=seed,
                tree_method="hist",
            )
            model.fit(X, y_index)
            return "xgboost", model
        except Exception:
            if backend == "xgboost":
                raise

    if backend in {"auto", "rf"}:
        try:
            from sklearn.ensemble import RandomForestClassifier  # type: ignore

            label_to_index = {label: index for index, label in enumerate(class_labels)}
            y_index = [label_to_index[label] for label in y]
            model = RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                min_samples_leaf=2,
                random_state=seed,
                n_jobs=-1,
            )
            model.fit(X, y_index)
            return "random_forest", model
        except Exception:
            if backend == "rf":
                raise

    model = PrototypeClassifier.fit(X, y, schema, class_labels, feature_names)
    return "prototype", model


def _predict_backend(
    model: object,
    row: Sequence[float],
    class_labels: Sequence[str],
    backend_name: str,
) -> list[float]:
    if backend_name == "xgboost":
        raw = model.predict_proba([row])[0]
        return [float(value) for value in raw]
    if backend_name == "random_forest":
        raw = model.predict_proba([row])[0]
        return [float(value) for value in raw]
    if isinstance(model, PrototypeClassifier):
        return model.predict_proba(row)
    raise TypeError(f"Unknown backend: {backend_name}")


def _extract_feature_importance(
    model: object,
    feature_names: Sequence[str],
    X: Sequence[Sequence[float]],
    y: Sequence[str],
    class_labels: Sequence[str],
    backend_name: str,
) -> list[tuple[str, float]]:
    if backend_name == "xgboost" and hasattr(model, "feature_importances_"):
        raw = list(getattr(model, "feature_importances_"))
        total = sum(raw)
        if total:
            raw = [value / total for value in raw]
        return list(zip(feature_names, raw))
    if backend_name == "random_forest" and hasattr(model, "feature_importances_"):
        raw = list(getattr(model, "feature_importances_"))
        total = sum(raw)
        if total:
            raw = [value / total for value in raw]
        return list(zip(feature_names, raw))
    if isinstance(model, PrototypeClassifier):
        return list(zip(feature_names, model.feature_weights))
    return [(name, 0.0) for name in feature_names]
