from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .data import Dataset, Record, load_dataset, sample_by_label, stratified_split, top_classes
from .metrics import ClassificationSummary
from .model import ForestCoverPipeline

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = REPO_ROOT / "data/clean/Clean_Forest_Cover.csv"
DEFAULT_MODEL_PATH = REPO_ROOT / "models/forest_cover_pipeline.pkl"


@dataclass(frozen=True)
class PresetCase:
    key: str
    label: str
    features: dict[str, float]


def load_dataset_file(dataset_path: str | Path = DEFAULT_DATASET) -> Dataset:
    return load_dataset(dataset_path)


def build_pipeline(
    dataset_path: str | Path = DEFAULT_DATASET,
    backend: str = "auto",
    seed: int = 42,
) -> ForestCoverPipeline:
    dataset = load_dataset_file(dataset_path)
    return ForestCoverPipeline.fit(dataset.records, dataset.schema, backend=backend, seed=seed)


def load_or_train_pipeline(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    dataset_path: str | Path = DEFAULT_DATASET,
    backend: str = "auto",
    seed: int = 42,
    force_retrain: bool = False,
) -> ForestCoverPipeline:
    model_file = Path(model_path)
    if model_file.exists() and not force_retrain:
        return ForestCoverPipeline.load(model_file)
    pipeline = build_pipeline(dataset_path=dataset_path, backend=backend, seed=seed)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    pipeline.save(model_file)
    return pipeline


def train_and_save(
    dataset_path: str | Path = DEFAULT_DATASET,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    backend: str = "auto",
    seed: int = 42,
) -> ForestCoverPipeline:
    pipeline = build_pipeline(dataset_path=dataset_path, backend=backend, seed=seed)
    pipeline.save(model_path)
    return pipeline


def evaluate_pipeline(
    pipeline: ForestCoverPipeline,
    dataset_path: str | Path = DEFAULT_DATASET,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[ClassificationSummary, list[Record], list[Record]]:
    dataset = load_dataset_file(dataset_path)
    train_records, test_records = stratified_split(dataset.records, test_ratio=test_ratio, seed=seed)
    summary = pipeline.evaluate(test_records)
    return summary, train_records, test_records


def make_presets(dataset_path: str | Path = DEFAULT_DATASET) -> list[PresetCase]:
    dataset = load_dataset_file(dataset_path)
    presets: list[PresetCase] = []
    label_aliases = {
        "Spruce/Fir": "spruce",
        "Lodgepole Pine": "lodgepole",
        "Ponderosa Pine": "ponderosa",
        "Douglas-fir": "douglas_fir",
        "Krummholz": "krummholz",
        "Aspen": "aspen",
        "Cottonwood/Willow": "cottonwood",
    }
    for label, key in label_aliases.items():
        sample = sample_by_label(dataset.records, label, limit=1)
        if not sample:
            continue
        presets.append(PresetCase(key=key, label=label, features=sample[0].features))
    return presets


def dataset_overview(dataset: Dataset) -> dict[str, Any]:
    return {
        "rows": dataset.n_rows,
        "feature_count": len(dataset.schema.feature_names),
        "classes": top_classes(dataset.class_counts),
        "feature_names": list(dataset.schema.feature_names),
    }


def run_and_save_report(
    pipeline: ForestCoverPipeline,
    dataset_path: str | Path = DEFAULT_DATASET,
    run_dir: str | Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    dataset = load_dataset_file(dataset_path)
    train_records, test_records = stratified_split(dataset.records, seed=seed)
    summary = pipeline.evaluate(test_records)
    payload = {
        "timestamp": int(time.time()),
        "dataset": str(Path(dataset_path)),
        "backend": pipeline.backend_name,
        "summary": {
            "accuracy": summary.accuracy,
            "macro_f1": summary.macro_f1,
            "weighted_f1": summary.weighted_f1,
            "total": summary.total,
        },
        "classes": top_classes(dataset.class_counts),
        "feature_importance": pipeline.top_features(limit=15),
    }
    destination = Path(run_dir or Path("artifacts") / "latest_run.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_pipeline(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    dataset_path: str | Path = DEFAULT_DATASET,
    backend: str = "auto",
    seed: int = 42,
    force_retrain: bool = False,
) -> ForestCoverPipeline:
    return load_or_train_pipeline(
        model_path=model_path,
        dataset_path=dataset_path,
        backend=backend,
        seed=seed,
        force_retrain=force_retrain,
    )
