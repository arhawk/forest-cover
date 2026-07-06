from __future__ import annotations

import argparse
import json
from pathlib import Path

from .metrics import format_summary
from .pipeline import DEFAULT_DATASET, DEFAULT_MODEL_PATH, load_dataset_file, load_or_train_pipeline


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the Forest Cover demo model")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--backend", default="auto", choices=["auto", "prototype", "rf", "xgboost"])
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--output", default="artifacts/latest_evaluation.json")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    dataset = load_dataset_file(args.dataset)
    pipeline = load_or_train_pipeline(
        model_path=args.model,
        dataset_path=args.dataset,
        backend=args.backend,
        force_retrain=args.retrain,
    )
    summary = pipeline.evaluate(dataset.records)
    payload = {
        "dataset": str(dataset.path),
        "backend": pipeline.backend_name,
        "summary": {
            "accuracy": summary.accuracy,
            "macro_f1": summary.macro_f1,
            "weighted_f1": summary.weighted_f1,
            "total": summary.total,
        },
        "top_features": pipeline.top_features(limit=15),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(format_summary(summary))
    print(f"saved evaluation to {output}")

