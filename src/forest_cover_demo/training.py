from __future__ import annotations

import argparse

from .pipeline import DEFAULT_DATASET, DEFAULT_MODEL_PATH, build_pipeline


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Forest Cover demo model")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--backend", default="auto", choices=["auto", "prototype", "rf", "xgboost"])
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    pipeline = build_pipeline(dataset_path=args.dataset, backend=args.backend)
    pipeline.save(args.model)
    print(f"saved {pipeline.backend_name} model to {args.model}")
    print("top features:")
    for name, score in pipeline.top_features(limit=10):
        print(f"  {name:<38} {score:.4f}")

