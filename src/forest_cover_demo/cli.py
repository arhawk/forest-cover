from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import (
    DEFAULT_DATASET,
    DEFAULT_MODEL_PATH,
    dataset_overview,
    load_dataset_file,
    load_or_train_pipeline,
    make_presets,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Forest Cover prediction demo")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="Path to the cleaned Forest Cover CSV")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Where to load/save the model artifact")
    parser.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "prototype", "rf", "xgboost"],
        help="Preferred backend when training",
    )
    parser.add_argument("--sample", default=None, help="Run one preset case by key")
    parser.add_argument("--input-json", default=None, help="JSON file containing a feature payload")
    parser.add_argument("--retrain", action="store_true", help="Ignore existing model artifact and retrain")
    return parser.parse_args()


def _print_prediction(label: str, probabilities: list[tuple[str, float]]) -> None:
    print(f"\nPrediction: {label}")
    print("Top probabilities:")
    for class_name, probability in probabilities[:5]:
        print(f"  {class_name:<18} {probability:.3f}")


def _interactive_prompt() -> str:
    print("Forest Cover demo")
    print("Choose a preset or press Enter to list manual options.")
    return input("preset key> ").strip()


def main() -> None:
    args = _parse_args()
    dataset = load_dataset_file(args.dataset)
    pipeline = load_or_train_pipeline(
        model_path=args.model,
        dataset_path=args.dataset,
        backend=args.backend,
        force_retrain=args.retrain,
    )

    print("Forest Cover demo")
    print(f"dataset: {dataset.path}")
    overview = dataset_overview(dataset)
    print(f"rows: {overview['rows']}")
    print(f"features: {overview['feature_count']}")
    print("classes:")
    for label, count in overview["classes"]:
        print(f"  {label:<18} {count}")
    print(f"backend: {pipeline.backend_name}")

    presets = {preset.key: preset for preset in make_presets(args.dataset)}

    if args.input_json:
        payload = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
        label, probabilities = pipeline.predict_features(payload)
        _print_prediction(label, probabilities)
        return

    if args.sample:
        preset = presets.get(args.sample)
        if not preset:
            raise SystemExit(f"Unknown preset key: {args.sample}")
        label, probabilities = pipeline.predict_features(preset.features)
        print(f"preset: {preset.key} -> expected {preset.label}")
        _print_prediction(label, probabilities)
        return

    while True:
        print("\nAvailable presets:")
        for preset in presets.values():
            print(f"  {preset.key:<12} {preset.label}")
        key = _interactive_prompt()
        if not key:
            break
        preset = presets.get(key)
        if not preset:
            print("Unknown preset key.")
            continue
        label, probabilities = pipeline.predict_features(preset.features)
        print(f"expected: {preset.label}")
        _print_prediction(label, probabilities)
