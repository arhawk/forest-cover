from __future__ import annotations

from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from forest_cover_demo.data import load_dataset, stratified_split
from forest_cover_demo.metrics import classification_summary
from forest_cover_demo.pipeline import DEFAULT_DATASET, build_pipeline


class CoreTests(unittest.TestCase):
    def test_dataset_loads(self) -> None:
        dataset = load_dataset(DEFAULT_DATASET)
        self.assertGreater(dataset.n_rows, 1000)
        self.assertGreater(len(dataset.schema.feature_names), 10)
        self.assertIn("Spruce/Fir", dataset.class_counts)

    def test_stratified_split(self) -> None:
        dataset = load_dataset(DEFAULT_DATASET)
        train, test = stratified_split(dataset.records, test_ratio=0.2, seed=7)
        self.assertGreater(len(train), len(test))
        self.assertGreater(len(test), 0)

    def test_metrics(self) -> None:
        summary = classification_summary(["a", "a", "b", "b"], ["a", "b", "b", "b"])
        self.assertAlmostEqual(summary.accuracy, 0.75)
        self.assertGreater(summary.macro_f1, 0.0)

    def test_pipeline_builds(self) -> None:
        dataset = load_dataset(DEFAULT_DATASET)
        pipeline = build_pipeline(DEFAULT_DATASET, backend="prototype")
        label, probabilities = pipeline.predict_record(dataset.records[0])
        self.assertIsInstance(label, str)
        self.assertGreater(len(probabilities), 0)


if __name__ == "__main__":
    unittest.main()
