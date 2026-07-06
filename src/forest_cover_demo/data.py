from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .schema import DatasetSchema, TARGET_COLUMN, build_schema


@dataclass(frozen=True)
class Record:
    row_id: str
    features: dict[str, float]
    target: str


@dataclass(frozen=True)
class Dataset:
    path: Path
    schema: DatasetSchema
    records: tuple[Record, ...]
    class_counts: dict[str, int]

    @property
    def n_rows(self) -> int:
        return len(self.records)

    @property
    def classes(self) -> tuple[str, ...]:
        return tuple(sorted(self.class_counts, key=self.class_counts.get, reverse=True))


def _coerce_float(value: str) -> float:
    text = (value or "").strip()
    if not text:
        return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def _coerce_target(value: str) -> str:
    text = (value or "").strip()
    return text or "Unknown"


def load_dataset(path: str | Path) -> Dataset:
    csv_path = Path(path)
    with csv_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        headers = next(reader)
        schema = build_schema(headers)
        records: list[Record] = []
        class_counts: Counter[str] = Counter()
        for row in reader:
            if not row:
                continue
            values = {headers[i]: row[i] if i < len(row) else "" for i in range(len(headers))}
            row_id = values.get("", str(len(records)))
            features = {
                name: _coerce_float(values.get(name, ""))
                for name in schema.feature_names
            }
            target = _coerce_target(values.get(TARGET_COLUMN, ""))
            class_counts[target] += 1
            records.append(Record(row_id=row_id, features=features, target=target))

    return Dataset(path=csv_path, schema=schema, records=tuple(records), class_counts=dict(class_counts))


def stratified_split(
    records: Iterable[Record],
    test_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[Record], list[Record]]:
    import random

    by_class: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        by_class[record.target].append(record)

    rng = random.Random(seed)
    train: list[Record] = []
    test: list[Record] = []

    for class_records in by_class.values():
        shuffled = list(class_records)
        rng.shuffle(shuffled)
        split_index = max(1, int(len(shuffled) * (1 - test_ratio)))
        train.extend(shuffled[:split_index])
        test.extend(shuffled[split_index:])

    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def sample_by_label(records: Iterable[Record], label: str, limit: int = 1) -> list[Record]:
    selected = [record for record in records if record.target == label]
    return selected[:limit]


def top_classes(class_counts: dict[str, int], limit: int = 7) -> list[tuple[str, int]]:
    return sorted(class_counts.items(), key=lambda item: (-item[1], item[0]))[:limit]

