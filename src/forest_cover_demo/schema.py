from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

TARGET_COLUMN = "Forest_Cover"
INDEX_COLUMN = ""

NUMERIC_FEATURES = [
    "Elevation",
    "Aspect",
    "Slope",
    "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am",
    "Hillshade_Noon",
    "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
]

WILDERNESS_FEATURES = [
    "Neota",
    "Rawah",
    "Comanche Peak",
    "Cache la Poudre",
]


@dataclass(frozen=True)
class DatasetSchema:
    feature_names: tuple[str, ...]
    numeric_features: tuple[str, ...]
    binary_features: tuple[str, ...]
    target_column: str = TARGET_COLUMN
    index_column: str = INDEX_COLUMN

    @property
    def all_input_features(self) -> tuple[str, ...]:
        return self.feature_names


def is_binary_feature(name: str) -> bool:
    return name.startswith("Soil_Type") or name in WILDERNESS_FEATURES


def build_schema(headers: Sequence[str]) -> DatasetSchema:
    feature_names = []
    binary_features = []
    numeric_features = []

    for name in headers:
        if name in {TARGET_COLUMN, INDEX_COLUMN}:
            continue
        feature_names.append(name)
        if is_binary_feature(name):
            binary_features.append(name)
        else:
            numeric_features.append(name)

    return DatasetSchema(
        feature_names=tuple(feature_names),
        numeric_features=tuple(numeric_features),
        binary_features=tuple(binary_features),
    )

