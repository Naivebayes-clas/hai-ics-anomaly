"""Load HAI 23.05 CSV runs and safely align test labels."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd


TIMESTAMP_COLUMN = "timestamp"
LABEL_COLUMN = "label"


def resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    """Resolve the local HAI data directory."""
    value = data_dir if data_dir is not None else os.environ.get("HAI_DATA_DIR")
    if value is None:
        raise ValueError(
            "Set HAI_DATA_DIR or pass data_dir, e.g. the local "
            "hai-23.05 directory."
        )

    root = Path(value).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"HAI data directory not found: {root}")
    return root


def _read_timestamps(path: Path) -> pd.Series:
    """Read and validate timestamps from one CSV."""
    frame = pd.read_csv(path, usecols=[TIMESTAMP_COLUMN])
    timestamps = pd.to_datetime(
        frame[TIMESTAMP_COLUMN],
        format="mixed",
        errors="coerce",
    )

    if timestamps.isna().any():
        raise ValueError(f"{path}: contains invalid timestamps.")
    if timestamps.duplicated().any():
        raise ValueError(f"{path}: contains duplicate timestamps.")
    if not timestamps.is_monotonic_increasing:
        raise ValueError(f"{path}: timestamps are not increasing.")

    return timestamps.reset_index(drop=True)


def load_training_run(
    path: str | Path,
    expected_features: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Load one normal training run and validate its sensor columns."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"HAI training file not found: {path}")

    frame = pd.read_csv(path)
    if TIMESTAMP_COLUMN not in frame.columns:
        raise ValueError(f"{path}: missing {TIMESTAMP_COLUMN!r} column.")

    feature_columns = [
        column for column in frame.columns if column != TIMESTAMP_COLUMN
    ]
    if not feature_columns:
        raise ValueError(f"{path}: no sensor columns found.")

    if expected_features is not None and feature_columns != expected_features:
        raise ValueError(
            f"{path}: sensor columns/order differ from the expected schema."
        )

    frame[TIMESTAMP_COLUMN] = pd.to_datetime(
        frame[TIMESTAMP_COLUMN],
        format="mixed",
        errors="coerce",
    )
    if frame[TIMESTAMP_COLUMN].isna().any():
        raise ValueError(f"{path}: contains invalid timestamps.")
    if frame[TIMESTAMP_COLUMN].duplicated().any():
        raise ValueError(f"{path}: contains duplicate timestamps.")
    if not frame[TIMESTAMP_COLUMN].is_monotonic_increasing:
        raise ValueError(f"{path}: timestamps are not increasing.")

    for column in feature_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    values = frame[feature_columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: sensor columns contain NaN or infinity.")

    return frame, feature_columns


def load_labeled_test_run(
    sensor_path: str | Path,
    label_path: str | Path,
    expected_features: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Load a test run and align its labels after verifying row timestamps.

    HAI test 1 labels have second-resolution timestamps. Test 2 labels use
    minute-resolution timestamps repeated across rows. For test 2, alignment
    is accepted only if each label timestamp equals the corresponding sensor
    timestamp rounded down to its minute. Labels are attached by row position
    only after these checks pass.
    """
    sensor_path = Path(sensor_path)
    label_path = Path(label_path)

    sensors, feature_columns = load_training_run(
        sensor_path,
        expected_features=expected_features,
    )

    if not label_path.is_file():
        raise FileNotFoundError(f"HAI label file not found: {label_path}")

    labels = pd.read_csv(label_path)
    required = {TIMESTAMP_COLUMN, LABEL_COLUMN}
    missing = required - set(labels.columns)
    if missing:
        raise ValueError(
            f"{label_path}: missing required columns {sorted(missing)}."
        )

    if len(sensors) != len(labels):
        raise ValueError(
            f"Sensor/label row count mismatch: {len(sensors)} vs "
            f"{len(labels)}."
        )

    sensor_times = sensors[TIMESTAMP_COLUMN].reset_index(drop=True)
    label_times = pd.to_datetime(
        labels[TIMESTAMP_COLUMN],
        format="mixed",
        errors="coerce",
    ).reset_index(drop=True)

    if label_times.isna().any():
        raise ValueError(f"{label_path}: contains invalid timestamps.")

    exact_match = sensor_times.equals(label_times)
    minute_match = sensor_times.dt.floor("min").equals(
        label_times.dt.floor("min")
    )
    if not exact_match and not minute_match:
        raise ValueError(
            f"{sensor_path.name} and {label_path.name}: timestamps do not "
            "align exactly or at minute resolution by row."
        )

    label_values = pd.to_numeric(labels[LABEL_COLUMN], errors="coerce")
    if label_values.isna().any():
        raise ValueError(f"{label_path}: labels contain invalid values.")

    unique_labels = set(label_values.unique())
    if not unique_labels.issubset({0, 1, 0.0, 1.0}):
        raise ValueError(
            f"{label_path}: expected binary labels 0/1, "
            f"found {sorted(unique_labels)}."
        )

    sensors[LABEL_COLUMN] = label_values.astype("int8").to_numpy()
    return sensors, feature_columns


def inspect_dataset(data_dir: str | Path | None = None) -> None:
    """Print file sizes and lightweight row/schema/label checks."""
    root = resolve_data_dir(data_dir)

    train_files = [root / f"hai-train{i}.csv" for i in range(1, 5)]
    test_pairs = [
        (root / "hai-test1.csv", root / "label-test1.csv"),
        (root / "hai-test2.csv", root / "label-test2.csv"),
    ]

    expected_features = None
    print("HAI 23.05 local dataset inspection")

    for path in train_files:
        frame, columns = load_training_run(
            path,
            expected_features=expected_features,
        )
        if expected_features is None:
            expected_features = columns

        print(
            f"{path.name}: rows={len(frame):,}, "
            f"features={len(columns)}, "
            f"bytes={path.stat().st_size:,}, "
            f"range={frame[TIMESTAMP_COLUMN].iloc[0]} to "
            f"{frame[TIMESTAMP_COLUMN].iloc[-1]}"
        )

    for sensor_path, label_path in test_pairs:
        frame, columns = load_labeled_test_run(
            sensor_path,
            label_path,
            expected_features=expected_features,
        )
        print(
            f"{sensor_path.name}: rows={len(frame):,}, "
            f"features={len(columns)}, "
            f"label_counts={frame[LABEL_COLUMN].value_counts().to_dict()}, "
            f"range={frame[TIMESTAMP_COLUMN].iloc[0]} to "
            f"{frame[TIMESTAMP_COLUMN].iloc[-1]}"
        )


if __name__ == "__main__":
    inspect_dataset()
