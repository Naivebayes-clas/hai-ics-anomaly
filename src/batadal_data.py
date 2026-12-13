"""Load and validate BATADAL Training Dataset 1 only."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd


TIMESTAMP_COLUMN = "DATETIME"
KNOWN_METADATA_COLUMNS = {"ATT_FLAG"}
TIMESTAMP_FORMAT = "%d/%m/%y %H"


def resolve_normal_csv(path: str | Path | None = None) -> Path:
    """Resolve the normal-training CSV from an argument or environment."""
    value = path if path is not None else os.environ.get(
        "BATADAL_NORMAL_CSV"
    )
    if value is None:
        raise ValueError(
            "Set BATADAL_NORMAL_CSV to the official Training Dataset 1 "
            "CSV, or pass its path explicitly."
        )

    result = Path(value).expanduser().resolve()
    if not result.is_file():
        raise FileNotFoundError(f"BATADAL normal CSV not found: {result}")
    return result


def load_normal_csv(
    path: str | Path | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Load the normal-only BATADAL dataset and validate its schema.

    The timestamp and ATT_FLAG columns are metadata, never model features.
    The expected ATT_FLAG value for this normal file is zero. Timestamps are
    parsed explicitly as day/month/year/hour to avoid locale ambiguity.
    """
    csv_path = resolve_normal_csv(path)
    frame = pd.read_csv(csv_path)

    if TIMESTAMP_COLUMN not in frame.columns:
        raise ValueError(
            f"Missing required timestamp column {TIMESTAMP_COLUMN!r}."
        )

    frame[TIMESTAMP_COLUMN] = pd.to_datetime(
        frame[TIMESTAMP_COLUMN].astype(str),
        format=TIMESTAMP_FORMAT,
        errors="coerce",
    )
    if frame[TIMESTAMP_COLUMN].isna().any():
        raise ValueError("Invalid BATADAL timestamps found.")

    if frame[TIMESTAMP_COLUMN].duplicated().any():
        raise ValueError("Duplicate BATADAL timestamps found.")
    if not frame[TIMESTAMP_COLUMN].is_monotonic_increasing:
        raise ValueError("BATADAL timestamps are not increasing.")

    metadata = {TIMESTAMP_COLUMN} | KNOWN_METADATA_COLUMNS
    feature_columns = [
        column for column in frame.columns if column not in metadata
    ]
    if not feature_columns:
        raise ValueError("No process feature columns found.")

    for column in feature_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    values = frame[feature_columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(
            "Process features contain missing or non-finite values."
        )

    if "ATT_FLAG" in frame.columns:
        flags = pd.to_numeric(frame["ATT_FLAG"], errors="coerce")
        if flags.isna().any():
            raise ValueError("ATT_FLAG contains invalid values.")
        if not flags.eq(0).all():
            raise ValueError(
                "Expected Training Dataset 1 to have ATT_FLAG=0 throughout."
            )
        frame["ATT_FLAG"] = flags.astype("int8")

    return frame, feature_columns

def load_test_csv(
    path: str | Path,
    expected_features: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Load unlabeled BATADAL test telemetry; never load attack intervals."""
    csv_path = Path(path).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"BATADAL test CSV not found: {csv_path}")

    frame = pd.read_csv(csv_path)

    if TIMESTAMP_COLUMN not in frame.columns:
        raise ValueError(
            f"Missing required timestamp column {TIMESTAMP_COLUMN!r}."
        )

    frame[TIMESTAMP_COLUMN] = pd.to_datetime(
        frame[TIMESTAMP_COLUMN].astype(str),
        format=TIMESTAMP_FORMAT,
        errors="coerce",
    )
    if frame[TIMESTAMP_COLUMN].isna().any():
        raise ValueError("Invalid BATADAL test timestamps.")
    if frame[TIMESTAMP_COLUMN].duplicated().any():
        raise ValueError("Duplicate BATADAL test timestamps.")
    if not frame[TIMESTAMP_COLUMN].is_monotonic_increasing:
        raise ValueError("BATADAL test timestamps are not increasing.")

    features = [column for column in frame.columns if column != TIMESTAMP_COLUMN]

    # Do not silently accept labels or metadata in the test feature matrix.
    forbidden = {
        column for column in features
        if any(term in column.lower() for term in ("label", "attack", "flag"))
    }
    if forbidden:
        raise ValueError(
            f"Unexpected label/metadata columns in test telemetry: "
            f"{sorted(forbidden)}"
        )

    if features != expected_features:
        raise ValueError(
            "Test feature columns/order differ from Training Dataset 1."
        )

    for column in features:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    values = frame[features].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(
            "BATADAL test features contain missing or non-finite values."
        )

    return frame, features



def describe_normal_csv(path: str | Path | None = None) -> None:
    """Print a concise validation summary for Training Dataset 1."""
    csv_path = resolve_normal_csv(path)
    frame, feature_columns = load_normal_csv(csv_path)

    gaps = (
        frame[TIMESTAMP_COLUMN]
        .diff()
        .dt.total_seconds()
        .dropna()
        .div(3600)
    )

    print(f"File: {csv_path}")
    print(f"Rows: {len(frame)}")
    print(f"Process features: {len(feature_columns)}")
    print(f"Feature columns: {feature_columns}")
    print(f"Missing cells: {int(frame.isna().sum().sum())}")
    print(
        "Timestamp range: "
        f"{frame[TIMESTAMP_COLUMN].iloc[0]} to "
        f"{frame[TIMESTAMP_COLUMN].iloc[-1]}"
    )
    print(
        "Interval hours: "
        f"median={gaps.median():g}, min={gaps.min():g}, max={gaps.max():g}"
    )
    if "ATT_FLAG" in frame.columns:
        print(
            "ATT_FLAG counts: "
            f"{frame['ATT_FLAG'].value_counts().to_dict()}"
        )


if __name__ == "__main__":
    describe_normal_csv()
