"""Lightweight tests for HAI CSV parsing and timestamp alignment."""
import pandas as pd
import pytest

from src.hai_data import load_labeled_test_run, load_training_run


FEATURES = ["sensor_a", "sensor_b"]


def write_sensor_csv(path, timestamps):
    pd.DataFrame(
        {
            "timestamp": timestamps,
            "sensor_a": [1.0] * len(timestamps),
            "sensor_b": [2.0] * len(timestamps),
        }
    ).to_csv(path, index=False)


def test_load_training_run(tmp_path):
    path = tmp_path / "train.csv"
    write_sensor_csv(
        path,
        ["2022-08-01 00:00:01", "2022-08-01 00:00:02"],
    )

    frame, features = load_training_run(path)

    assert features == FEATURES
    assert len(frame) == 2
    assert pd.api.types.is_datetime64_any_dtype(frame["timestamp"])


def test_test_labels_align_exactly_by_timestamp(tmp_path):
    sensor_path = tmp_path / "test.csv"
    label_path = tmp_path / "labels.csv"
    times = ["2022-08-01 00:00:01", "2022-08-01 00:00:02"]

    write_sensor_csv(sensor_path, times)
    pd.DataFrame(
        {"timestamp": times, "label": [0, 1]}
    ).to_csv(label_path, index=False)

    frame, _ = load_labeled_test_run(sensor_path, label_path)

    assert frame["label"].tolist() == [0, 1]


def test_test2_style_minute_labels_align_by_row(tmp_path):
    sensor_path = tmp_path / "test.csv"
    label_path = tmp_path / "labels.csv"

    write_sensor_csv(
        sensor_path,
        ["2022-08-01 00:00:01", "2022-08-01 00:00:02"],
    )
    pd.DataFrame(
        {
            "timestamp": ["2022-08-01 00:00", "2022-08-01 00:00"],
            "label": [0, 1],
        }
    ).to_csv(label_path, index=False)

    frame, _ = load_labeled_test_run(sensor_path, label_path)

    assert frame["label"].tolist() == [0, 1]


def test_reject_misaligned_timestamps(tmp_path):
    sensor_path = tmp_path / "test.csv"
    label_path = tmp_path / "labels.csv"

    write_sensor_csv(
        sensor_path,
        ["2022-08-01 00:00:01", "2022-08-01 00:00:02"],
    )
    pd.DataFrame(
        {
            "timestamp": ["2022-08-01 00:00", "2022-08-01 00:01"],
            "label": [0, 1],
        }
    ).to_csv(label_path, index=False)

    with pytest.raises(ValueError, match="timestamps do not align"):
        load_labeled_test_run(sensor_path, label_path)


def test_reject_nonbinary_labels(tmp_path):
    sensor_path = tmp_path / "test.csv"
    label_path = tmp_path / "labels.csv"
    times = ["2022-08-01 00:00:01", "2022-08-01 00:00:02"]

    write_sensor_csv(sensor_path, times)
    pd.DataFrame(
        {"timestamp": times, "label": [0, 2]}
    ).to_csv(label_path, index=False)

    with pytest.raises(ValueError, match="binary labels"):
        load_labeled_test_run(sensor_path, label_path)
