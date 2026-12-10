"""Unit tests for benchmark helpers using synthetic data only."""
import numpy as np
import pandas as pd

from src.benchmark import (
    alarm_state,
    binary_metrics,
    evaluate_test,
    load_test_pair,
    positive_intervals,
    validate_sensor_frame,
    write_reports,
)


def test_validate_sensor_frame_checks_schema_and_values():
    frame = pd.DataFrame({
        "timestamp": ["2022-01-01 00:00:01", "2022-01-01 00:00:02"],
        "sensor_a": [1.0, 2.0],
    })

    loaded, features = validate_sensor_frame(frame)

    assert features == ["sensor_a"]
    assert len(loaded) == 2
    assert pd.api.types.is_datetime64_any_dtype(loaded["timestamp"])


def test_alarm_state_requires_consecutive_samples():
    timestamps = pd.Series(pd.date_range("2022-01-01", periods=5, freq="s"))
    scores = np.array([2.0, 0.0, 2.0, 2.0, 0.0])

    alarms, starts = alarm_state(
        scores=scores,
        timestamps=timestamps,
        threshold=1.0,
        trigger_samples=2,
        clear_samples=1,
        clear_threshold=0.5,
        max_gap_seconds=2.0,
    )

    assert alarms.tolist() == [0, 0, 0, 1, 0]
    assert starts == [3]


def test_alarm_persistence_resets_after_large_time_gap():
    timestamps = pd.Series(pd.to_datetime([
        "2022-01-01 00:00:00",
        "2022-01-01 00:00:01",
        "2022-01-01 00:01:00",
    ]))
    scores = np.array([2.0, 0.0, 2.0])

    alarms, starts = alarm_state(
        scores=scores,
        timestamps=timestamps,
        threshold=1.0,
        trigger_samples=2,
        clear_samples=2,
        clear_threshold=0.5,
        max_gap_seconds=2.0,
    )

    assert alarms.tolist() == [0, 0, 0]
    assert starts == []


def test_binary_metrics_known_values():
    result = binary_metrics(
        truth=np.array([1, 1, 0, 0]),
        prediction=np.array([1, 0, 1, 0]),
    )

    assert result["tp"] == 1
    assert result["fp"] == 1
    assert result["fn"] == 1
    assert result["tn"] == 1
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
    assert result["f1"] == 0.5
    assert result["normal_sample_far"] == 0.5


def test_positive_intervals_finds_disjoint_events():
    assert positive_intervals(np.array([0, 1, 1, 0, 1, 0])) == [
        (1, 3),
        (4, 5),
    ]


def test_load_test_pair_accepts_minute_resolution_labels(tmp_path):
    sensor_path = tmp_path / "test.csv"
    label_path = tmp_path / "labels.csv"

    pd.DataFrame({
        "timestamp": ["2022-01-01 00:00:01", "2022-01-01 00:00:02"],
        "sensor_a": [1.0, 2.0],
    }).to_csv(sensor_path, index=False)
    pd.DataFrame({
        "timestamp": ["2022-01-01 00:00", "2022-01-01 00:00"],
        "label": [0, 1],
    }).to_csv(label_path, index=False)

    result = load_test_pair(
        sensor_path,
        label_path,
        expected_features=["sensor_a"],
    )

    assert result["label"].tolist() == [0, 1]


def test_evaluate_test_attributes_attacks_and_writes_rows(capsys):
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2022-01-01", periods=5, freq="s"),
        "sensor_a": [0.0] * 5,
        "label": [0, 1, 1, 0, 1],
    })

    # Synthetic deterministic scores: one alarm in each attack event.
    models = {
        "synthetic": {
            "threshold": 1.0,
            "score": lambda X: np.array([0.0, 2.0, 2.0, 0.0, 2.0]),
        }
    }
    cfg = {
        "alarm_trigger_samples": 1,
        "alarm_clear_samples": 1,
        "alarm_clear_threshold_ratio": 0.5,
        "max_contiguous_gap_seconds": 2.0,
    }

    point_rows, event_rows = evaluate_test(
        name="synthetic-test",
        frame=frame,
        feature_columns=["sensor_a"],
        models=models,
        cfg=cfg,
    )

    assert len(point_rows) == 1
    assert point_rows[0]["tp"] == 3
    assert len(event_rows) == 2
    assert all(row["event_covered_by_alarm"] for row in event_rows)
    assert all(
        row["alarm_attribution"] == "new_activation"
        for row in event_rows
    )


def test_write_reports_creates_readable_csvs(tmp_path):
    paths = write_reports(
        tmp_path / "reports",
        validation_rows=[{"method": "pca", "far": 0.1}],
        point_rows=[{"test_file": "test1", "f1": 0.5}],
        event_rows=[{"event_number": 1, "alarm_attribution": "new_activation"}],
    )

    assert set(paths) == {
        "normal_validation",
        "test_metrics",
        "event_metrics",
    }
    for path in paths.values():
        assert path.is_file()
        assert len(pd.read_csv(path)) == 1
