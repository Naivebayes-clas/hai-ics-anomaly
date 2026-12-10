"""Synthetic end-to-end smoke test for benchmark report generation."""
import pandas as pd

from src.benchmark import evaluate_test, load_test_pair, write_reports


def test_synthetic_test_data_runs_through_metrics_and_report_writing(tmp_path):
    sensor_path = tmp_path / "synthetic-test.csv"
    label_path = tmp_path / "synthetic-labels.csv"

    timestamps = pd.date_range(
        "2022-01-01 00:00:01",
        periods=5,
        freq="s",
    )

    pd.DataFrame({
        "timestamp": timestamps,
        "sensor_a": [0.0] * 5,
    }).to_csv(sensor_path, index=False)

    pd.DataFrame({
        "timestamp": timestamps,
        "label": [0, 1, 1, 0, 1],
    }).to_csv(label_path, index=False)

    frame = load_test_pair(
        sensor_path,
        label_path,
        expected_features=["sensor_a"],
    )

    # Deterministic synthetic scores: one alarm during each labeled event.
    models = {
        "synthetic": {
            "threshold": 1.0,
            "score": lambda X: [0.0, 2.0, 2.0, 0.0, 2.0],
        }
    }
    config = {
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
        cfg=config,
    )

    output_dir = tmp_path / "reports"
    paths = write_reports(
        output_dir,
        validation_rows=[{"method": "synthetic", "sample_far": 0.0}],
        point_rows=point_rows,
        event_rows=event_rows,
    )

    assert set(paths) == {
        "normal_validation",
        "test_metrics",
        "event_metrics",
    }
    assert all(path.is_file() for path in paths.values())

    saved_points = pd.read_csv(paths["test_metrics"])
    saved_events = pd.read_csv(paths["event_metrics"])

    assert len(saved_points) == 1
    assert saved_points.loc[0, "tp"] == 3
    assert len(saved_events) == 2
    assert saved_events["event_covered_by_alarm"].all()
    assert set(saved_events["alarm_attribution"]) == {"new_activation"}
