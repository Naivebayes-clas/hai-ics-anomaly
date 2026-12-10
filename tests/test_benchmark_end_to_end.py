"""End-to-end benchmark test using synthetic CSVs only."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import src.benchmark as benchmark


def write_sensor_csv(path: Path, values: np.ndarray, start: str) -> None:
    timestamps = pd.date_range(start, periods=len(values), freq="s")
    frame = pd.DataFrame(values, columns=["sensor_a", "sensor_b", "sensor_c"])
    frame.insert(0, "timestamp", timestamps)
    frame.to_csv(path, index=False)


def test_main_runs_synthetic_dataset_and_writes_reports(
    tmp_path,
    monkeypatch,
):
    data_dir = tmp_path / "synthetic_data"
    data_dir.mkdir()

    rng = np.random.default_rng(42)

    # Four small training runs. The benchmark fits on train1-train3 and uses
    # separate halves of train4 for threshold calibration and validation.
    for run in range(1, 5):
        values = rng.normal(loc=0.0, scale=1.0, size=(80, 3))
        write_sensor_csv(
            data_dir / f"hai-train{run}.csv",
            values,
            start=f"2022-01-0{run} 00:00:00",
        )

    # Test 1 has two synthetic attack intervals; test 2 has one.
    labels_by_test = {
        1: [0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0],
        2: [0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
    }

    for test_number, labels in labels_by_test.items():
        values = rng.normal(loc=0.0, scale=1.0, size=(len(labels), 3))
        labels_array = np.asarray(labels, dtype=int)
        values[labels_array == 1] += 4.0

        timestamps = pd.date_range(
            f"2022-02-0{test_number} 00:00:00",
            periods=len(labels),
            freq="s",
        )

        sensor_frame = pd.DataFrame(
            values,
            columns=["sensor_a", "sensor_b", "sensor_c"],
        )
        sensor_frame.insert(0, "timestamp", timestamps)
        sensor_frame.to_csv(
            data_dir / f"hai-test{test_number}.csv",
            index=False,
        )

        pd.DataFrame({
            "timestamp": timestamps,
            "label": labels,
        }).to_csv(
            data_dir / f"label-test{test_number}.csv",
            index=False,
        )

    config = {
        "train_rows_per_file": 40,
        "pca_components": 2,
        "isolation_forest_estimators": 10,
        "threshold_percentile": 90.0,
        "alarm_trigger_samples": 1,
        "alarm_clear_samples": 1,
        "alarm_clear_threshold_ratio": 0.8,
        "max_contiguous_gap_seconds": 2.0,
        "random_seed": 42,
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    # main() normally writes reports beside the repository. Give it a
    # temporary synthetic project root so the test can't touch real reports.
    fake_project_root = tmp_path / "fake_project"
    fake_src_dir = fake_project_root / "src"
    fake_src_dir.mkdir(parents=True)
    fake_benchmark_file = fake_src_dir / "benchmark.py"
    fake_benchmark_file.touch()

    monkeypatch.setattr(
        benchmark,
        "__file__",
        str(fake_benchmark_file),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--data-dir",
            str(data_dir),
            "--config",
            str(config_path),
        ],
    )

    benchmark.main()

    reports_dir = fake_project_root / "reports"
    expected_reports = {
        "normal_validation.csv",
        "test_metrics.csv",
        "event_metrics.csv",
    }
    assert expected_reports.issubset(
        {path.name for path in reports_dir.iterdir()}
    )

    validation = pd.read_csv(reports_dir / "normal_validation.csv")
    point_metrics = pd.read_csv(reports_dir / "test_metrics.csv")
    event_metrics = pd.read_csv(reports_dir / "event_metrics.csv")

    assert len(validation) == 2  # two detectors
    assert len(point_metrics) == 4  # two detectors × two test files
    assert len(event_metrics) == 6  # three attacks × two detectors

    assert set(validation["method"]) == {"pca", "isolation_forest"}
    assert set(point_metrics["test_file"]) == {"test1", "test2"}
    assert set(event_metrics["alarm_attribution"]).issubset({
        "uncovered",
        "new_activation",
        "preexisting_only",
        "preexisting_and_new",
        "covered_without_activation",
    })
