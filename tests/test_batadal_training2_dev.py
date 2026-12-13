"""Synthetic tests for BATADAL Dataset 2 development metrics."""
import numpy as np
import pandas as pd
import pytest

from src.batadal_training2_dev import (
    load_training2_dev,
    summarize_training2,
)


def test_loader_strips_header_whitespace_and_keeps_unknown_flag(tmp_path):
    path = tmp_path / "dataset2.csv"
    pd.DataFrame({
        "DATETIME": ["04/07/16 00", "04/07/16 01"],
        " FLOW_A": [1.0, 2.0],
        " ATT_FLAG": [-999, 1],
    }).to_csv(path, index=False)

    frame, features = load_training2_dev(path, ["FLOW_A"])

    assert features == ["FLOW_A"]
    assert frame["ATT_FLAG"].tolist() == [-999, 1]


def test_summary_does_not_count_unlabeled_rows_as_normal():
    times = pd.Series(pd.date_range("2016-07-04", periods=5, freq="h"))
    frame = pd.DataFrame({
        "DATETIME": times,
        "ATT_FLAG": [-999, 1, 1, -999, -999],
    })
    alarm = np.array([1, 0, 1, 1, 0])
    activations = [0, 2, 3]

    summary, events = summarize_training2(
        frame=frame,
        alarm=alarm,
        activations=activations,
        max_gap_seconds=5400,
    )

    assert summary["attack_flagged_rows_approximate"] == 2
    assert summary["unlabeled_rows"] == 3
    assert summary["attack_flagged_samples_alarmed"] == 1
    assert summary["unlabeled_samples_alarmed"] == 2
    assert summary["unlabeled_sample_alarm_fraction"] == pytest.approx(2 / 3)
    assert "false_positive" not in " ".join(summary.keys())
    assert len(events) == 1
    assert events[0]["label_quality"] == "approximate ATT_FLAG reference"


def test_all_unknown_data_has_nan_attack_recall():
    times = pd.Series(pd.date_range("2016-07-04", periods=3, freq="h"))
    frame = pd.DataFrame({
        "DATETIME": times,
        "ATT_FLAG": [-999, -999, -999],
    })

    summary, events = summarize_training2(
        frame=frame,
        alarm=np.array([0, 1, 0]),
        activations=[1],
        max_gap_seconds=5400,
    )

    assert np.isnan(summary["attack_flagged_sample_recall_approximate"])
    assert summary["unlabeled_samples_alarmed"] == 1
    assert events == []
