"""Tests for LOSO normal-validation metrics."""
import numpy as np
import pandas as pd

from src.normal_validation import summarize_validation


def test_summarize_validation_reports_raw_and_persistent_alarm_rates():
    timestamps = pd.Series(
        pd.date_range("2022-01-01", periods=6, freq="s")
    )
    scores = np.array([0.0, 2.0, 2.0, 0.0, 2.0, 0.0])
    alarms = np.array([0, 1, 1, 0, 1, 0])

    result = summarize_validation(
        fold="synthetic-train.csv",
        method="synthetic",
        threshold=1.0,
        scores=scores,
        alarms=alarms,
        activation_indices=[1, 4],
        timestamps=timestamps,
        validation_start=2,
        max_gap_seconds=2.0,
    )

    assert result["calibration_rows"] == 2
    assert result["validation_rows"] == 4
    assert result["raw_score_far"] == 0.5
    assert result["persistent_alarm_sample_far"] == 0.5
    assert result["alarm_active_at_validation_start"] is True
    assert result["new_alarm_episodes_in_validation"] == 1
    assert result["validation_observed_hours"] > 0
    assert result["validation_fraction_time_alarmed"] == 0.5


def test_large_gap_is_excluded_from_validation_time():
    timestamps = pd.Series(pd.to_datetime([
        "2022-01-01 00:00:00",
        "2022-01-01 00:00:01",
        "2022-01-01 00:10:00",
        "2022-01-01 00:10:01",
    ]))
    scores = np.zeros(4)
    alarms = np.array([0, 0, 1, 1])

    result = summarize_validation(
        fold="synthetic-train.csv",
        method="synthetic",
        threshold=1.0,
        scores=scores,
        alarms=alarms,
        activation_indices=[2],
        timestamps=timestamps,
        validation_start=2,
        max_gap_seconds=2.0,
    )

    # The ten-minute gap is excluded from observed validation exposure.
    assert result["validation_observed_hours"] > 0
    assert result["validation_fraction_time_alarmed"] == 1.0
