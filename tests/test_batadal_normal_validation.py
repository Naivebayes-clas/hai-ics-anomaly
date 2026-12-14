"""Synthetic tests for BATADAL normal-only chronological validation."""
import numpy as np
import pandas as pd

from src.batadal_normal_validation import (
    alarm_durations,
    alarm_state,
    validate_normal,
)
from src.batadal_normal_validation import training_gap_limit_seconds


def test_training_gap_limit_uses_training_median_interval():
    timestamps = pd.Series(
        pd.date_range("2022-01-01", periods=4, freq="h")
    )

    assert training_gap_limit_seconds(timestamps, 1.5) == 5400.0

def test_alarm_state_uses_hysteresis_and_consecutive_samples():
    times = pd.Series(pd.date_range("2022-01-01", periods=7, freq="h"))
    scores = np.array([0.0, 2.0, 2.0, 1.0, 0.0, 0.0, 2.0])

    alarm, starts = alarm_state(
        scores=scores,
        timestamps=times,
        activation_threshold=1.5,
        clear_threshold=0.5,
        trigger_samples=2,
        clear_samples=2,
        max_gap_seconds=5400,
    )

    assert alarm.tolist() == [0, 0, 1, 1, 1, 0, 0]
    assert starts == [2]


def test_gap_resets_trigger_counter():
    times = pd.Series(pd.to_datetime([
        "2022-01-01 00:00",
        "2022-01-01 01:00",
        "2022-01-01 05:00",
    ]))
    scores = np.array([2.0, 0.0, 2.0])

    alarm, starts = alarm_state(
        scores=scores,
        timestamps=times,
        activation_threshold=1.0,
        clear_threshold=0.5,
        trigger_samples=2,
        clear_samples=2,
        max_gap_seconds=5400,
    )

    assert alarm.tolist() == [0, 0, 0]
    assert starts == []


def test_alarm_durations_counts_hourly_episode():
    alarm = np.array([0, 1, 1, 0])
    exposure = np.array([3600.0, 3600.0, 3600.0, 3600.0])

    assert alarm_durations(alarm, exposure) == [7200.0]


def test_validate_normal_returns_two_model_rows():
    rng = np.random.default_rng(123)
    n = 120
    frame = pd.DataFrame(
        rng.normal(size=(n, 3)),
        columns=["sensor_a", "sensor_b", "sensor_c"],
    )
    frame.insert(
        0,
        "DATETIME",
        pd.date_range("2014-01-01", periods=n, freq="h"),
    )

    config = {
        "chronological_fit_fraction": 0.60,
        "chronological_calibration_fraction": 0.20,
        "pca_components": 2,
        "isolation_forest_estimators": 10,
        "random_seed": 42,
        "activation_percentile": 99.0,
        "clear_percentile": 95.0,
        "alarm_trigger_observed_samples": 3,
        "alarm_clear_observed_samples": 3,
        "gap_reset_multiplier_of_training_median_interval": 1.5,
    }

    result = validate_normal(
        frame,
        ["sensor_a", "sensor_b", "sensor_c"],
        config,
    )

    assert set(result["method"]) == {"pca", "isolation_forest"}
    assert (result["fit_rows"] == 72).all()
    assert (result["calibration_rows"] == 24).all()
    assert (result["validation_rows"] == 24).all()
    assert result["activation_threshold"].gt(
        result["clear_threshold"]
    ).all()
    assert result["validation_fraction_time_alarmed"].between(0, 1).all()
