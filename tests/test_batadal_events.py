"""Synthetic tests for BATADAL event labels and alarm attribution."""
import numpy as np
import pandas as pd
import pytest

from src.batadal_events import (
    evaluate_attack_events,
    labels_from_intervals,
)


def hourly_times(count):
    return pd.Series(pd.date_range("2017-01-01", periods=count, freq="h"))


def test_labels_use_inclusive_aligned_endpoints():
    times = hourly_times(6)
    labels = labels_from_intervals(
        times,
        [(times.iloc[1], times.iloc[3])],
    )
    assert labels.tolist() == [0, 1, 1, 1, 0, 0]


def test_event_new_activation_delay_and_duration():
    times = hourly_times(6)
    alarm = np.array([0, 0, 1, 1, 0, 0])

    result = evaluate_attack_events(
        timestamps=times,
        alarm=alarm,
        intervals=[(times.iloc[1], times.iloc[3])],
        max_gap_seconds=5400,
    )[0]

    assert result["alarm_attribution"] == "new_activation"
    assert result["alarm_active_at_onset"] is False
    assert result["new_activation_delay_seconds"] == 3600.0
    assert result["event_duration_seconds"] == 3 * 3600.0
    assert result["event_fraction_time_alarmed"] == pytest.approx(2 / 3)


def test_preexisting_alarm_is_not_a_new_event_activation():
    times = hourly_times(6)
    alarm = np.array([0, 1, 1, 1, 0, 0])

    result = evaluate_attack_events(
        timestamps=times,
        alarm=alarm,
        intervals=[(times.iloc[2], times.iloc[3])],
        max_gap_seconds=5400,
    )[0]

    assert result["alarm_preexisting_before_onset"] is True
    assert result["alarm_active_at_onset"] is True
    assert result["new_activation_during_event"] is False
    assert result["alarm_attribution"] == "preexisting_only"


def test_gap_exposure_is_excluded_from_event_duration():
    times = pd.Series(pd.to_datetime([
        "2017-01-01 00:00",
        "2017-01-01 01:00",
        "2017-01-01 10:00",
        "2017-01-01 11:00",
    ]))
    alarm = np.array([0, 1, 1, 1])

    result = evaluate_attack_events(
        timestamps=times,
        alarm=alarm,
        intervals=[(times.iloc[1], times.iloc[3])],
        max_gap_seconds=5400,
    )[0]

    # The 9-hour gap is excluded; three observed hourly intervals remain.
    assert result["event_duration_seconds"] == 2 * 3600.0
    assert result["event_fraction_time_alarmed"] == pytest.approx(1.0)


def test_rejects_unaligned_event_endpoints():
    times = hourly_times(4)

    with pytest.raises(ValueError, match="match telemetry timestamps"):
        labels_from_intervals(
            times,
            [(times.iloc[1] + pd.Timedelta(minutes=30), times.iloc[2])],
        )


def test_alarm_cleared_at_event_onset_is_not_preexisting_coverage():
    times = hourly_times(5)
    alarm = np.array([0, 0, 1, 0, 0])

    result = evaluate_attack_events(
        timestamps=times,
        alarm=alarm,
        intervals=[(times.iloc[3], times.iloc[4])],
        max_gap_seconds=5400,
    )[0]

    assert result["alarm_active_at_onset"] is False
    assert result["alarm_preexisting_before_onset"] is False
    assert result["event_covered_by_alarm"] is False
    assert result["alarm_attribution"] == "uncovered"
