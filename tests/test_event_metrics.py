"""Tests for timestamp-aware alarm and event metrics."""
import numpy as np
import pandas as pd

from src.event_metrics import (
    alarm_intervals,
    attribute_attack_events,
    positive_intervals,
    row_exposure_seconds,
    summarize_alarm_stream,
)


def times(n):
    return pd.Series(
        pd.date_range("2022-01-01", periods=n, freq="s")
    )


def test_positive_and_alarm_intervals():
    assert positive_intervals(np.array([0, 1, 1, 0, 1])) == [
        (1, 3),
        (4, 5),
    ]
    assert alarm_intervals(np.array([0, 1, 1, 0, 1])) == [
        (1, 3),
        (4, 5),
    ]


def test_alarm_active_before_event_is_not_new_activation():
    truth = np.array([0, 0, 1, 1, 0])
    alarm = np.array([0, 1, 1, 1, 0])

    result = attribute_attack_events(truth, alarm, times(5))[0]

    assert result["alarm_active_at_onset"] is True
    assert result["new_activation_during_event"] is False
    assert result["event_covered_by_alarm"] is True
    assert result["alarm_attribution"] == "preexisting_only"
    assert np.isnan(result["new_activation_delay_seconds"])


def test_new_alarm_during_event_is_attributed_and_delayed():
    truth = np.array([0, 0, 1, 1, 1, 0])
    alarm = np.array([0, 0, 0, 1, 1, 0])

    result = attribute_attack_events(truth, alarm, times(6))[0]

    assert result["alarm_active_at_onset"] is False
    assert result["new_activation_during_event"] is True
    assert result["event_covered_by_alarm"] is True
    assert result["alarm_attribution"] == "new_activation"
    assert result["new_activation_delay_seconds"] == 1.0


def test_separate_events_distinguish_preexisting_alarm():
    truth = np.array([0, 1, 1, 0, 1, 1, 0])
    alarm = np.array([0, 1, 1, 1, 1, 1, 0])

    first, second = attribute_attack_events(truth, alarm, times(7))

    assert first["alarm_attribution"] == "new_activation"
    assert second["alarm_attribution"] == "preexisting_only"


def test_alarm_duration_and_false_episode_start():
    truth = np.array([0, 0, 1, 1, 0])
    alarm = np.array([0, 1, 1, 1, 0])

    summary = summarize_alarm_stream(truth, alarm, times(5))

    assert summary["alarm_episodes"] == 1
    assert summary["false_alarm_episode_starts_on_normal"] == 1
    assert summary["observed_hours"] > 0
    assert summary["alarm_hours"] > 0
    assert summary["longest_alarm_episode_seconds"] == 3.0


def test_large_timestamp_gap_is_excluded_from_exposure():
    timestamps = pd.Series(pd.to_datetime([
        "2022-01-01 00:00:00",
        "2022-01-01 00:00:01",
        "2022-01-01 00:10:00",
        "2022-01-01 00:10:01",
    ]))

    exposure = row_exposure_seconds(timestamps, max_gap_seconds=2.0)

    assert exposure.tolist() == [1.0, 0.0, 1.0, 1.0]
