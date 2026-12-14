"""Synthetic-only tests for BATADAL test evaluation."""
import numpy as np
import pandas as pd

from src.batadal_test_evaluation import evaluate_test_frame


def test_evaluator_reports_point_and_event_metrics():
    times = pd.Series(pd.date_range("2017-01-01", periods=8, freq="h"))
    frame = pd.DataFrame({
        "DATETIME": times,
        "sensor_a": np.zeros(8),
    })
    intervals = [
        (times.iloc[2], times.iloc[3], 8),
        (times.iloc[6], times.iloc[6], 9),
    ]
    models = {
        "synthetic": {
            "score": lambda X: np.array([0, 0, 2, 2, 0, 0, 0, 0], dtype=float),
            "threshold": 1.0,
            "clear_threshold": 0.5,
        }
    }
    config = {
        "gap_reset_multiplier_of_training_median_interval": 1.5,
        "alarm_trigger_observed_samples": 1,
        "alarm_clear_observed_samples": 1,
    }

    point, events = evaluate_test_frame(
        frame=frame,
        feature_columns=["sensor_a"],
        intervals=intervals,
        models=models,
        config=config,
        max_gap_seconds=5400.0,
    )

    assert len(point) == 1
    assert point.loc[0, "tp"] == 2
    assert point.loc[0, "fn"] == 1
    assert len(events) == 2
    assert events.loc[0, "attack_id"] == 8
    assert events.loc[0, "event_covered_by_alarm"]
    assert events.loc[0, "new_activation_during_event"]
    assert events.loc[1, "attack_id"] == 9
    assert not events.loc[1, "event_covered_by_alarm"]


def test_test_gap_uses_frozen_training_gap_limit():
    times = pd.Series(pd.to_datetime([
        "2017-01-01 00:00",
        "2017-01-01 01:00",
        "2017-01-01 04:00",
    ]))
    frame = pd.DataFrame({
        "DATETIME": times,
        "sensor_a": np.zeros(3),
    })
    models = {
        "synthetic": {
            "score": lambda X: np.full(len(X), 2.0),
            "threshold": 1.0,
            "clear_threshold": 0.5,
        }
    }
    config = {
        "alarm_trigger_observed_samples": 3,
        "alarm_clear_observed_samples": 3,
    }

    point, _events = evaluate_test_frame(
        frame=frame,
        feature_columns=["sensor_a"],
        intervals=[],
        models=models,
        config=config,
        max_gap_seconds=5400.0,
    )

    assert point.loc[0, "test_alarm_episodes"] == 0
