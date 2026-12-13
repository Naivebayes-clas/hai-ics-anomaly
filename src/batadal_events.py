"""Timestamp-aligned BATADAL attack interval and alarm metrics.

Event start/end timestamps are inclusive and must match telemetry samples
exactly. Each sample represents the following observed sampling interval
for duration calculations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.event_metrics import alarm_intervals, row_exposure_seconds


def labels_from_intervals(
    timestamps: pd.Series,
    intervals: list[tuple[str | pd.Timestamp, str | pd.Timestamp]],
) -> np.ndarray:
    """Create binary labels from inclusive, sample-aligned event intervals."""
    times = pd.to_datetime(timestamps, errors="coerce").reset_index(drop=True)

    if times.isna().any():
        raise ValueError("Telemetry timestamps contain invalid values.")
    if times.duplicated().any() or not times.is_monotonic_increasing:
        raise ValueError("Telemetry timestamps must be unique and increasing.")

    labels = np.zeros(len(times), dtype=np.int8)
    previous_end = -1

    for number, (start_value, end_value) in enumerate(intervals, start=1):
        start = pd.Timestamp(start_value)
        end = pd.Timestamp(end_value)

        if pd.isna(start) or pd.isna(end) or end < start:
            raise ValueError(f"Attack interval {number} has invalid bounds.")

        start_index = int(times.searchsorted(start))
        end_index = int(times.searchsorted(end))

        if (
            start_index >= len(times)
            or end_index >= len(times)
            or times.iloc[start_index] != start
            or times.iloc[end_index] != end
        ):
            raise ValueError(
                f"Attack interval {number} endpoints must match telemetry "
                "timestamps exactly."
            )

        if start_index <= previous_end:
            raise ValueError(
                "Attack intervals must be ordered and non-overlapping."
            )

        labels[start_index:end_index + 1] = 1
        previous_end = end_index

    return labels


def evaluate_attack_events(
    timestamps: pd.Series,
    alarm: np.ndarray,
    intervals: list[tuple[str | pd.Timestamp, str | pd.Timestamp]],
    max_gap_seconds: float,
) -> list[dict]:
    """Report alarm state and activation timing for each inclusive interval."""
    times = pd.to_datetime(timestamps, errors="coerce").reset_index(drop=True)
    alarm = np.asarray(alarm, dtype=int)

    if times.isna().any():
        raise ValueError("Telemetry timestamps contain invalid values.")
    if alarm.ndim != 1 or len(alarm) != len(times):
        raise ValueError("alarm and timestamps must have equal 1-D length.")
    if not set(np.unique(alarm)).issubset({0, 1}):
        raise ValueError("alarm must contain only 0 and 1.")
    if times.duplicated().any() or not times.is_monotonic_increasing:
        raise ValueError("Telemetry timestamps must be unique and increasing.")

    durations = row_exposure_seconds(times, max_gap_seconds)
    episodes = alarm_intervals(alarm)
    results = []
    previous_end_index = -1

    for number, (start_value, end_value) in enumerate(intervals, start=1):
        start = pd.Timestamp(start_value)
        end = pd.Timestamp(end_value)

        if pd.isna(start) or pd.isna(end) or end < start:
            raise ValueError(f"Attack interval {number} has invalid bounds.")

        start_index = int(times.searchsorted(start))
        end_index = int(times.searchsorted(end))

        if (
            start_index >= len(times)
            or end_index >= len(times)
            or times.iloc[start_index] != start
            or times.iloc[end_index] != end
        ):
            raise ValueError(
                f"Attack interval {number} endpoints must match telemetry "
                "timestamps exactly."
            )
        if start_index <= previous_end_index:
            raise ValueError(
                "Attack intervals must be ordered and non-overlapping."
            )

        event_alarm = alarm[start_index:end_index + 1]
        event_durations = durations[start_index:end_index + 1]

        overlapping_episodes = [
            (episode_start, episode_end)
            for episode_start, episode_end in episodes
            if episode_start <= end_index and episode_end > start_index
        ]
        new_activations = [
            episode_start
            for episode_start, _episode_end in overlapping_episodes
            if start_index <= episode_start <= end_index
        ]

        active_at_onset = bool(alarm[start_index])

        # A pre-existing alarm must be part of an episode that began before
        # onset and remains active at the onset sample. An alarm on only the
        # previous sample, cleared at onset, does not cover this event.
        preexisting = any(
            episode_start < start_index < episode_end
            for episode_start, episode_end in episodes
        )
        covered = bool(event_alarm.any())

        if preexisting and new_activations:
            attribution = "preexisting_and_new"
        elif preexisting:
            attribution = "preexisting_only"
        elif new_activations:
            attribution = "new_activation"
        elif covered:
            attribution = "covered_without_activation"
        else:
            attribution = "uncovered"

        event_seconds = float(event_durations.sum())
        alarmed_seconds = float(np.sum(event_durations * event_alarm))
        first_activation = new_activations[0] if new_activations else None

        results.append({
            "event_number": number,
            "start_row": start_index,
            "end_row_inclusive": end_index,
            "start_timestamp": times.iloc[start_index],
            "end_timestamp": times.iloc[end_index],
            "alarm_active_at_onset": active_at_onset,
            "alarm_preexisting_before_onset": preexisting,
            "new_activation_during_event": bool(new_activations),
            "event_covered_by_alarm": covered,
            "alarm_attribution": attribution,
            "new_activation_delay_seconds": (
                float(
                    (
                        times.iloc[first_activation]
                        - times.iloc[start_index]
                    ).total_seconds()
                )
                if first_activation is not None
                else np.nan
            ),
            "event_duration_seconds": event_seconds,
            "event_fraction_time_alarmed": (
                alarmed_seconds / event_seconds if event_seconds else 0.0
            ),
            "overlapping_alarm_episodes": len(overlapping_episodes),
        })

        previous_end_index = end_index

    return results
