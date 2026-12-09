"""Timestamp-aware alarm episode and attack-event metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd


def positive_intervals(labels: np.ndarray) -> list[tuple[int, int]]:
    """Return contiguous positive intervals as half-open [start, end) rows."""
    labels = np.asarray(labels, dtype=int)
    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional.")
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("labels must contain only 0 and 1.")

    starts = np.flatnonzero((labels == 1) & np.r_[True, labels[:-1] == 0])
    ends = np.flatnonzero((labels == 1) & np.r_[labels[1:] == 0, True])
    return [(int(start), int(end) + 1) for start, end in zip(starts, ends)]


def alarm_intervals(alarm: np.ndarray) -> list[tuple[int, int]]:
    """Return contiguous alarm episodes as half-open [start, end) rows."""
    alarm = np.asarray(alarm, dtype=int)
    if alarm.ndim != 1:
        raise ValueError("alarm must be one-dimensional.")
    if not set(np.unique(alarm)).issubset({0, 1}):
        raise ValueError("alarm must contain only 0 and 1.")

    starts = np.flatnonzero((alarm == 1) & np.r_[True, alarm[:-1] == 0])
    ends = np.flatnonzero((alarm == 1) & np.r_[alarm[1:] == 0, True])
    return [(int(start), int(end) + 1) for start, end in zip(starts, ends)]


def row_exposure_seconds(
    timestamps: pd.Series,
    max_gap_seconds: float = 2.0,
) -> np.ndarray:
    """Assign each row the time until the next row, excluding large gaps.

    The last row gets the median valid interval. Gaps greater than
    ``max_gap_seconds`` are excluded from measured exposure rather than
    counted as alarmed or normal time.
    """
    times = pd.to_datetime(timestamps, errors="coerce").reset_index(drop=True)

    if times.isna().any():
        raise ValueError("timestamps contain invalid values.")
    if len(times) == 0:
        return np.array([], dtype=float)
    if max_gap_seconds <= 0:
        raise ValueError("max_gap_seconds must be positive.")

    differences = times.diff().dt.total_seconds().to_numpy()

    if len(times) > 1 and np.any(differences[1:] <= 0):
        raise ValueError("timestamps must be strictly increasing.")

    valid_differences = differences[1:][
        (differences[1:] > 0)
        & (differences[1:] <= max_gap_seconds)
    ]
    typical_interval = (
        float(np.median(valid_differences))
        if len(valid_differences)
        else 1.0
    )

    exposure = np.zeros(len(times), dtype=float)
    if len(times) > 1:
        row_differences = differences[1:]
        exposure[:-1] = np.where(
            (row_differences > 0)
            & (row_differences <= max_gap_seconds),
            row_differences,
            0.0,
        )
    exposure[-1] = typical_interval

    return exposure


def summarize_alarm_stream(
    truth: np.ndarray,
    alarm: np.ndarray,
    timestamps: pd.Series,
    max_gap_seconds: float = 2.0,
) -> dict:
    """Summarize alarm episodes and time-weighted alarm burden."""
    truth = np.asarray(truth, dtype=int)
    alarm = np.asarray(alarm, dtype=int)
    times = pd.to_datetime(timestamps, errors="coerce").reset_index(drop=True)

    if truth.ndim != 1 or alarm.ndim != 1:
        raise ValueError("truth and alarm must be one-dimensional.")
    if len(truth) != len(alarm) or len(alarm) != len(times):
        raise ValueError("truth, alarm, and timestamps must have equal length.")
    if not set(np.unique(truth)).issubset({0, 1}):
        raise ValueError("truth must contain only 0 and 1.")
    if not set(np.unique(alarm)).issubset({0, 1}):
        raise ValueError("alarm must contain only 0 and 1.")

    exposure = row_exposure_seconds(times, max_gap_seconds)
    episodes = alarm_intervals(alarm)

    total_seconds = float(exposure.sum())
    alarm_seconds = float(np.sum(exposure * alarm))
    normal_seconds = float(np.sum(exposure * (truth == 0)))

    episode_durations = [
        float(exposure[start:end].sum())
        for start, end in episodes
    ]
    false_episode_starts = sum(
        1 for start, _end in episodes if truth[start] == 0
    )

    return {
        "alarm_episodes": len(episodes),
        "false_alarm_episode_starts_on_normal": int(false_episode_starts),
        "observed_hours": total_seconds / 3600.0,
        "normal_observed_hours": normal_seconds / 3600.0,
        "alarm_hours": alarm_seconds / 3600.0,
        "fraction_observed_time_alarmed": (
            alarm_seconds / total_seconds if total_seconds else 0.0
        ),
        "fraction_normal_time_alarmed": (
            float(np.sum(exposure * alarm * (truth == 0)) / normal_seconds)
            if normal_seconds
            else np.nan
        ),
        "longest_alarm_episode_seconds": (
            max(episode_durations) if episode_durations else 0.0
        ),
        "mean_alarm_episode_seconds": (
            float(np.mean(episode_durations))
            if episode_durations
            else 0.0
        ),
    }


def attribute_attack_events(
    truth: np.ndarray,
    alarm: np.ndarray,
    timestamps: pd.Series,
    max_gap_seconds: float = 2.0,
) -> list[dict]:
    """Attribute alarm coverage and activations to each labeled attack.

    For every attack interval, report separately whether:
    - the alarm was already active at onset;
    - a new alarm episode began during the event;
    - any alarm covered any part of the event.

    This prevents an alarm that began before an event from being mistaken
    for a new event-triggered alarm.
    """
    truth = np.asarray(truth, dtype=int)
    alarm = np.asarray(alarm, dtype=int)
    times = pd.to_datetime(timestamps, errors="coerce").reset_index(drop=True)

    if truth.ndim != 1 or alarm.ndim != 1:
        raise ValueError("truth and alarm must be one-dimensional.")
    if len(truth) != len(alarm) or len(alarm) != len(times):
        raise ValueError("truth, alarm, and timestamps must have equal length.")
    if times.isna().any():
        raise ValueError("timestamps contain invalid values.")

    exposure = row_exposure_seconds(times, max_gap_seconds)
    episodes = alarm_intervals(alarm)
    events = []

    for event_number, (start, end) in enumerate(
        positive_intervals(truth),
        start=1,
    ):
        event_episodes = [
            (episode_start, episode_end)
            for episode_start, episode_end in episodes
            if episode_start < end and episode_end > start
        ]
        activations_during_event = [
            episode_start
            for episode_start, _episode_end in event_episodes
            if start <= episode_start < end
        ]

        active_at_onset = bool(alarm[start])
        covered = bool(alarm[start:end].any())
        new_activation = bool(activations_during_event)

        # An alarm is pre-existing only if it was already active on the
        # sample immediately before the event began. An alarm that starts
        # on the event's first sample is a new event-time activation.
        preexisting_alarm = start > 0 and bool(alarm[start - 1])

        if preexisting_alarm and new_activation:
            attribution = "preexisting_and_new"
        elif preexisting_alarm:
            attribution = "preexisting_only"
        elif new_activation:
            attribution = "new_activation"
        elif covered:
            attribution = "covered_without_activation"
        else:
            attribution = "uncovered"

        delay_seconds = (
            float(
                (times.iloc[activations_during_event[0]] - times.iloc[start])
                .total_seconds()
            )
            if activations_during_event
            else np.nan
        )

        event_exposure = exposure[start:end]
        event_seconds = float(event_exposure.sum())
        alarmed_seconds = float(
            np.sum(event_exposure * alarm[start:end])
        )

        events.append({
            "event_number": event_number,
            "start_row": start,
            "end_row_exclusive": end,
            "start_timestamp": times.iloc[start],
            "end_timestamp": times.iloc[end - 1],
            "alarm_active_at_onset": active_at_onset,
            "new_activation_during_event": new_activation,
            "event_covered_by_alarm": covered,
            "alarm_attribution": attribution,
            "new_activation_delay_seconds": delay_seconds,
            "event_fraction_time_alarmed": (
                alarmed_seconds / event_seconds if event_seconds else 0.0
            ),
            "overlapping_alarm_episodes": len(event_episodes),
        })

    return events
