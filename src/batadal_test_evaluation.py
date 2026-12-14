"""Evaluate the frozen BATADAL baseline on test telemetry and public events.

Test attack intervals are used only to calculate evaluation metrics. The
models and score thresholds are fit/calibrated on Training Dataset 1 using
the previously frozen 60/20/20 chronological split.
"""
from __future__ import annotations


import argparse
import json
import os
from pathlib import Path


import numpy as np
import pandas as pd


from src.batadal_data import load_normal_csv, load_test_csv
from src.batadal_events import evaluate_attack_events, labels_from_intervals
from src.batadal_normal_validation import (
    alarm_durations,
    alarm_state,
    exposure_seconds,
    fit_models,
    score_in_batches,
    training_gap_limit_seconds,
)


def point_metrics(truth: np.ndarray, prediction: np.ndarray) -> dict:
    """Return binary point metrics."""
    truth = np.asarray(truth, dtype=int)
    prediction = np.asarray(prediction, dtype=int)

    tp = int(((truth == 1) & (prediction == 1)).sum())
    fp = int(((truth == 0) & (prediction == 1)).sum())
    fn = int(((truth == 1) & (prediction == 0)).sum())
    tn = int(((truth == 0) & (prediction == 0)).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def read_attack_intervals(
    path: Path,
) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    """Read attack intervals; start and end timestamps are inclusive."""
    table = pd.read_csv(path)

    required = {"id", "start", "end"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(
            f"Attack interval file is missing columns: {sorted(missing)}"
        )

    starts = pd.to_datetime(
        table["start"],
        format="%Y-%m-%d %H:%M",
        errors="coerce",
    )
    ends = pd.to_datetime(
        table["end"],
        format="%Y-%m-%d %H:%M",
        errors="coerce",
    )

    if starts.isna().any() or ends.isna().any():
        raise ValueError("Attack interval file contains invalid timestamps.")

    intervals = []
    for attack_id, start, end in zip(table["id"], starts, ends):
        if end < start:
            raise ValueError(f"Attack {attack_id} ends before it starts.")
        intervals.append((start, end, int(attack_id)))

    if not intervals:
        raise ValueError("No attack intervals found.")

    return intervals


def evaluate_test_frame(
    frame: pd.DataFrame,
    feature_columns: list[str],
    intervals: list[tuple[pd.Timestamp, pd.Timestamp, int]],
    models: dict,
    config: dict,
    max_gap_seconds: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate models on one test stream with frozen thresholds and gap limit."""
    times = frame["DATETIME"].reset_index(drop=True)
    X = frame[feature_columns].to_numpy(dtype=float)

    interval_pairs = [(start, end) for start, end, _attack_id in intervals]
    truth = labels_from_intervals(times, interval_pairs)

    exposure = exposure_seconds(times, max_gap_seconds)

    point_rows = []
    event_rows = []

    for method, model in models.items():
        scores = score_in_batches(model["score"], X)

        alarms, activations = alarm_state(
            scores=scores,
            timestamps=times,
            activation_threshold=float(model["threshold"]),
            clear_threshold=float(model["clear_threshold"]),
            trigger_samples=int(config["alarm_trigger_observed_samples"]),
            clear_samples=int(config["alarm_clear_observed_samples"]),
            max_gap_seconds=max_gap_seconds,
        )

        metrics = point_metrics(truth, alarms)
        normal_mask = truth == 0
        normal_exposure = exposure * normal_mask
        normal_seconds = float(normal_exposure.sum())
        normal_alarmed_seconds = float(
            np.sum(normal_exposure * alarms)
        )

        alarm_episode_durations = alarm_durations(alarms, exposure)
        false_alarm_starts = sum(
            1 for index in activations if truth[index] == 0
        )

        point_rows.append({
            "method": method,
            "activation_threshold": float(model["threshold"]),
            "clear_threshold": float(model["clear_threshold"]),
            **metrics,
            "normal_rows": int(normal_mask.sum()),
            "normal_raw_score_far": (
                float((scores[normal_mask] > model["threshold"]).mean())
                if normal_mask.any()
                else np.nan
            ),
            "normal_persistent_alarm_sample_far": (
                float(alarms[normal_mask].mean())
                if normal_mask.any()
                else np.nan
            ),
            "normal_observed_hours": normal_seconds / 3600.0,
            "normal_alarmed_hours": normal_alarmed_seconds / 3600.0,
            "fraction_normal_time_alarmed": (
                normal_alarmed_seconds / normal_seconds
                if normal_seconds
                else 0.0
            ),
            "false_alarm_episode_starts_on_normal": int(false_alarm_starts),
            "test_alarm_episodes": len(activations),
            "total_test_alarmed_hours": float(
                np.sum(exposure * alarms) / 3600.0
            ),
            "longest_alarm_episode_hours": (
                max(alarm_episode_durations) / 3600.0
                if alarm_episode_durations
                else 0.0
            ),
        })

        event_metrics = evaluate_attack_events(
            timestamps=times,
            alarm=alarms,
            intervals=interval_pairs,
            max_gap_seconds=max_gap_seconds,
        )

        for event, (_start, _end, attack_id) in zip(
            event_metrics,
            intervals,
        ):
            event_rows.append({
                "method": method,
                "attack_id": attack_id,
                **event,
            })

    return pd.DataFrame(point_rows), pd.DataFrame(event_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--normal-csv",
        default=os.environ.get("BATADAL_NORMAL_CSV"),
    )
    parser.add_argument(
        "--test-csv",
        default=os.environ.get("BATADAL_TEST_CSV"),
    )
    parser.add_argument(
        "--intervals-csv",
        default=os.environ.get("BATADAL_TEST_INTERVALS_CSV"),
    )
    args = parser.parse_args()

    if not args.normal_csv or not args.test_csv or not args.intervals_csv:
        raise SystemExit(
            "Provide --normal-csv, --test-csv, and --intervals-csv, "
            "or set BATADAL_NORMAL_CSV, BATADAL_TEST_CSV, and "
            "BATADAL_TEST_INTERVALS_CSV."
        )

    project_root = Path(__file__).resolve().parents[1]
    config_path = project_root / "configs" / "batadal_v1.json"
    with config_path.open(encoding="utf-8") as stream:
        config = json.load(stream)

    normal, feature_columns = load_normal_csv(args.normal_csv)
    max_gap_seconds = training_gap_limit_seconds(
        normal["DATETIME"],
        float(config["gap_reset_multiplier_of_training_median_interval"]),
    )

    test, test_features = load_test_csv(
        args.test_csv,
        expected_features=feature_columns,
    )
    if test_features != feature_columns:
        raise ValueError("Test feature schema differs from normal training data.")

    intervals_with_ids = read_attack_intervals(Path(args.intervals_csv))
    intervals = [
        (start, end) for start, end, _attack_id in intervals_with_ids
    ]

    # Recreate the frozen 60/20/20 Training Dataset 1 split.
    n_rows = len(normal)
    fit_end = int(n_rows * float(config["chronological_fit_fraction"]))
    calibration_end = int(
        n_rows
        * (
            float(config["chronological_fit_fraction"])
            + float(config["chronological_calibration_fraction"])
        )
    )

    X = normal[feature_columns].to_numpy(dtype=float)
    models = fit_models(
        X_fit=X[:fit_end],
        X_calibration=X[fit_end:calibration_end],
        cfg={
            "random_seed": config["random_seed"],
            "threshold_percentile": config["activation_percentile"],
            "normal_validation_clear_percentile": config["clear_percentile"],
            "pca_components": config["pca_components"],
            "isolation_forest_estimators": config[
                "isolation_forest_estimators"
            ],
        },
    )

    point_report, event_report = evaluate_test_frame(
        frame=test,
        feature_columns=feature_columns,
        intervals=intervals_with_ids,
        models=models,
        config=config,
        max_gap_seconds=max_gap_seconds,
    )

    reports_dir = project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    point_path = reports_dir / "batadal_test_metrics.csv"
    event_path = reports_dir / "batadal_test_event_metrics.csv"

    point_report.to_csv(point_path, index=False)
    event_report.to_csv(event_path, index=False)

    print("BATADAL public-label external-dataset evaluation")
    print("Model fit and thresholds came only from Training Dataset 1.")
    print("No settings were tuned using Training Dataset 2 or test metrics.")
    print("\nPoint and stream metrics:")
    print(point_report.to_string(index=False))
    print("\nAttack-event metrics:")
    print(event_report.to_string(index=False))
    print(f"\nSaved: {point_path}")
    print(f"Saved: {event_path}")


if __name__ == "__main__":
    main()
