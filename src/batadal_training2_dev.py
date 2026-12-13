"""Exploratory BATADAL Training Dataset 2 evaluation.

Models and thresholds are fitted/calibrated on Training Dataset 1 only.
ATT_FLAG=1 is treated as approximate attack reference.
ATT_FLAG=-999 is unknown/unlabeled and is never treated as normal.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.batadal_data import load_normal_csv
from src.batadal_events import evaluate_attack_events
from src.batadal_normal_validation import (
    alarm_state,
    exposure_seconds,
    fit_models,
    score_in_batches,
)


def load_training2_dev(
    path: str | Path,
    expected_features: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Load Dataset 2 with whitespace-normalized columns and partial labels."""
    csv_path = Path(path).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset 2 CSV not found: {csv_path}")

    frame = pd.read_csv(csv_path)
    frame.columns = frame.columns.astype(str).str.strip()

    required = {"DATETIME", "ATT_FLAG"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset 2 missing columns: {sorted(missing)}")

    frame["DATETIME"] = pd.to_datetime(
        frame["DATETIME"].astype(str),
        format="%d/%m/%y %H",
        errors="coerce",
    )
    if frame["DATETIME"].isna().any():
        raise ValueError("Dataset 2 contains invalid timestamps.")
    if frame["DATETIME"].duplicated().any():
        raise ValueError("Dataset 2 contains duplicate timestamps.")
    if not frame["DATETIME"].is_monotonic_increasing:
        raise ValueError("Dataset 2 timestamps are not increasing.")

    features = [
        column for column in frame.columns
        if column not in {"DATETIME", "ATT_FLAG"}
    ]
    if features != expected_features:
        raise ValueError(
            "Dataset 2 feature names/order differ from Training Dataset 1."
        )

    for column in features:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    X = frame[features].to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("Dataset 2 features contain missing/non-finite values.")

    flags = pd.to_numeric(frame["ATT_FLAG"], errors="coerce")
    if flags.isna().any():
        raise ValueError("Dataset 2 ATT_FLAG contains invalid values.")
    allowed = {-999, 1}
    if not set(flags.unique()).issubset(allowed):
        raise ValueError(
            "Expected Dataset 2 ATT_FLAG values {-999, 1}; found "
            f"{sorted(flags.unique())}."
        )

    frame["ATT_FLAG"] = flags.astype("int64")
    return frame, features


def summarize_training2(
    *,
    frame: pd.DataFrame,
    alarm: np.ndarray,
    activations: list[int],
    max_gap_seconds: float,
) -> tuple[dict, list[dict]]:
    """Summarize approximate attack labels and unknown-period alarm activity."""
    alarm = np.asarray(alarm, dtype=int)
    flags = frame["ATT_FLAG"].to_numpy(dtype=int)
    times = frame["DATETIME"].reset_index(drop=True)

    if alarm.ndim != 1 or len(alarm) != len(frame):
        raise ValueError("alarm must have one value per Dataset 2 row.")
    if not set(np.unique(alarm)).issubset({0, 1}):
        raise ValueError("alarm must contain only 0 and 1.")
    if not set(np.unique(flags)).issubset({-999, 1}):
        raise ValueError("ATT_FLAG must contain only -999 and 1.")

    attack_mask = flags == 1
    unknown_mask = flags == -999
    attack_rows = int(attack_mask.sum())
    unknown_rows = int(unknown_mask.sum())

    attack_recall = (
        float(alarm[attack_mask].mean())
        if attack_rows
        else np.nan
    )

    exposure = exposure_seconds(times, max_gap_seconds)
    unknown_exposure = exposure * unknown_mask
    unknown_seconds = float(unknown_exposure.sum())
    unknown_alarmed_seconds = float(
        np.sum(unknown_exposure * alarm)
    )

    summary = {
        "rows_total": len(frame),
        "attack_flagged_rows_approximate": attack_rows,
        "unlabeled_rows": unknown_rows,
        "attack_flagged_sample_recall_approximate": attack_recall,
        "attack_flagged_samples_alarmed": int(
            alarm[attack_mask].sum()
        ),
        "unlabeled_samples_alarmed": int(
            alarm[unknown_mask].sum()
        ),
        "unlabeled_sample_alarm_fraction": (
            float(alarm[unknown_mask].mean())
            if unknown_rows
            else np.nan
        ),
        "unlabeled_observed_hours": unknown_seconds / 3600.0,
        "unlabeled_alarmed_hours": unknown_alarmed_seconds / 3600.0,
        "unlabeled_fraction_time_alarmed": (
            unknown_alarmed_seconds / unknown_seconds
            if unknown_seconds
            else np.nan
        ),
        "alarm_episodes_total": len(activations),
        "alarm_episode_starts_during_unlabeled_rows": int(
            sum(flags[index] == -999 for index in activations)
        ),
    }

    # Convert contiguous ATT_FLAG=1 runs to inclusive timestamp intervals.
    starts = np.flatnonzero(
        attack_mask & np.r_[True, ~attack_mask[:-1]]
    )
    ends = np.flatnonzero(
        attack_mask & np.r_[~attack_mask[1:], True]
    )

    intervals = [
        (times.iloc[int(start)], times.iloc[int(end)])
        for start, end in zip(starts, ends)
    ]

    events = evaluate_attack_events(
        timestamps=times,
        alarm=alarm,
        intervals=intervals,
        max_gap_seconds=max_gap_seconds,
    )

    for event, start, end in zip(events, starts, ends):
        event["dataset2_flagged_interval_number"] = int(
            event.pop("event_number")
        )
        event["approximate_att_flag_start_row"] = int(start)
        event["approximate_att_flag_end_row_inclusive"] = int(end)
        event["label_quality"] = "approximate ATT_FLAG reference"

    return summary, events


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    config_path = project_root / "configs" / "batadal_v1.json"

    normal_path = os.environ.get("BATADAL_NORMAL_CSV")
    dataset2_path = os.environ.get("BATADAL_DATASET2_CSV")
    if not normal_path or not dataset2_path:
        raise SystemExit(
            "Set BATADAL_NORMAL_CSV and BATADAL_DATASET2_CSV."
        )

    with config_path.open(encoding="utf-8") as stream:
        config = json.load(stream)

    # Load Dataset 1, then reproduce the frozen 60/20 split used to fit and
    # calibrate. Dataset 2 is not used for fitting or threshold selection.
    normal, feature_columns = load_normal_csv(normal_path)
    dataset2, dataset2_features = load_training2_dev(
        dataset2_path,
        expected_features=feature_columns,
    )
    if dataset2_features != feature_columns:
        raise ValueError("Feature schema mismatch.")

    n_rows = len(normal)
    fit_end = int(
        n_rows * float(config["chronological_fit_fraction"])
    )
    calibration_end = int(
        n_rows
        * (
            float(config["chronological_fit_fraction"])
            + float(config["chronological_calibration_fraction"])
        )
    )

    X_normal = normal[feature_columns].to_numpy(dtype=float)
    model_config = {
        "random_seed": config["random_seed"],
        "threshold_percentile": config["activation_percentile"],
        "normal_validation_clear_percentile": config["clear_percentile"],
        "pca_components": config["pca_components"],
        "isolation_forest_estimators": config[
            "isolation_forest_estimators"
        ],
    }
    models = fit_models(
        X_fit=X_normal[:fit_end],
        X_calibration=X_normal[fit_end:calibration_end],
        cfg=model_config,
    )

    X_dataset2 = dataset2[feature_columns].to_numpy(dtype=float)
    times = dataset2["DATETIME"].reset_index(drop=True)
    training_interval_seconds = float(
        normal["DATETIME"].diff().dt.total_seconds().dropna().median()
    )
    max_gap_seconds = (
        training_interval_seconds
        * float(config["gap_reset_multiplier_of_training_median_interval"])
    )

    summary_rows = []
    event_rows = []

    print("BATADAL Training Dataset 2 development evaluation")
    print(
        "Models and thresholds are fitted/calibrated on Training Dataset 1 "
        "only; no refitting or recalibration on Dataset 2."
    )
    print(
        "ATT_FLAG=1 is an approximate attack reference. "
        "ATT_FLAG=-999 is unlabeled, not normal."
    )

    for method, model in models.items():
        scores = score_in_batches(model["score"], X_dataset2)
        alarms, activations = alarm_state(
            scores=scores,
            timestamps=times,
            activation_threshold=float(model["threshold"]),
            clear_threshold=float(model["clear_threshold"]),
            trigger_samples=int(
                config["alarm_trigger_observed_samples"]
            ),
            clear_samples=int(
                config["alarm_clear_observed_samples"]
            ),
            max_gap_seconds=max_gap_seconds,
        )

        summary, events = summarize_training2(
            frame=dataset2,
            alarm=alarms,
            activations=activations,
            max_gap_seconds=max_gap_seconds,
        )
        summary["method"] = method
        summary["training1_activation_threshold"] = float(
            model["threshold"]
        )
        summary["training1_clear_threshold"] = float(
            model["clear_threshold"]
        )
        summary["label_status"] = "development; ATT_FLAG is approximate"
        summary_rows.append(summary)

        for event in events:
            event["method"] = method
            event_rows.append(event)

        print(
            f"{method}: approximate flagged-sample recall="
            f"{summary['attack_flagged_sample_recall_approximate']:.4f}; "
            f"unlabeled-period sample alarm fraction="
            f"{summary['unlabeled_sample_alarm_fraction']:.4f}; "
            f"unlabeled-period alarmed hours="
            f"{summary['unlabeled_alarmed_hours']:.2f}"
        )

    reports_dir = project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary_path = reports_dir / "batadal_training2_dev_summary.csv"
    events_path = reports_dir / "batadal_training2_dev_events.csv"

    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    pd.DataFrame(event_rows).to_csv(events_path, index=False)

    print("\nApproximate flagged-interval results:")
    print(pd.DataFrame(event_rows).to_string(index=False))
    print(f"\nSaved: {summary_path}")
    print(f"Saved: {events_path}")
    print(
        "\nInterpretation warning: -999 periods are unlabeled, not normal. "
        "Their alarm activity is not a false-positive rate. Results are "
        "development findings and must not be used as independent final "
        "test performance."
    )


if __name__ == "__main__":
    main()
