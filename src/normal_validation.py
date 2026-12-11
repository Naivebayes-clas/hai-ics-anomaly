"""Leave-one-training-run-out validation on HAI normal training runs.

Each fold fits on three runs, calibrates a threshold on the initial part
of the held-out run, then measures alarms on its later part. No attack test
files or labels are loaded by this module.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.benchmark import alarm_state, load_training
from src.event_metrics import row_exposure_seconds


def fit_models(
    X_fit: np.ndarray,
    X_calibration: np.ndarray,
    cfg: dict,
) -> dict:
    """Fit detectors and calibrate activation/clear thresholds separately."""
    seed = int(cfg["random_seed"])
    activation_percentile = float(cfg["threshold_percentile"])
    clear_percentile = float(
        cfg["normal_validation_clear_percentile"]
    )

    if not 0.0 < clear_percentile < activation_percentile < 100.0:
        raise ValueError(
            "Require 0 < normal_validation_clear_percentile "
            "< threshold_percentile < 100."
        )

    models = {}

    # PCA reconstruction error. Higher scores mean more anomalous.
    pca_scaler = StandardScaler()
    X_fit_pca = pca_scaler.fit_transform(X_fit)
    n_components = int(cfg["pca_components"])

    if n_components > min(X_fit_pca.shape):
        raise ValueError(
            f"pca_components={n_components} exceeds fit dimensions "
            f"{X_fit_pca.shape}."
        )

    pca = PCA(n_components=n_components, random_state=seed)
    pca.fit(X_fit_pca)

    def pca_score(X: np.ndarray) -> np.ndarray:
        scaled = pca_scaler.transform(np.asarray(X, dtype=float))
        reconstructed = pca.inverse_transform(pca.transform(scaled))
        return np.mean((scaled - reconstructed) ** 2, axis=1)

    pca_calibration_scores = pca_score(X_calibration)
    models["pca"] = {
        "score": pca_score,
        "threshold": float(
            np.percentile(
                pca_calibration_scores,
                activation_percentile,
            )
        ),
        "clear_threshold": float(
            np.percentile(
                pca_calibration_scores,
                clear_percentile,
            )
        ),
        "activation_percentile": activation_percentile,
        "clear_percentile": clear_percentile,
    }

    # Isolation Forest anomaly score. Negate sklearn scores so higher means
    # more anomalous, matching the PCA score convention.
    if_scaler = StandardScaler()
    X_fit_if = if_scaler.fit_transform(X_fit)
    isolation_forest = IsolationForest(
        n_estimators=int(cfg["isolation_forest_estimators"]),
        contamination="auto",
        random_state=seed,
        n_jobs=-1,
    )
    isolation_forest.fit(X_fit_if)

    def isolation_forest_score(X: np.ndarray) -> np.ndarray:
        scaled = if_scaler.transform(np.asarray(X, dtype=float))
        return -isolation_forest.score_samples(scaled)

    if_calibration_scores = isolation_forest_score(X_calibration)
    models["isolation_forest"] = {
        "score": isolation_forest_score,
        "threshold": float(
            np.percentile(
                if_calibration_scores,
                activation_percentile,
            )
        ),
        "clear_threshold": float(
            np.percentile(
                if_calibration_scores,
                clear_percentile,
            )
        ),
        "activation_percentile": activation_percentile,
        "clear_percentile": clear_percentile,
    }

    return models


def score_in_batches(
    score_function,
    X: np.ndarray,
    batch_size: int = 20_000,
) -> np.ndarray:
    """Score a large run in batches to limit temporary memory."""
    parts = [
        score_function(X[start:start + batch_size])
        for start in range(0, len(X), batch_size)
    ]
    return np.concatenate(parts) if parts else np.array([], dtype=float)


def summarize_validation(
    *,
    fold: str,
    method: str,
    threshold: float,
    scores: np.ndarray,
    alarms: np.ndarray,
    activation_indices: list[int],
    timestamps: pd.Series,
    validation_start: int,
    max_gap_seconds: float,
) -> dict:
    """Summarize false alarms on the held-out normal validation segment.

    Alarm state is run across the complete held-out run, including the
    calibration segment, so an alarm active at validation start is not
    incorrectly treated as a newly activated episode.
    """
    scores = np.asarray(scores, dtype=float)
    alarms = np.asarray(alarms, dtype=int)
    times = pd.to_datetime(timestamps, errors="coerce").reset_index(drop=True)

    if scores.ndim != 1 or alarms.ndim != 1:
        raise ValueError("scores and alarms must be one-dimensional.")
    if not (len(scores) == len(alarms) == len(times)):
        raise ValueError("scores, alarms, and timestamps must have equal length.")
    if not 0 < validation_start < len(scores):
        raise ValueError("validation_start must split the held-out run.")
    if times.isna().any():
        raise ValueError("timestamps contain invalid values.")

    validation_scores = scores[validation_start:]
    validation_alarms = alarms[validation_start:]
    validation_times = times.iloc[validation_start:].reset_index(drop=True)

    raw_score_far = float((validation_scores > threshold).mean())
    persistent_alarm_far = float(validation_alarms.mean())

    # Count only alarm activations that start inside the validation segment.
    validation_episodes = sum(
        index >= validation_start for index in activation_indices
    )

    # Calculate observed duration from actual timestamps; large gaps are
    # excluded by row_exposure_seconds.
    full_exposure = row_exposure_seconds(times, max_gap_seconds)
    validation_exposure = full_exposure[validation_start:]
    observed_seconds = float(validation_exposure.sum())
    alarmed_seconds = float(
        np.sum(validation_exposure * validation_alarms)
    )
    observed_hours = observed_seconds / 3600.0

    return {
        "held_out_run": fold,
        "method": method,
        "threshold": float(threshold),
        "calibration_rows": int(validation_start),
        "validation_rows": int(len(validation_scores)),
        "raw_score_far": raw_score_far,
        "persistent_alarm_sample_far": persistent_alarm_far,
        "alarm_active_at_validation_start": bool(
            alarms[validation_start]
        ),
        "new_alarm_episodes_in_validation": int(validation_episodes),
        "validation_observed_hours": observed_hours,
        "validation_alarmed_hours": alarmed_seconds / 3600.0,
        "validation_fraction_time_alarmed": (
            alarmed_seconds / observed_seconds
            if observed_seconds
            else 0.0
        ),
        "new_alarm_episodes_per_hour": (
            validation_episodes / observed_hours
            if observed_hours
            else 0.0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LOSO normal validation for HAI 23.05 training runs."
    )
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("HAI_DATA_DIR"),
        help="Local HAI 23.05 directory; defaults to HAI_DATA_DIR.",
    )
    parser.add_argument(
        "--config",
        default="configs/default.json",
        help="Path to JSON config, relative to the project root by default.",
    )
    args = parser.parse_args()

    if not args.data_dir:
        raise SystemExit(
            "Set HAI_DATA_DIR or pass --data-dir pointing to hai-23.05."
        )

    project_root = Path(__file__).resolve().parents[1]
    data_dir = Path(args.data_dir).expanduser().resolve()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = project_root / config_path

    with config_path.open(encoding="utf-8") as stream:
        cfg = json.load(stream)

    runs = [f"hai-train{i}.csv" for i in range(1, 5)]
    rows_per_source = int(cfg["train_rows_per_file"])
    calibration_fraction = float(
        cfg.get("normal_validation_calibration_fraction", 0.5)
    )
    max_gap_seconds = float(cfg["max_contiguous_gap_seconds"])

    if rows_per_source < 1:
        raise ValueError("train_rows_per_file must be positive.")
    if not 0.0 < calibration_fraction < 1.0:
        raise ValueError(
            "normal_validation_calibration_fraction must be between 0 and 1."
        )

    rng = np.random.default_rng(int(cfg["random_seed"]))
    report_rows = []

    print("HAI 23.05 leave-one-training-run-out normal validation")
    print(
        "Each fold fits on three training runs; the held-out run is split "
        "chronologically into calibration and validation portions."
    )
    print(
        "This checks normal false alarms and does not use attack test files "
        "or labels."
    )

    for fold_index, held_out_name in enumerate(runs):
        held_out_path = data_dir / held_out_name
        held_out, feature_columns = load_training(held_out_path)
        X_held_out = held_out[feature_columns].to_numpy(dtype=float)
        n_held_out = len(held_out)

        calibration_end = int(n_held_out * calibration_fraction)
        if calibration_end < 2 or calibration_end >= n_held_out:
            raise ValueError(
                f"{held_out_name} is too short for the configured split."
            )

        calibration = X_held_out[:calibration_end]

        # Fit using a reproducible sample from each of the other three runs.
        fit_parts = []
        for source_index, source_name in enumerate(runs):
            if source_name == held_out_name:
                continue

            source_path = data_dir / source_name
            source, _ = load_training(
                source_path,
                expected_features=feature_columns,
            )
            X_source = source[feature_columns].to_numpy(dtype=float)

            take = min(rows_per_source, len(X_source))
            source_rng = np.random.default_rng(
                int(cfg["random_seed"])
                + fold_index * 100
                + source_index
            )
            chosen = np.sort(
                source_rng.choice(len(X_source), size=take, replace=False)
            )
            fit_parts.append(X_source[chosen])

            print(
                f"Fold {held_out_name}: sampled {take:,} rows "
                f"from {source_name}"
            )

            del source, X_source

        X_fit = np.concatenate(fit_parts, axis=0)
        models = fit_models(X_fit, calibration, cfg)

        timestamps = held_out["timestamp"].reset_index(drop=True)

        for method, model in models.items():
            scores = score_in_batches(model["score"], X_held_out)
            # Calibrate thresholds on the earlier segment, but begin alarm
            # evaluation with a fresh state at the validation boundary.
            validation_scores = scores[calibration_end:]
            validation_timestamps = (
                timestamps.iloc[calibration_end:]
                .reset_index(drop=True)
            )

            validation_alarms, local_activations = alarm_state(
                scores=validation_scores,
                timestamps=validation_timestamps,
                threshold=model["threshold"],
                trigger_samples=int(cfg["alarm_trigger_samples"]),
                clear_samples=int(cfg["alarm_clear_samples"]),
                clear_threshold=model["clear_threshold"],
                max_gap_seconds=max_gap_seconds,
            )

            # Keep full-length arrays so summarize_validation can use its
            # existing validation_start indexing. Calibration rows are
            # deliberately excluded from alarm evaluation.
            alarms = np.zeros(len(scores), dtype=np.int8)
            alarms[calibration_end:] = validation_alarms
            activations = [
                calibration_end + index for index in local_activations
            ]

            result = summarize_validation(
                fold=held_out_name,
                method=method,
                threshold=model["threshold"],
                scores=scores,
                alarms=alarms,
                activation_indices=activations,
                timestamps=timestamps,
                validation_start=calibration_end,
                max_gap_seconds=max_gap_seconds,
            )
            result["clear_threshold"] = model["clear_threshold"]
            result["activation_percentile"] = model["activation_percentile"]
            result["clear_percentile"] = model["clear_percentile"]
            report_rows.append(result)

            print(
                f"{held_out_name} | {method}: "
                f"activation={model['threshold']:.6g}, "
                f"clear={model['clear_threshold']:.6g}, "
                f"raw FAR={result['raw_score_far']:.4f}, "
                f"persistent alarm FAR="
                f"{result['persistent_alarm_sample_far']:.4f}, "
                f"validation time alarmed="
                f"{result['validation_fraction_time_alarmed']:.4f}, "
                f"new episodes="
                f"{result['new_alarm_episodes_in_validation']}"
            )

    report = pd.DataFrame(report_rows)
    reports_dir = project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    detail_path = reports_dir / "normal_loso_metrics.csv"
    summary_path = reports_dir / "normal_loso_summary.csv"

    report.to_csv(detail_path, index=False)

    summary = (
        report.groupby("method")
        .agg(
            folds=("held_out_run", "nunique"),
            mean_raw_score_far=("raw_score_far", "mean"),
            mean_persistent_alarm_far=(
                "persistent_alarm_sample_far",
                "mean",
            ),
            mean_fraction_time_alarmed=(
                "validation_fraction_time_alarmed",
                "mean",
            ),
            mean_new_alarm_episodes_per_hour=(
                "new_alarm_episodes_per_hour",
                "mean",
            ),
            folds_alarm_active_at_validation_start=(
                "alarm_active_at_validation_start",
                "sum",
            ),
        )
        .reset_index()
    )
    summary.to_csv(summary_path, index=False)

    print("\nLOSO summary across held-out normal runs:")
    print(summary.to_string(index=False))
    print(f"\nSaved: {detail_path}")
    print(f"Saved: {summary_path}")
    print(
        "\nInterpretation: this measures normal-run false alarms under this "
        "split. It does not measure attack detection or prove generalization "
        "to other plants or operating conditions."
    )


if __name__ == "__main__":
    main()
