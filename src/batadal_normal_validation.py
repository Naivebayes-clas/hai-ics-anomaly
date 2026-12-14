"""Normal-only chronological validation for BATADAL Training Dataset 1."""
from __future__ import annotations


import json
import os
from pathlib import Path


import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


from src.batadal_data import load_normal_csv


def training_gap_limit_seconds(
    timestamps: pd.Series,
    multiplier: float,
) -> float:
    """Calculate the gap-reset limit from training timestamp intervals."""
    times = pd.to_datetime(
        timestamps,
        errors="coerce",
    ).reset_index(drop=True)

    if times.isna().any():
        raise ValueError("Training timestamps contain invalid values.")
    if len(times) < 2:
        raise ValueError("At least two training timestamps are required.")
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("Gap multiplier must be finite and positive.")

    differences = times.diff().dt.total_seconds().to_numpy()[1:]
    if not np.isfinite(differences).all() or np.any(differences <= 0):
        raise ValueError("Training timestamps must be strictly increasing.")

    return float(np.median(differences) * multiplier)


def alarm_state(
    scores: np.ndarray,
    timestamps: pd.Series,
    activation_threshold: float,
    clear_threshold: float,
    trigger_samples: int,
    clear_samples: int,
    max_gap_seconds: float,
) -> tuple[np.ndarray, list[int]]:
    """Apply consecutive-sample trigger/clear logic with timestamp gaps."""
    scores = np.asarray(scores, dtype=float)
    times = pd.to_datetime(timestamps, errors="coerce").reset_index(drop=True)

    if scores.ndim != 1 or len(scores) != len(times):
        raise ValueError("Scores and timestamps must have equal 1-D length.")
    if times.isna().any() or not times.is_monotonic_increasing:
        raise ValueError("Timestamps must be valid and increasing.")
    if trigger_samples < 1 or clear_samples < 1:
        raise ValueError("Trigger and clear sample counts must be positive.")
    if not activation_threshold > clear_threshold:
        raise ValueError("Activation threshold must exceed clear threshold.")

    alarms = np.zeros(len(scores), dtype=np.int8)
    activations: list[int] = []
    active = False
    above_count = 0
    below_count = 0

    for i, score in enumerate(scores):
        if i > 0:
            gap_seconds = (
                times.iloc[i] - times.iloc[i - 1]
            ).total_seconds()
            if gap_seconds <= 0:
                raise ValueError("Timestamps must be strictly increasing.")
            if gap_seconds > max_gap_seconds:
                above_count = 0
                below_count = 0

        if not np.isfinite(score):
            above_count = below_count = 0
            alarms[i] = int(active)
            continue

        if not active:
            above_count = above_count + 1 if score > activation_threshold else 0
            if above_count >= trigger_samples:
                active = True
                activations.append(i)
                below_count = 0
        else:
            below_count = below_count + 1 if score < clear_threshold else 0
            if below_count >= clear_samples:
                active = False
                above_count = below_count = 0

        alarms[i] = int(active)

    return alarms, activations


def exposure_seconds(
    timestamps: pd.Series,
    max_gap_seconds: float,
) -> np.ndarray:
    """Represent observed time per row; exclude gaps over the limit."""
    times = pd.to_datetime(timestamps, errors="coerce").reset_index(drop=True)
    if times.isna().any():
        raise ValueError("Invalid timestamps.")
    if len(times) == 0:
        return np.array([], dtype=float)

    differences = times.diff().dt.total_seconds().to_numpy()
    if len(times) > 1 and np.any(differences[1:] <= 0):
        raise ValueError("Timestamps must be strictly increasing.")

    valid = differences[1:][
        (differences[1:] > 0) & (differences[1:] <= max_gap_seconds)
    ]
    typical = float(np.median(valid)) if len(valid) else 1.0

    exposure = np.zeros(len(times), dtype=float)
    if len(times) > 1:
        row_differences = differences[1:]
        exposure[:-1] = np.where(
            (row_differences > 0) & (row_differences <= max_gap_seconds),
            row_differences,
            0.0,
        )
    exposure[-1] = typical
    return exposure


def alarm_durations(
    alarms: np.ndarray,
    exposure: np.ndarray,
) -> list[float]:
    """Return durations in seconds of contiguous alarm episodes."""
    alarms = np.asarray(alarms, dtype=int)
    exposure = np.asarray(exposure, dtype=float)
    if alarms.ndim != 1 or len(alarms) != len(exposure):
        raise ValueError("Alarms and exposure must have equal 1-D length.")

    starts = np.flatnonzero((alarms == 1) & np.r_[True, alarms[:-1] == 0])
    ends = np.flatnonzero((alarms == 1) & np.r_[alarms[1:] == 0, True])
    return [
        float(exposure[start:end + 1].sum())
        for start, end in zip(starts, ends)
    ]


def validate_normal(
    frame: pd.DataFrame,
    feature_columns: list[str],
    config: dict,
) -> pd.DataFrame:
    """Fit/calibrate/validate chronologically on a single normal run."""
    n = len(frame)
    fit_fraction = float(config["chronological_fit_fraction"])
    calibration_fraction = float(config["chronological_calibration_fraction"])

    if not 0 < fit_fraction < 1:
        raise ValueError("Fit fraction must be between 0 and 1.")
    if not 0 < calibration_fraction < 1:
        raise ValueError("Calibration fraction must be between 0 and 1.")
    if fit_fraction + calibration_fraction >= 1:
        raise ValueError("Fit and calibration fractions must sum to less than 1.")

    fit_end = int(n * fit_fraction)
    calibration_end = int(n * (fit_fraction + calibration_fraction))
    if fit_end < 2 or calibration_end <= fit_end or calibration_end >= n:
        raise ValueError("Dataset is too small for the configured split.")

    X = frame[feature_columns].to_numpy(dtype=float)
    times = frame["DATETIME"].reset_index(drop=True)

    X_fit = X[:fit_end]
    X_calibration = X[fit_end:calibration_end]
    X_validation = X[calibration_end:]
    validation_times = times.iloc[calibration_end:].reset_index(drop=True)

    activation_percentile = float(config["activation_percentile"])
    clear_percentile = float(config["clear_percentile"])
    if not 0 < clear_percentile < activation_percentile < 100:
        raise ValueError(
            "Require 0 < clear_percentile < activation_percentile < 100."
        )

    seed = int(config["random_seed"])
    n_components = int(config["pca_components"])
    if n_components > min(X_fit.shape):
        raise ValueError("pca_components exceeds fit matrix dimensions.")

    # PCA: scaler and PCA are fit only on the fit segment.
    pca_scaler = StandardScaler()
    X_fit_scaled = pca_scaler.fit_transform(X_fit)
    pca = PCA(n_components=n_components, random_state=seed)
    pca.fit(X_fit_scaled)

    def pca_score(values: np.ndarray) -> np.ndarray:
        scaled = pca_scaler.transform(values)
        reconstructed = pca.inverse_transform(pca.transform(scaled))
        return np.mean((scaled - reconstructed) ** 2, axis=1)

    # Isolation Forest: separate scaler/model, also fit only on fit segment.
    if_scaler = StandardScaler()
    X_fit_if = if_scaler.fit_transform(X_fit)
    isolation_forest = IsolationForest(
        n_estimators=int(config["isolation_forest_estimators"]),
        contamination="auto",
        random_state=seed,
        n_jobs=-1,
    )
    isolation_forest.fit(X_fit_if)

    def isolation_score(values: np.ndarray) -> np.ndarray:
        return -isolation_forest.score_samples(if_scaler.transform(values))

    models = {
        "pca": pca_score,
        "isolation_forest": isolation_score,
    }

    gap_limit_seconds = training_gap_limit_seconds(
        times,
        float(config["gap_reset_multiplier_of_training_median_interval"]),
    )

    rows = []
    for method, score_function in models.items():
        calibration_scores = score_function(X_calibration)
        validation_scores = score_function(X_validation)

        activation_threshold = float(
            np.percentile(calibration_scores, activation_percentile)
        )
        clear_threshold = float(
            np.percentile(calibration_scores, clear_percentile)
        )

        alarms, activation_indices = alarm_state(
            scores=validation_scores,
            timestamps=validation_times,
            activation_threshold=activation_threshold,
            clear_threshold=clear_threshold,
            trigger_samples=int(config["alarm_trigger_observed_samples"]),
            clear_samples=int(config["alarm_clear_observed_samples"]),
            max_gap_seconds=gap_limit_seconds,
        )

        exposure = exposure_seconds(validation_times, gap_limit_seconds)
        durations = alarm_durations(alarms, exposure)
        observed_seconds = float(exposure.sum())
        alarmed_seconds = float(np.sum(exposure * alarms))
        observed_hours = observed_seconds / 3600.0

        rows.append({
            "method": method,
            "rows_total": n,
            "fit_rows": fit_end,
            "calibration_rows": calibration_end - fit_end,
            "validation_rows": n - calibration_end,
            "activation_percentile": activation_percentile,
            "clear_percentile": clear_percentile,
            "activation_threshold": activation_threshold,
            "clear_threshold": clear_threshold,
            "raw_score_far": float(
                (validation_scores > activation_threshold).mean()
            ),
            "persistent_alarm_sample_far": float(alarms.mean()),
            "validation_observed_hours": observed_hours,
            "validation_alarmed_hours": alarmed_seconds / 3600.0,
            "validation_fraction_time_alarmed": (
                alarmed_seconds / observed_seconds
                if observed_seconds
                else 0.0
            ),
            "alarm_episodes": len(activation_indices),
            "alarm_episodes_per_hour": (
                len(activation_indices) / observed_hours
                if observed_hours
                else 0.0
            ),
            "longest_alarm_episode_hours": (
                max(durations) / 3600.0 if durations else 0.0
            ),
        })

    return pd.DataFrame(rows)


def fit_models(
    X_fit: np.ndarray,
    X_calibration: np.ndarray,
    cfg: dict,
) -> dict:
    """Fit PCA and Isolation Forest; calibrate frozen score thresholds."""
    X_fit = np.asarray(X_fit, dtype=float)
    X_calibration = np.asarray(X_calibration, dtype=float)

    if X_fit.ndim != 2 or X_calibration.ndim != 2:
        raise ValueError("Fit and calibration data must be 2-D.")
    if X_fit.shape[1] != X_calibration.shape[1]:
        raise ValueError("Fit and calibration feature counts differ.")
    if not np.isfinite(X_fit).all() or not np.isfinite(X_calibration).all():
        raise ValueError("Fit or calibration data contain non-finite values.")

    seed = int(cfg["random_seed"])
    activation_percentile = float(cfg["threshold_percentile"])
    clear_percentile = float(
        cfg["normal_validation_clear_percentile"]
    )

    if not 0 < clear_percentile < activation_percentile < 100:
        raise ValueError(
            "Require 0 < clear percentile < activation percentile < 100."
        )

    models = {}

    pca_scaler = StandardScaler()
    X_fit_scaled = pca_scaler.fit_transform(X_fit)
    n_components = int(cfg["pca_components"])

    if n_components > min(X_fit_scaled.shape):
        raise ValueError("PCA components exceed fit matrix dimensions.")

    pca = PCA(n_components=n_components, random_state=seed)
    pca.fit(X_fit_scaled)

    def pca_score(values):
        scaled = pca_scaler.transform(np.asarray(values, dtype=float))
        reconstructed = pca.inverse_transform(pca.transform(scaled))
        return np.mean((scaled - reconstructed) ** 2, axis=1)

    pca_calibration_scores = pca_score(X_calibration)
    models["pca"] = {
        "score": pca_score,
        "threshold": float(np.percentile(
            pca_calibration_scores, activation_percentile
        )),
        "clear_threshold": float(np.percentile(
            pca_calibration_scores, clear_percentile
        )),
    }

    if_scaler = StandardScaler()
    X_fit_if = if_scaler.fit_transform(X_fit)
    iforest = IsolationForest(
        n_estimators=int(cfg["isolation_forest_estimators"]),
        contamination="auto",
        random_state=seed,
        n_jobs=-1,
    )
    iforest.fit(X_fit_if)

    def iforest_score(values):
        values = np.asarray(values, dtype=float)
        return -iforest.score_samples(if_scaler.transform(values))

    if_calibration_scores = iforest_score(X_calibration)
    models["isolation_forest"] = {
        "score": iforest_score,
        "threshold": float(np.percentile(
            if_calibration_scores, activation_percentile
        )),
        "clear_threshold": float(np.percentile(
            if_calibration_scores, clear_percentile
        )),
    }

    return models


def score_in_batches(score_function, X, batch_size: int = 20_000):
    """Score rows in chunks to limit temporary memory use."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D array.")
    chunks = [
        score_function(X[start:start + batch_size])
        for start in range(0, len(X), batch_size)
    ]
    return np.concatenate(chunks) if chunks else np.array([], dtype=float)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    config_path = project_root / "configs" / "batadal_v1.json"
    with config_path.open(encoding="utf-8") as stream:
        config = json.load(stream)

    normal_path = os.environ.get("BATADAL_NORMAL_CSV")
    frame, feature_columns = load_normal_csv(normal_path)
    report = validate_normal(frame, feature_columns, config)

    reports_dir = project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "batadal_normal_validation.csv"
    report.to_csv(report_path, index=False)

    print("BATADAL Training Dataset 1 normal-only validation")
    print(
        "No Training Dataset 2, test data, or attack intervals were loaded."
    )
    print(f"Features used: {len(feature_columns)}")
    print(report.to_string(index=False))
    print(f"Saved: {report_path}")


if __name__ == "__main__":
    main()
