"""Fixed HAI 23.05 unsupervised baseline benchmark.

Fit on train1-train3, calibrate thresholds on the first half of train4,
validate normal alarms on the second half of train4, and evaluate on the
official labeled test files. Test labels are used for reporting only.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from src.event_metrics import (
    attribute_attack_events,
    summarize_alarm_stream,
)

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


TIMESTAMP = "timestamp"
LABEL = "label"


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_csv(path)


def validate_sensor_frame(
    frame: pd.DataFrame,
    expected_features: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    if TIMESTAMP not in frame.columns:
        raise ValueError(f"Missing required column {TIMESTAMP!r}.")

    features = [column for column in frame.columns if column != TIMESTAMP]
    if not features:
        raise ValueError("No sensor columns found.")
    if expected_features is not None and features != expected_features:
        raise ValueError("Sensor columns/order differ between files.")

    result = frame.copy()
    result[TIMESTAMP] = pd.to_datetime(
        result[TIMESTAMP], format="mixed", errors="coerce"
    )
    if result[TIMESTAMP].isna().any():
        raise ValueError("Invalid timestamps found.")
    if result[TIMESTAMP].duplicated().any():
        raise ValueError("Duplicate sensor timestamps found.")
    if not result[TIMESTAMP].is_monotonic_increasing:
        raise ValueError("Sensor timestamps are not increasing.")

    for column in features:
        result[column] = pd.to_numeric(result[column], errors="coerce")

    values = result[features].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Sensor values contain NaN or infinity.")

    return result, features


def load_training(path: Path, expected_features=None):
    frame, features = validate_sensor_frame(
        read_csv(path),
        expected_features=expected_features,
    )
    return frame, features


def load_test_pair(
    sensor_path: Path,
    label_path: Path,
    expected_features: list[str],
) -> pd.DataFrame:
    sensors, _ = load_training(sensor_path, expected_features)
    labels = read_csv(label_path)

    if TIMESTAMP not in labels or LABEL not in labels:
        raise ValueError(f"{label_path}: expected timestamp and label columns.")
    if len(sensors) != len(labels):
        raise ValueError(
            f"Sensor/label row mismatch for {sensor_path.name}: "
            f"{len(sensors)} vs {len(labels)}."
        )

    label_times = pd.to_datetime(
        labels[TIMESTAMP], format="mixed", errors="coerce"
    ).reset_index(drop=True)
    if label_times.isna().any():
        raise ValueError(f"{label_path}: invalid label timestamps.")

    sensor_times = sensors[TIMESTAMP].reset_index(drop=True)
    exact_match = sensor_times.equals(label_times)
    minute_match = sensor_times.dt.floor("min").equals(
        label_times.dt.floor("min")
    )
    if not exact_match and not minute_match:
        raise ValueError(
            f"Sensor/label timestamps do not align for {sensor_path.name}."
        )

    label_values = pd.to_numeric(labels[LABEL], errors="coerce")
    if label_values.isna().any() or not set(label_values.unique()).issubset(
        {0, 1, 0.0, 1.0}
    ):
        raise ValueError(f"{label_path}: labels must be binary 0/1.")

    sensors[LABEL] = label_values.astype("int8").to_numpy()
    return sensors


def alarm_state(
    scores: np.ndarray,
    timestamps: pd.Series,
    threshold: float,
    trigger_samples: int,
    clear_samples: int,
    clear_threshold: float,
    max_gap_seconds: float,
) -> tuple[np.ndarray, list[int]]:
    """Apply consecutive-sample trigger/clear logic; return alarms and starts."""
    scores = np.asarray(scores, dtype=float)
    times = pd.to_datetime(timestamps, errors="coerce").reset_index(drop=True)

    if scores.ndim != 1 or len(scores) != len(times):
        raise ValueError("Scores and timestamps must have equal 1-D length.")
    if times.isna().any() or not times.is_monotonic_increasing:
        raise ValueError("Invalid or non-increasing timestamps.")
    if trigger_samples < 1 or clear_samples < 1:
        raise ValueError("Alarm persistence counts must be positive.")

    alarms = np.zeros(len(scores), dtype=np.int8)
    activations = []
    active = False
    high_count = 0
    low_count = 0

    for i, score in enumerate(scores):
        if i:
            gap = (times.iloc[i] - times.iloc[i - 1]).total_seconds()
            if gap > max_gap_seconds:
                high_count = 0
                low_count = 0

        if not np.isfinite(score):
            high_count = low_count = 0
            alarms[i] = int(active)
            continue

        if not active:
            high_count = high_count + 1 if score > threshold else 0
            if high_count >= trigger_samples:
                active = True
                activations.append(i)
                low_count = 0
        else:
            low_count = low_count + 1 if score < clear_threshold else 0
            if low_count >= clear_samples:
                active = False
                high_count = low_count = 0

        alarms[i] = int(active)

    return alarms, activations


def score_models(models: dict, X: np.ndarray, batch_size: int = 20000):
    """Score in batches to limit temporary memory use."""
    outputs = {name: [] for name in models}

    for start in range(0, len(X), batch_size):
        batch = X[start:start + batch_size]
        for name, model in models.items():
            outputs[name].append(model["score"](batch))

    return {
        name: np.concatenate(parts) if parts else np.array([], dtype=float)
        for name, parts in outputs.items()
    }


def binary_metrics(truth: np.ndarray, prediction: np.ndarray) -> dict:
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
    normal_far = fp / (fp + tn) if fp + tn else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "normal_sample_far": normal_far,
        "fraction_samples_alarmed": float(prediction.mean()),
    }


def positive_intervals(labels: np.ndarray) -> list[tuple[int, int]]:
    """Return positive intervals as half-open row ranges [start, end)."""
    labels = np.asarray(labels, dtype=int)
    starts = np.flatnonzero(
        (labels == 1) & np.r_[True, labels[:-1] == 0]
    )
    ends = np.flatnonzero(
        (labels == 1) & np.r_[labels[1:] == 0, True]
    )
    return [(int(start), int(end) + 1) for start, end in zip(starts, ends)]


def evaluate_test(
    name: str,
    frame: pd.DataFrame,
    feature_columns: list[str],
    models: dict,
    cfg: dict,
) -> tuple[list[dict], list[dict]]:
    X = frame[feature_columns].to_numpy(dtype=float)
    truth = frame[LABEL].to_numpy(dtype=int)
    times = frame[TIMESTAMP].reset_index(drop=True)

    scores_by_model = score_models(models, X)
    point_rows = []
    event_rows = []

    for method, scores in scores_by_model.items():
        model = models[method]
        threshold = model["threshold"]

        alarms, activations = alarm_state(
            scores=scores,
            timestamps=times,
            threshold=threshold,
            trigger_samples=int(cfg["alarm_trigger_samples"]),
            clear_samples=int(cfg["alarm_clear_samples"]),
            clear_threshold=(
                threshold
                * float(cfg["alarm_clear_threshold_ratio"])
            ),
            max_gap_seconds=float(
                cfg["max_contiguous_gap_seconds"]
            ),
        )

        point = binary_metrics(truth, alarms)
        stream = summarize_alarm_stream(
            truth=truth,
            alarm=alarms,
            timestamps=times,
            max_gap_seconds=float(
                cfg["max_contiguous_gap_seconds"]
            ),
        )

        normal_mask = truth == 0
        normal_sample_alarm_fraction = (
            float(alarms[normal_mask].mean())
            if normal_mask.any()
            else np.nan
        )

        point_rows.append({
            "test_file": name,
            "method": method,
            "threshold": threshold,
            **point,
            "normal_rows": int(normal_mask.sum()),
            "normal_sample_alarm_fraction": normal_sample_alarm_fraction,
            **stream,
        })

        for event in attribute_attack_events(
            truth=truth,
            alarm=alarms,
            timestamps=times,
            max_gap_seconds=float(
                cfg["max_contiguous_gap_seconds"]
            ),
        ):
            event_rows.append({
                "test_file": name,
                "method": method,
                **event,
            })

        print(
            f"{name} | {method}: "
            f"F1={point['f1']:.4f}, "
            f"recall={point['recall']:.4f}, "
            f"normal FAR={normal_sample_alarm_fraction:.4f}, "
            f"alarm episodes={stream['alarm_episodes']}, "
            f"false episode starts on normal="
            f"{stream['false_alarm_episode_starts_on_normal']}, "
            f"fraction time alarmed="
            f"{stream['fraction_observed_time_alarmed']:.4f}, "
            f"attacks={len(attribute_attack_events(truth, alarms, times, float(cfg['max_contiguous_gap_seconds'])))}"
        )

    return point_rows, event_rows


def write_reports(
    output_dir: Path,
    validation_rows: list[dict],
    point_rows: list[dict],
    event_rows: list[dict],
) -> dict[str, Path]:
    """Write benchmark report tables and return their paths."""
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "normal_validation": output_dir / "normal_validation.csv",
        "test_metrics": output_dir / "test_metrics.csv",
        "event_metrics": output_dir / "event_metrics.csv",
    }

    pd.DataFrame(validation_rows).to_csv(
        paths["normal_validation"], index=False
    )
    pd.DataFrame(point_rows).to_csv(paths["test_metrics"], index=False)
    pd.DataFrame(event_rows).to_csv(paths["event_metrics"], index=False)

    return paths

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("HAI_DATA_DIR"),
        help="Path to local HAI 23.05 folder; defaults to HAI_DATA_DIR.",
    )
    parser.add_argument(
        "--config",
        default="configs/default.json",
        help="JSON configuration path.",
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

    output_dir = project_root / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_paths = [
        data_dir / f"hai-train{i}.csv" for i in range(1, 5)
    ]

    # Read train1-3 separately and take a reproducible sample from each.
    rng = np.random.default_rng(int(cfg["random_seed"]))
    fit_parts = []
    feature_columns = None

    for path in train_paths[:3]:
        frame, columns = load_training(path, feature_columns)
        if feature_columns is None:
            feature_columns = columns

        take = min(int(cfg["train_rows_per_file"]), len(frame))
        indices = np.sort(
            rng.choice(len(frame), size=take, replace=False)
        )
        fit_parts.append(frame.iloc[indices][feature_columns].to_numpy(float))
        print(f"Fit source {path.name}: sampled {take:,} of {len(frame):,}")

    X_fit = np.concatenate(fit_parts, axis=0)

    # Train4 is reserved: first half calibrates thresholds; second half is
    # normal-only validation. It is not used to fit either model.
    train4, _ = load_training(train_paths[3], feature_columns)
    split = len(train4) // 2
    calibration = train4.iloc[:split]
    validation = train4.iloc[split:]

    X_calibration = calibration[feature_columns].to_numpy(dtype=float)
    X_validation = validation[feature_columns].to_numpy(dtype=float)

    scaler_pca = StandardScaler()
    X_fit_pca = scaler_pca.fit_transform(X_fit)
    n_components = int(cfg["pca_components"])
    if n_components > min(X_fit_pca.shape):
        raise ValueError("pca_components exceeds training matrix dimensions.")

    pca = PCA(n_components=n_components, random_state=int(cfg["random_seed"]))
    pca.fit(X_fit_pca)

    def pca_score(batch):
        scaled = scaler_pca.transform(batch)
        reconstruction = pca.inverse_transform(pca.transform(scaled))
        return np.mean((scaled - reconstruction) ** 2, axis=1)

    scaler_if = StandardScaler()
    X_fit_if = scaler_if.fit_transform(X_fit)
    isolation_forest = IsolationForest(
        n_estimators=int(cfg["isolation_forest_estimators"]),
        contamination="auto",
        random_state=int(cfg["random_seed"]),
        n_jobs=-1,
    )
    isolation_forest.fit(X_fit_if)

    def if_score(batch):
        return -isolation_forest.score_samples(scaler_if.transform(batch))

    models = {
        "pca": {
            "score": pca_score,
            "calibration_scores": pca_score(X_calibration),
        },
        "isolation_forest": {
            "score": if_score,
            "calibration_scores": if_score(X_calibration),
        },
    }

    percentile = float(cfg["threshold_percentile"])
    for model in models.values():
        model["threshold"] = float(
            np.percentile(model["calibration_scores"], percentile)
        )

    print("\nHAI 23.05 fixed baseline")
    print(f"Fit rows sampled: {len(X_fit):,}")
    print(f"Train4 calibration rows: {len(calibration):,}")
    print(f"Train4 normal-validation rows: {len(validation):,}")
    print(
        "Official test files are evaluated once; do not tune from their "
        "labels if they are to remain final test results."
    )

    validation_scores = score_models(models, X_validation)
    validation_rows = []

    for method, scores in validation_scores.items():
        model = models[method]
        alarms, activations = alarm_state(
            scores=scores,
            timestamps=validation[TIMESTAMP].reset_index(drop=True),
            threshold=model["threshold"],
            trigger_samples=int(cfg["alarm_trigger_samples"]),
            clear_samples=int(cfg["alarm_clear_samples"]),
            clear_threshold=model["threshold"]
            * float(cfg["alarm_clear_threshold_ratio"]),
            max_gap_seconds=float(cfg["max_contiguous_gap_seconds"]),
        )
        validation_rows.append({
            "method": method,
            "threshold": model["threshold"],
            "normal_validation_rows": len(validation),
            "normal_sample_far": float(alarms.mean()),
            "alarm_episodes": len(activations),
            "fraction_validation_samples_alarmed": float(alarms.mean()),
        })
        print(
            f"Train4 normal validation | {method}: "
            f"sample FAR={alarms.mean():.4f}, "
            f"alarm episodes={len(activations)}"
        )

    point_rows = []
    event_rows = []

    for test_number in (1, 2):
        sensor_path = data_dir / f"hai-test{test_number}.csv"
        label_path = data_dir / f"label-test{test_number}.csv"
        test_frame = load_test_pair(
            sensor_path,
            label_path,
            feature_columns,
        )
        points, events = evaluate_test(
            f"test{test_number}",
            test_frame,
            feature_columns,
            models,
            cfg,
        )
        point_rows.extend(points)
        event_rows.extend(events)

    report_paths = write_reports(
        output_dir,
        validation_rows,
        point_rows,
        event_rows,
    )

    print(f"\nReports written to {output_dir}")
    print(
        "Interpretation caution: the official test labels were used only "
        "for evaluation in this script. Once you inspect these metrics and "
        "change the model/config, these test files become development data."
    )


if __name__ == "__main__":
    main()
