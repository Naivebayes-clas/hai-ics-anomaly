"""Synthetic tests for the BATADAL normal-data loader."""
import pandas as pd
import pytest

from src.batadal_data import load_normal_csv


def make_normal_frame():
    return pd.DataFrame({
        "DATETIME": [
            "06/01/14 00",
            "06/01/14 01",
            "06/01/14 02",
        ],
        "FLOW_A": [1.0, 1.1, 1.2],
        "LEVEL_A": [3.0, 3.1, 3.2],
        "ATT_FLAG": [0, 0, 0],
    })


def test_load_normal_csv_parses_day_first_hourly_timestamps(tmp_path):
    path = tmp_path / "normal.csv"
    make_normal_frame().to_csv(path, index=False)

    frame, features = load_normal_csv(path)

    assert features == ["FLOW_A", "LEVEL_A"]
    assert frame["DATETIME"].iloc[0] == pd.Timestamp("2014-01-06 00:00")
    assert frame["DATETIME"].iloc[-1] == pd.Timestamp("2014-01-06 02:00")
    assert frame["ATT_FLAG"].tolist() == [0, 0, 0]


def test_loader_rejects_nonzero_attack_flag(tmp_path):
    frame = make_normal_frame()
    frame.loc[1, "ATT_FLAG"] = 1
    path = tmp_path / "not_normal.csv"
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match="ATT_FLAG=0"):
        load_normal_csv(path)


def test_loader_rejects_duplicate_timestamps(tmp_path):
    frame = make_normal_frame()
    frame.loc[2, "DATETIME"] = frame.loc[1, "DATETIME"]
    path = tmp_path / "duplicate_time.csv"
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Duplicate"):
        load_normal_csv(path)


def test_loader_rejects_missing_feature_values(tmp_path):
    frame = make_normal_frame()
    frame.loc[1, "FLOW_A"] = float("nan")
    path = tmp_path / "missing_value.csv"
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing or non-finite"):
        load_normal_csv(path)


def test_loader_rejects_invalid_timestamp_format(tmp_path):
    frame = make_normal_frame()
    frame.loc[0, "DATETIME"] = "2014-01-06 00:00:00"
    path = tmp_path / "bad_timestamp.csv"
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Invalid"):
        load_normal_csv(path)


def test_load_test_csv_accepts_matching_unlabeled_schema(tmp_path):
    from src.batadal_data import load_test_csv

    path = tmp_path / "test.csv"
    pd.DataFrame({
        "DATETIME": ["06/01/17 00", "06/01/17 01"],
        "FLOW_A": [1.0, 1.1],
        "LEVEL_A": [3.0, 3.1],
    }).to_csv(path, index=False)

    frame, features = load_test_csv(
        path,
        expected_features=["FLOW_A", "LEVEL_A"],
    )

    assert features == ["FLOW_A", "LEVEL_A"]
    assert len(frame) == 2


def test_load_test_csv_rejects_schema_mismatch(tmp_path):
    from src.batadal_data import load_test_csv
    import pytest

    path = tmp_path / "test.csv"
    pd.DataFrame({
        "DATETIME": ["06/01/17 00"],
        "FLOW_A": [1.0],
        "OTHER_SENSOR": [2.0],
    }).to_csv(path, index=False)

    with pytest.raises(ValueError, match="differ"):
        load_test_csv(path, expected_features=["FLOW_A", "LEVEL_A"])


def test_load_test_csv_rejects_label_column(tmp_path):
    from src.batadal_data import load_test_csv
    import pytest

    path = tmp_path / "test.csv"
    pd.DataFrame({
        "DATETIME": ["06/01/17 00"],
        "FLOW_A": [1.0],
        "ATT_FLAG": [1],
    }).to_csv(path, index=False)

    with pytest.raises(ValueError, match="label/metadata"):
        load_test_csv(path, expected_features=["FLOW_A", "ATT_FLAG"])
