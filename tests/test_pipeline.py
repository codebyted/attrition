import joblib
import pandas as pd

import train
from preprocess import FEATURE_COLS, SCHEMA, preprocess


def test_training_skips_rows_without_a_valid_label():
    raw = pd.DataFrame({
        "Age": [30, 40, 50, 60],
        "Attrition": ["Yes", "No", None, "10:07"],
    })

    X, y, _ = preprocess(raw, is_training=True)

    assert len(X) == 2
    assert y.tolist() == [1, 0]
    assert list(X.columns) == FEATURE_COLS


def test_inference_keeps_every_row():
    raw = pd.DataFrame({"age": [30, 41], "overtime": ["yes", "0"]})

    X, y, _ = preprocess(raw, medians={}, is_training=False)

    assert len(X) == 2
    assert y is None
    assert X["Age"].tolist() == [30, 41]
    assert X["OverTime"].tolist() == ["Yes", "No"]
    assert X["Department"].tolist() == ["Missing", "Missing"]  # not recorded


def test_load_all_csvs_drops_duplicate_rows(tmp_path):
    rows = pd.DataFrame({"Age": [30, 40], "Attrition": ["Yes", "No"]})
    rows.to_csv(tmp_path / "a.csv", index=False)
    rows.to_csv(tmp_path / "copy_of_a.csv", index=False)

    combined = train.load_all_csvs(tmp_path)

    assert len(combined) == 2


def test_saved_model_scores_a_default_employee():
    pkg = joblib.load(train.MODEL_PATH)
    raw = pd.DataFrame([{c: meta["default"] for c, meta in SCHEMA.items()}])

    X, _, _ = preprocess(raw, medians=pkg["medians"], is_training=False)
    prob = pkg["model"].predict_proba(X)[0][1]

    assert 0.0 <= prob <= 1.0
    assert pkg["features"] == FEATURE_COLS


def test_missing_numbers_stay_missing():
    X, _, _ = preprocess(pd.DataFrame({"Age": [30]}), medians={"MonthlyIncome": 5000}, is_training=False)
    assert X["MonthlyIncome"].isna().all()


def test_typical_employee_is_not_flagged_high_risk():
    pkg = joblib.load(train.MODEL_PATH)
    raw = pd.DataFrame([{c: meta["default"] for c, meta in SCHEMA.items()}])

    X, _, _ = preprocess(raw, medians=pkg["medians"], is_training=False)

    assert pkg["model"].predict_proba(X)[0][1] < 0.7
