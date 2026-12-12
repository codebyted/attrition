"""
train.py
========
Reads all CSVs from data/, preprocesses them through preprocess.py,
trains a CatBoostClassifier, evaluates on a held-out test set, and
saves a single model package to model/model.pkl.

What is saved in model.pkl
───────────────────────────
  model      – trained CatBoostClassifier
  features   – ordered list of feature column names (FEATURE_COLS)
  medians    – {col: median} computed from the TRAINING set only;
               supplied to preprocess() at inference time
  metrics    – classification report dict from the test set
  cat_cols   – list of categorical column names (passed to CatBoost)

Usage
─────
    python train.py
"""

import sys
import os
import glob
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from catboost import CatBoostClassifier

# preprocess.py lives in the same directory
from preprocess import preprocess, FEATURE_COLS, CAT_COLS, NUMERIC_COLS

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR   = PROJECT_DIR / "data"
MODEL_DIR  = PROJECT_DIR / "model"
MODEL_PATH = MODEL_DIR / "model.pkl"


def load_all_csvs(data_dir: Path) -> pd.DataFrame:
    """
    Find every *.csv in data_dir, load each one, and concatenate them.
    Handles inconsistent schemas — missing columns will be handled by
    preprocess() using schema defaults.
    """
    csv_files = sorted(glob.glob(str(data_dir / "*.csv")))
    if not csv_files:
        print(f"[ERROR] No CSV files found in {data_dir}/")
        sys.exit(1)

    frames = []
    for path in csv_files:
        try:
            df = pd.read_csv(path)
            print(f"  ✓ Loaded {path}  ({len(df):,} rows, {df.shape[1]} columns)")
            frames.append(df)
        except Exception as e:
            print(f"  ✗ Skipping {path}: {e}")

    if not frames:
        print("[ERROR] All CSV files failed to load.")
        sys.exit(1)

    # Deduplicate columns within each individual CSV first (some exports have
    # repeated headers). This prevents a single CSV from causing issues.
    frames = [f.loc[:, ~f.columns.duplicated(keep="first")] for f in frames]

    combined = pd.concat(frames, ignore_index=True)

    # After concat, columns with the same name from different CSVs become
    # two-column DataFrames when indexed — this crashes pd.to_numeric().
    # Keep only the first occurrence of every column name.
    before = combined.shape[1]
    combined = combined.loc[:, ~combined.columns.duplicated(keep="first")]
    dropped = before - combined.shape[1]
    if dropped:
        print(f"  [INFO] Removed {dropped} duplicate column(s) after concat.")

    # The same rows can arrive from several files (copies of one export).
    # Duplicates would land in both the train and the test split and inflate
    # the test scores, so keep each distinct row once.
    before_rows = len(combined)
    combined = combined.drop_duplicates().reset_index(drop=True)
    if before_rows != len(combined):
        print(f"  [INFO] Removed {before_rows - len(combined):,} duplicate row(s).")

    print(f"\n  Total rows across all files: {len(combined):,}")
    print(f"  Total unique columns        : {combined.shape[1]}")
    return combined


def main():
    print("\n════════════════════════════════════════════════")
    print("   Employee Attrition — Model Training Pipeline")
    print("════════════════════════════════════════════════\n")

    # ── 1. Load data ───────────────────────────────────────────────────────────
    print("[1/5] Loading CSV files from data/ …")
    raw_df = load_all_csvs(DATA_DIR)

    # ── 2. Preprocess ──────────────────────────────────────────────────────────
    # is_training=True → medians are computed FROM this dataset and returned.
    # This is the only place medians should ever be computed; they are then
    # packaged into model.pkl so app.py can use the same values at inference.
    print("\n[2/5] Preprocessing (alias mapping, type casting, imputation) …")
    X, y, medians = preprocess(raw_df, medians=None, is_training=True)

    if y is None:
        print("[ERROR] No 'Attrition' target column found in any CSV.")
        sys.exit(1)

    print(f"  Labelled rows  : {len(X):,} (rows without a valid Attrition label are skipped)")
    print(f"  Feature matrix : {X.shape}")
    print(f"  Target balance : Stay={( y==0).sum():,}  Leave={(y==1).sum():,}")

    # ── 3. Train / test split ─────────────────────────────────────────────────
    # stratify=y keeps the leave/stay ratio equal in both splits so neither
    # split is accidentally dominated by one class.
    print("\n[3/5] Splitting 80% train / 20% test (stratified) …")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    # ── 4. Train CatBoostClassifier ───────────────────────────────────────────
    # Why CatBoost?
    #   • Handles categorical columns natively — no one-hot encoding needed.
    #   • Robust to missing values and small datasets.
    #   • scale_pos_weight compensates for class imbalance without SMOTE.
    #   • verbose=0 keeps output clean.
    print("\n[4/5] Training CatBoostClassifier …")

    # Compute class weight to handle imbalance
    n_neg   = (y_train == 0).sum()
    n_pos   = (y_train == 1).sum()
    pos_weight = n_neg / n_pos if n_pos > 0 else 1.0
    print(f"  scale_pos_weight = {pos_weight:.2f}  (compensates for class imbalance)")

    # CatBoost needs the INTEGER positions of categorical columns
    cat_feature_indices = [FEATURE_COLS.index(c) for c in CAT_COLS]

    model = CatBoostClassifier(
        iterations=500,           # number of boosting rounds
        learning_rate=0.05,       # step size per round
        depth=6,                  # tree depth — keeps model generalisable
        scale_pos_weight=pos_weight,
        cat_features=cat_feature_indices,
        eval_metric="AUC",        # optimise separability, not raw accuracy
        early_stopping_rounds=40, # stop if AUC on validation set doesn't improve
        random_seed=42,
        verbose=0,
        allow_writing_files=False,  # no catboost_info/ training logs
    )

    # Early stopping needs its own validation split. Using the test set here
    # would pick the best iteration by test score and overstate the metrics.
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
    )
    model.fit(
        X_fit, y_fit,
        eval_set=(X_val, y_val),
        use_best_model=True,
    )
    print("  Training complete.")

    # ── 5. Evaluate and save ──────────────────────────────────────────────────
    print("\n[5/5] Evaluating on held-out test set …")
    y_pred = model.predict(X_test)
    report = classification_report(
        y_test, y_pred,
        target_names=["Stay (0)", "Leave (1)"],
        output_dict=True,
    )
    print(classification_report(y_test, y_pred, target_names=["Stay (0)", "Leave (1)"]))

    # Package everything the app needs in one bundle
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    package = {
        "model"   : model,
        "features": FEATURE_COLS,    # ordered list — app builds DataFrame in this order
        "medians" : medians,          # training-set medians for numeric imputation
        "cat_cols": CAT_COLS,         # categorical column names (for reference)
        "metrics" : report,           # test-set classification report
    }
    joblib.dump(package, MODEL_PATH)
    print(f"\n✅ Model package saved → {MODEL_PATH}")
    print("   Run:  streamlit run app.py\n")


if __name__ == "__main__":
    main()