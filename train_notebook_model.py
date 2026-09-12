"""Train the 39-feature notebook RF + scaler on local sim/HIL labeled CSVs."""
from __future__ import annotations

import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from models.notebook_pipeline import (
    DEFAULT_FREQUENCY,
    DEFAULT_SCALER_PATH,
    FALLBACK_SCALER_PATH,
    fit_and_save_scaler,
    rows_to_feature_matrix,
)

DATASETS = [
    Path("mini_grid_fault_data.csv"),
    Path("data_log.csv"),
]
MODEL_OUT = Path("models/random_forest_model.joblib")
COLAB_MODEL_BACKUP = Path("models/colab_random_forest_model.joblib")
COLAB_SCALER_BACKUP = Path("models/colab_scaler.joblib")


def _load_frames() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in DATASETS:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if "fault_type" not in df.columns:
            continue
        if "timestamp" in df.columns and "Timestamp" not in df.columns:
            df = df.rename(columns={"timestamp": "Timestamp"})
        if "Timestamp" not in df.columns:
            base = pd.Timestamp("2026-01-01")
            df["Timestamp"] = [base + pd.Timedelta(seconds=10 * i) for i in range(len(df))]
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
        df.dropna(subset=["Timestamp"], inplace=True)
        if "MG-LV-MSB_Frequency" not in df.columns:
            df["MG-LV-MSB_Frequency"] = DEFAULT_FREQUENCY
        frames.append(df)

    if not frames:
        raise FileNotFoundError("Need mini_grid_fault_data.csv and/or data_log.csv with fault_type labels.")

    combined = pd.concat(frames, ignore_index=True)
    combined.sort_values("Timestamp", inplace=True)
    return combined


def _backup_colab_artifacts() -> None:
    if MODEL_OUT.exists() and not COLAB_MODEL_BACKUP.exists():
        shutil.copy2(MODEL_OUT, COLAB_MODEL_BACKUP)
        print(f"Backed up existing model to {COLAB_MODEL_BACKUP}")
    if DEFAULT_SCALER_PATH.exists() and not COLAB_SCALER_BACKUP.exists():
        shutil.copy2(DEFAULT_SCALER_PATH, COLAB_SCALER_BACKUP)
        print(f"Backed up existing scaler to {COLAB_SCALER_BACKUP}")


def main() -> None:
    _backup_colab_artifacts()

    raw = _load_frames()
    features = rows_to_feature_matrix(raw)
    labels = raw.loc[features.index, "fault_type"].astype(str).str.strip().str.lower()
    # Match notebook LabelEncoder: Fault=0, Normal=1
    y = (labels == "normal").astype(int).to_numpy()

    scaler = fit_and_save_scaler(raw, DEFAULT_SCALER_PATH)
    if FALLBACK_SCALER_PATH.exists():
        shutil.copy2(DEFAULT_SCALER_PATH, FALLBACK_SCALER_PATH)

    X = scaler.transform(features.values)
    print(f"Training rows: {len(features)} (fault={(y == 0).sum()}, normal={(y == 1).sum()})")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print("Confusion matrix:\n", confusion_matrix(y_test, preds, labels=[0, 1]))
    print("\nClassification report:\n", classification_report(y_test, preds, target_names=["fault", "normal"]))

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_OUT)
    print(f"\nSaved deployment model to {MODEL_OUT}")
    print(f"Saved deployment scaler to {DEFAULT_SCALER_PATH}")


if __name__ == "__main__":
    main()
