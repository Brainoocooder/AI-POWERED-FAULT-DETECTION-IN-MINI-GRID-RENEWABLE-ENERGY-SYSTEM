"""Retrain the fault-detection Random Forest on available labeled data."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from models.predictor import FEATURE_COLUMNS, _build_feature_vector

DATASETS = [
    Path("mini_grid_fault_data.csv"),
    Path("data_log.csv"),
]
MODEL_OUT = Path("models/random_forest_model.joblib")


def _generate_hil_standby_samples(count: int = 120) -> pd.DataFrame:
    """Typical low-light / bench HIL readings that should be treated as normal."""
    rng = np.random.default_rng(42)
    rows = []
    for _ in range(count):
        rows.append(
            {
                "panel_voltage": round(float(rng.uniform(12.0, 15.5)), 2),
                "panel_current": round(float(rng.uniform(0.0, 0.35)), 3),
                "battery_voltage": round(float(rng.uniform(12.0, 13.8)), 2),
                "inverter_temp": round(float(rng.uniform(25.0, 35.0)), 1),
                "load_current": round(float(rng.uniform(0.0, 0.35)), 3),
                "fault_type": "normal",
            }
        )
    return pd.DataFrame(rows)


def _load_training_frames() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in DATASETS:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        label_col = "fault_type" if "fault_type" in df.columns else None
        if label_col is None:
            continue
        keep = [*FEATURE_COLUMNS, label_col]
        frames.append(df[keep].copy())
    frames.append(_generate_hil_standby_samples())
    if not frames:
        raise FileNotFoundError("No labeled training CSV files found.")
    combined = pd.concat(frames, ignore_index=True).drop_duplicates()
    return combined


def _to_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    rows = []
    for _, row in df.iterrows():
        sample = {k: float(row[k]) for k in FEATURE_COLUMNS}
        rows.append(_build_feature_vector(sample))
    return np.array(rows, dtype=float)


def main() -> None:
    df = _load_training_frames()
    y = (df["fault_type"].astype(str).str.strip().str.lower() != "normal").astype(int).to_numpy()
    X = _to_feature_matrix(df)

    print(f"Training samples: {len(df)} (fault={int(y.sum())}, normal={int((1-y).sum())})")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print("Confusion matrix:\n", confusion_matrix(y_test, preds))
    print("\nClassification report:\n", classification_report(y_test, preds, target_names=["normal", "fault"]))

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_OUT)
    print(f"\nSaved model to {MODEL_OUT}")


if __name__ == "__main__":
    main()
