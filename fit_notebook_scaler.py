"""Fit the StandardScaler used by the notebook Random Forest (39 features)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from models.notebook_pipeline import DEFAULT_FREQUENCY, SCALER_PATH, fit_and_save_scaler

DEFAULT_LABELED_CSV = Path("minigrid_dataset_labeled.csv")
FALLBACK_DATASETS = [
    Path("mini_grid_fault_data.csv"),
    Path("data_log.csv"),
]


def _load_labeled_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "timestamp" in df.columns and "Timestamp" not in df.columns:
        df = df.rename(columns={"timestamp": "Timestamp"})
    if "Timestamp" not in df.columns:
        raise ValueError(f"{path} must include a Timestamp column for lag/rolling features.")
    if "MG-LV-MSB_Frequency" not in df.columns:
        df["MG-LV-MSB_Frequency"] = DEFAULT_FREQUENCY
    return df


def _load_time_series_frames(labeled_csv: Path | None = None) -> pd.DataFrame:
    if labeled_csv and labeled_csv.exists():
        return _load_labeled_csv(labeled_csv)

    frames: list[pd.DataFrame] = []
    for index, path in enumerate(FALLBACK_DATASETS):
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if "timestamp" in df.columns and "Timestamp" not in df.columns:
            df = df.rename(columns={"timestamp": "Timestamp"})
        if "Timestamp" not in df.columns:
            base = pd.Timestamp("2026-01-01")
            df["Timestamp"] = [base + pd.Timedelta(seconds=10 * i + index * 100000) for i in range(len(df))]

        row = pd.DataFrame(
            {
                "Timestamp": df["Timestamp"],
                "panel_voltage": df["panel_voltage"].astype(float),
                "panel_current": df["panel_current"].astype(float),
                "battery_voltage": df["battery_voltage"].astype(float),
                "inverter_temp": df["inverter_temp"].astype(float),
                "load_current": df["load_current"].astype(float),
                "MG-LV-MSB_Frequency": DEFAULT_FREQUENCY,
            }
        )
        frames.append(row)

    if not frames:
        raise FileNotFoundError(
            "Place minigrid_dataset_labeled.csv in the project root, or keep mini_grid_fault_data.csv / data_log.csv."
        )
    combined = pd.concat(frames, ignore_index=True)
    combined["Timestamp"] = pd.to_datetime(combined["Timestamp"], errors="coerce")
    combined.dropna(subset=["Timestamp"], inplace=True)
    combined.sort_values("Timestamp", inplace=True)
    return combined


def main() -> None:
    labeled_csv = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_LABELED_CSV
    training_df = _load_time_series_frames(labeled_csv if labeled_csv.exists() else None)
    scaler = fit_and_save_scaler(training_df, SCALER_PATH)
    source = labeled_csv if labeled_csv.exists() else "fallback project CSV files"
    print(f"Fitted notebook scaler on {len(training_df)} raw rows from {source}.")
    print(f"Feature count: {scaler.n_features_in_}")
    print(f"Saved scaler to {SCALER_PATH}")


if __name__ == "__main__":
    main()
