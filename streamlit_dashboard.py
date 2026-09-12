from __future__ import annotations

import json
import random
import time
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
import pandas as pd
import requests
import streamlit as st
import simpy

from models.notebook_pipeline import NotebookSampleHistory
from models.predictor import DEFAULT_MODEL_PATH, FEATURE_COLUMNS, load_fault_model, predict_fault
from simulation.arduino_parser import parse_hil_payload_line

PREDICTION_LOG_PATH = Path("simulation/prediction_records.csv")

SIM_SOURCES = {"Simulation"}
HIL_SOURCES = {"HIL (Serial)", "HIL (HTTP)"}


class MiniGridSimPyEngine:
    def __init__(self, profile: str, seed: Optional[int] = None, initial_state: Optional[Dict[str, float]] = None):
        self.profile = profile
        self.rng = random.Random(seed)
        self.env = simpy.Environment()
        self.state = {
            "panel_voltage": 18.1,
            "panel_current": 5.2,
            "battery_voltage": 12.6,
            "inverter_temp": 34.0,
            "load_current": 3.1,
        }
        if initial_state:
            for key in FEATURE_COLUMNS:
                if key in initial_state:
                    self.state[key] = float(initial_state[key])
        self.fault_mode: Optional[str] = None

        self.env.process(self._pv_process())
        self.env.process(self._load_process())
        self.env.process(self._thermal_process())
        self.env.process(self._battery_process())
        if self.profile == "Random fault injection":
            self.env.process(self._fault_injection_process())

    def _pv_process(self):
        while True:
            day_shape = 0.85 + 0.15 * ((self.env.now % 60) / 60.0)
            self.state["panel_current"] = 5.0 * day_shape + self.rng.uniform(-0.5, 0.5)
            self.state["panel_voltage"] = 18.0 + self.rng.uniform(-0.6, 0.6)

            if self.fault_mode == "wiring_fault":
                self.state["panel_current"] = self.rng.uniform(0.1, 1.0)
            elif self.fault_mode == "panel_undervoltage":
                self.state["panel_voltage"] = self.rng.uniform(15.5, 16.8)

            self.state["panel_current"] = max(self.state["panel_current"], 0.0)
            yield self.env.timeout(1)

    def _load_process(self):
        while True:
            base_load = 3.0 + self.rng.uniform(-0.7, 0.9)
            self.state["load_current"] = max(0.0, base_load)
            if self.fault_mode == "overcurrent":
                self.state["load_current"] = self.rng.uniform(5.6, 8.0)
            yield self.env.timeout(1)

    def _thermal_process(self):
        while True:
            self.state["inverter_temp"] += self.rng.uniform(-0.5, 0.5)
            self.state["inverter_temp"] += 0.22 * (self.state["load_current"] - 3.0)

            if self.fault_mode == "overheat":
                self.state["inverter_temp"] += self.rng.uniform(1.0, 2.0)

            self.state["inverter_temp"] = min(max(self.state["inverter_temp"], 24.0), 85.0)
            yield self.env.timeout(1)

    def _battery_process(self):
        while True:
            delta = 0.02 * (self.state["panel_current"] - self.state["load_current"])
            self.state["battery_voltage"] += delta + self.rng.uniform(-0.04, 0.04)

            if self.fault_mode == "battery_undervoltage":
                self.state["battery_voltage"] -= self.rng.uniform(0.08, 0.2)

            self.state["battery_voltage"] = min(max(self.state["battery_voltage"], 9.0), 13.8)
            yield self.env.timeout(1)

    def _fault_injection_process(self):
        while True:
            if self.fault_mode is None and self.rng.random() < 0.18:
                self.fault_mode = self.rng.choice(
                    ["overheat", "battery_undervoltage", "overcurrent", "wiring_fault", "panel_undervoltage"]
                )
                active_duration = self.rng.randint(6, 14)
                yield self.env.timeout(active_duration)
                self.fault_mode = None
            else:
                yield self.env.timeout(2)

    def step(self, step_seconds: int = 2) -> Dict[str, float]:
        self.env.run(until=self.env.now + step_seconds)
        return {k: round(float(self.state[k]), 3) for k in FEATURE_COLUMNS}


HISTORY_COLUMNS = [
    "timestamp",
    *FEATURE_COLUMNS,
    "predicted_label",
    "system_state",
    "confidence",
    "rule_status",
    "rule_fault_type",
    "combined_state",
    "predictions_agree",
    "alarm",
    "alarm_count",
    "danger_alarm_count",
    "warning_alarm_count",
    "source",
]

EXPORT_COLUMNS = [
    "timestamp",
    *FEATURE_COLUMNS,
    "ai_prediction",
    "ai_state",
    "ai_confidence",
    "rule_prediction",
    "rule_fault_type",
    "combined_state",
    "predictions_agree",
    "alarm",
    "alarm_count",
    "danger_alarm_count",
    "warning_alarm_count",
    "source",
]


def _default_history_df() -> pd.DataFrame:
    return pd.DataFrame(columns=HISTORY_COLUMNS)


def _load_persistent_history_df() -> pd.DataFrame:
    if PREDICTION_LOG_PATH.exists():
        return pd.read_csv(PREDICTION_LOG_PATH)
    return _default_history_df()


def _save_persistent_history_df(df: pd.DataFrame) -> None:
    PREDICTION_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PREDICTION_LOG_PATH, index=False)


def _init_state() -> None:
    if "history_df" not in st.session_state:
        st.session_state.history_df = _default_history_df()
    if "full_history_df" not in st.session_state:
        st.session_state.full_history_df = _default_history_df()
    if "sim_history_df" not in st.session_state:
        st.session_state.sim_history_df = _default_history_df()
    if "sim_full_history_df" not in st.session_state:
        st.session_state.sim_full_history_df = _default_history_df()
    if "hil_history_df" not in st.session_state:
        st.session_state.hil_history_df = _default_history_df()
    if "hil_full_history_df" not in st.session_state:
        st.session_state.hil_full_history_df = _default_history_df()
    if "persistent_history_df" not in st.session_state:
        st.session_state.persistent_history_df = _load_persistent_history_df()
    if "dataset_idx" not in st.session_state:
        st.session_state.dataset_idx = 0
    if "serial_buffer_error" not in st.session_state:
        st.session_state.serial_buffer_error = None
    if "sim_engine" not in st.session_state:
        st.session_state.sim_engine = None
    if "sim_engine_profile" not in st.session_state:
        st.session_state.sim_engine_profile = None
    if "sim_started_at" not in st.session_state:
        st.session_state.sim_started_at = None
    if "sim_config_signature" not in st.session_state:
        st.session_state.sim_config_signature = None
    if "sim_last_step_time" not in st.session_state:
        st.session_state.sim_last_step_time = None
    if "sim_duration_hours" not in st.session_state:
        st.session_state.sim_duration_hours = 0.02
    if "sim_speed" not in st.session_state:
        st.session_state.sim_speed = 60
    if "simulation_active" not in st.session_state:
        st.session_state.simulation_active = False
    if "hil_active" not in st.session_state:
        st.session_state.hil_active = False
    if "hil_serial_conn" not in st.session_state:
        st.session_state.hil_serial_conn = None
    if "hil_serial_signature" not in st.session_state:
        st.session_state.hil_serial_signature = None
    if "hil_connection_mode" not in st.session_state:
        st.session_state.hil_connection_mode = "HIL (Serial)"
    if "sim_notebook_history" not in st.session_state:
        st.session_state.sim_notebook_history = NotebookSampleHistory()
    if "hil_notebook_history" not in st.session_state:
        st.session_state.hil_notebook_history = NotebookSampleHistory()
    if "sim_initial_values" not in st.session_state:
        st.session_state.sim_initial_values = {
            "panel_voltage": 18.1,
            "panel_current": 5.2,
            "battery_voltage": 12.6,
            "inverter_temp": 34.0,
            "load_current": 3.1,
        }


ALARM_THRESHOLDS = {
    "panel_voltage": {"safe": (17.4, 18.8), "warn": (16.8, 19.2), "unit": "V", "label": "Panel Voltage"},
    "panel_current": {"safe": (4.0, 6.0), "warn": (3.0, 7.0), "unit": "A", "label": "Panel Current"},
    "battery_voltage": {"safe": (12.0, 13.6), "warn": (11.0, 14.0), "unit": "V", "label": "Battery Voltage"},
    "inverter_temp": {"safe": (25.0, 50.0), "warn": (20.0, 60.0), "unit": "C", "label": "Inverter Temperature"},
    "load_current": {"safe": (2.0, 5.0), "warn": (1.0, 6.0), "unit": "A", "label": "Load Current"},
}

TREND_SERIES = [
    ("panel_voltage", "Panel Voltage", "V", "#22d3ee"),
    ("panel_current", "Panel Current", "A", "#fbbf24"),
    ("battery_voltage", "Battery Voltage", "V", "#4ade80"),
    ("inverter_temp", "Inverter Temp", "C", "#f87171"),
    ("load_current", "Load Current", "A", "#a78bfa"),
]

CHART_THEME = {
    "figure.facecolor": "#0f172a",
    "axes.facecolor": "#111827",
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#cbd5e1",
    "axes.titlecolor": "#e2e8f0",
    "xtick.color": "#94a3b8",
    "ytick.color": "#94a3b8",
    "text.color": "#e2e8f0",
    "grid.color": "#334155",
    "grid.alpha": 0.35,
}


def _with_chart_theme():
    return plt.rc_context(CHART_THEME)


def classify_fault_from_sensor_thresholds(sample: Dict[str, float], timestamp: datetime) -> tuple[str, str]:
    """Rule engine aligned with dashboard thresholds and HIL/bench behaviour."""
    panel_v = float(sample.get("panel_voltage", 0.0))
    panel_i = float(sample.get("panel_current", 0.0))
    load_i = float(sample.get("load_current", 0.0))
    temp = float(sample.get("inverter_temp", 0.0))
    health = build_signal_health(sample)

    # Bench / night / low-light standby: low currents and no critical sensor breach.
    if panel_i < 0.5 and load_i < 0.5 and temp <= 45 and health["battery_voltage"]["level"] != "danger":
        return "Normal", "Standby"

    if temp > 45 or health["inverter_temp"]["level"] == "danger":
        return "Fault", "Overheating"
    if health["battery_voltage"]["level"] == "danger":
        return "Fault", "Battery_Fault"
    if health["load_current"]["level"] == "danger":
        return "Fault", "Overcurrent"
    if health["panel_voltage"]["level"] == "danger" and panel_i >= 0.5:
        return "Fault", "Panel_Undervoltage"
    if health["panel_current"]["level"] == "danger":
        if panel_v > 15.0:
            return "Fault", "Wiring_Fault"
        return "Fault", "Low_PV_Current"

    hour = timestamp.hour
    if 6 <= hour <= 18 and panel_v > 15.0 and panel_i < 1.0:
        return "Fault", "PV_Underperformance"

    if any(health[key]["level"] == "warning" for key in FEATURE_COLUMNS):
        return "Normal", "Warning"

    return "Normal", "None"


def classify_fault_from_dataset_rules(sample: Dict[str, float], timestamp: datetime) -> tuple[str, str]:
    if sample.get("Battery_Active_Power") is not None:
        battery_power = float(sample["Battery_Active_Power"])
        pv_power = float(sample.get("PVPCS_Active_Power", 0.0))
        load_power = float(sample.get("GE_Active_Power", 0.0))
        frequency = float(sample.get("MG-LV-MSB_Frequency", 60.0))
        temperature = float(sample.get("Inlet_Temperature_of_Chilled_Water", sample.get("inverter_temp", 0.0)))

        if battery_power < -100 or battery_power > 80:
            return "Fault", "Battery_Fault"
        if load_power > 200:
            return "Fault", "Overload"
        if temperature > 45:
            return "Fault", "Overheating"
        if frequency < 59.0 or frequency > 61.0:
            return "Fault", "Frequency_Fault"

        hour = timestamp.hour
        if 6 <= hour <= 18 and pv_power < 10:
            return "Fault", "PV_Underperformance"
        return "Normal", "None"

    return classify_fault_from_sensor_thresholds(sample, timestamp)


def _signal_level(value: float, safe_range: tuple[float, float], warn_range: tuple[float, float]) -> str:
    safe_min, safe_max = safe_range
    warn_min, warn_max = warn_range

    if value < warn_min or value > warn_max:
        return "danger"
    if value < safe_min or value > safe_max:
        return "warning"
    return "safe"


def build_signal_health(sample: Dict[str, float]) -> Dict[str, Dict[str, str]]:
    result: Dict[str, Dict[str, str]] = {}

    for key, config in ALARM_THRESHOLDS.items():
        level = _signal_level(float(sample[key]), config["safe"], config["warn"])
        result[key] = {
            "level": level,
            "unit": config["unit"],
            "label": config["label"],
            "value": f"{float(sample[key]):.3f}",
        }

    return result


def _is_standby_sample(sample: Dict[str, float]) -> bool:
    panel_i = float(sample.get("panel_current", 0.0))
    load_i = float(sample.get("load_current", 0.0))
    temp = float(sample.get("inverter_temp", 0.0))
    battery_v = float(sample.get("battery_voltage", 0.0))
    return panel_i < 0.5 and load_i < 0.5 and temp <= 45 and 11.0 <= battery_v <= 14.5


def build_threshold_alarms(sample: Dict[str, float]) -> tuple[list[str], list[str]]:
    warning_alarms: list[str] = []
    danger_alarms: list[str] = []
    standby = _is_standby_sample(sample)
    signal_health = build_signal_health(sample)
    for key in FEATURE_COLUMNS:
        if standby and key in {"panel_voltage", "panel_current", "load_current"}:
            continue
        if signal_health[key]["level"] == "danger":
            danger_alarms.append(f"{signal_health[key]['label']} out of safe range ({signal_health[key]['value']} {signal_health[key]['unit']})")
        elif signal_health[key]["level"] == "warning":
            warning_alarms.append(f"{signal_health[key]['label']} approaching limit ({signal_health[key]['value']} {signal_health[key]['unit']})")

    return warning_alarms, danger_alarms


def build_active_alarms(sample: Dict[str, float], prediction_result: Dict[str, Optional[float]]) -> list[str]:
    warning_alarms, danger_alarms = build_threshold_alarms(sample)
    alarms: list[str] = [*danger_alarms, *warning_alarms]

    if str(prediction_result.get("system_state", "normal")) == "fault":
        alarms.insert(0, f"ML fault detected: {prediction_result.get('predicted_label', 'unknown')}")

    return alarms


@st.cache_resource
def get_model(model_path: str):
    return load_fault_model(model_path)


def _build_sim_signature(profile: str, step_seconds: int, duration_seconds: int, initial_values: Dict[str, float]) -> str:
    payload = {
        "profile": profile,
        "step_seconds": step_seconds,
        "duration_seconds": duration_seconds,
        "initial_values": initial_values,
    }
    return json.dumps(payload, sort_keys=True)


def _format_sim_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def sample_from_simpy(
    profile: str,
    step_seconds: int,
    initial_values: Dict[str, float],
    speed_multiplier: int = 1,
) -> Dict[str, float]:
    if (
        st.session_state.sim_engine is None
        or st.session_state.sim_config_signature != _build_sim_signature(profile, step_seconds, int(float(st.session_state.sim_duration_hours) * 3600), initial_values)
    ):
        st.session_state.sim_engine = MiniGridSimPyEngine(profile=profile, initial_state=initial_values)
        st.session_state.sim_engine_profile = profile
        st.session_state.sim_config_signature = _build_sim_signature(profile, step_seconds, int(float(st.session_state.sim_duration_hours) * 3600), initial_values)
        st.session_state.sim_started_at = 0.0
        st.session_state.sim_last_step_time = 0.0

    remaining = float(int(float(st.session_state.sim_duration_hours) * 3600)) - float(st.session_state.sim_engine.env.now)
    if remaining <= 0:
        return {k: float(st.session_state.sim_engine.state[k]) for k in FEATURE_COLUMNS}

    advance_seconds = int(max(step_seconds, step_seconds * max(1, speed_multiplier)))
    return st.session_state.sim_engine.step(step_seconds=int(min(advance_seconds, remaining)))


def sample_from_hil_http(endpoint: str, timeout_sec: float = 2.0) -> Dict[str, float]:
    response = requests.get(endpoint, timeout=timeout_sec)
    response.raise_for_status()
    payload = response.json()

    # Accept either raw feature payload or nested under latest_data.
    data = payload.get("latest_data", payload)
    return {key: float(data[key]) for key in FEATURE_COLUMNS}


def _hil_serial_signature(com_port: str, baud_rate: int) -> str:
    return f"{com_port}:{baud_rate}"


def close_hil_serial() -> None:
    conn = st.session_state.get("hil_serial_conn")
    if conn is not None:
        try:
            if conn.is_open:
                conn.close()
        except Exception:
            pass
    st.session_state.hil_serial_conn = None
    st.session_state.hil_serial_signature = None


def sample_from_hil_serial(com_port: str, baud_rate: int) -> Dict[str, float]:
    try:
        import serial
    except ImportError as exc:
        raise RuntimeError("pyserial is not installed. Install with: pip install pyserial") from exc

    signature = _hil_serial_signature(com_port, baud_rate)
    conn = st.session_state.get("hil_serial_conn")
    if (
        conn is None
        or st.session_state.get("hil_serial_signature") != signature
        or not getattr(conn, "is_open", False)
    ):
        close_hil_serial()
        st.session_state.hil_serial_conn = serial.Serial(com_port, baud_rate, timeout=2.0)
        st.session_state.hil_serial_signature = signature
        conn = st.session_state.hil_serial_conn

    for _ in range(40):
        raw = conn.readline()
        if not raw:
            continue
        line = raw.decode("utf-8", errors="ignore").strip()
        sample = parse_hil_payload_line(line)
        if sample is not None:
            return sample

    raise ValueError(
        "No valid Arduino CSV sample received. Check COM port, wiring, and baud rate (9600)."
    )


def append_history(sample: Dict[str, float], result: Dict[str, Optional[float]], source: str, max_rows: int) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    timestamp_dt = datetime.now()
    warning_alarms, danger_alarms = build_threshold_alarms(sample)
    alarms = [*danger_alarms, *warning_alarms]
    if str(result.get("system_state", "normal")) == "fault":
        alarms.insert(0, f"ML fault detected: {result.get('predicted_label', 'unknown')}")

    rule_status, rule_fault_type = classify_fault_from_dataset_rules(sample, timestamp_dt)
    ai_fault = str(result.get("system_state", "normal")) == "fault"
    rule_fault = rule_status == "Fault"
    predictions_agree = "Yes" if ai_fault == rule_fault else "No"
    if ai_fault or rule_fault or len(danger_alarms) > 0:
        combined_state = "fault"
    elif len(warning_alarms) > 0:
        combined_state = "warning"
    else:
        combined_state = "normal"

    new_row = {
        "timestamp": timestamp,
        **sample,
        **result,
        "rule_status": rule_status,
        "rule_fault_type": rule_fault_type,
        "combined_state": combined_state,
        "predictions_agree": predictions_agree,
        "alarm": " | ".join(alarms) if alarms else "System back to normal operation",
        "alarm_count": len(alarms),
        "danger_alarm_count": len(danger_alarms),
        "warning_alarm_count": len(warning_alarms),
        "source": source,
    }
    tab_history_key = "sim_history_df" if source == "Simulation" else "hil_history_df"
    tab_full_key = "sim_full_history_df" if source == "Simulation" else "hil_full_history_df"

    st.session_state[tab_history_key] = pd.concat(
        [st.session_state[tab_history_key], pd.DataFrame([new_row])], ignore_index=True
    ).tail(max_rows)
    st.session_state[tab_full_key] = pd.concat(
        [st.session_state[tab_full_key], pd.DataFrame([new_row])], ignore_index=True
    )

    # Keep legacy combined buffers for backward-compatible exports.
    st.session_state.history_df = st.session_state[tab_history_key]
    st.session_state.full_history_df = pd.concat(
        [st.session_state.sim_full_history_df, st.session_state.hil_full_history_df], ignore_index=True
    )

    st.session_state.persistent_history_df = pd.concat(
        [st.session_state.persistent_history_df, pd.DataFrame([new_row])], ignore_index=True
    )
    _save_persistent_history_df(st.session_state.persistent_history_df)


def _get_complete_export_df() -> pd.DataFrame:
    frames = []
    if not st.session_state.persistent_history_df.empty:
        frames.append(st.session_state.persistent_history_df)
    for key in ("sim_full_history_df", "hil_full_history_df"):
        if not st.session_state[key].empty:
            frames.append(st.session_state[key])
    if not frames:
        return _default_history_df()

    combined = pd.concat(frames, ignore_index=True)
    if "timestamp" in combined.columns:
        combined = combined.drop_duplicates(subset=["timestamp", "source"], keep="last")
    return combined.sort_values("timestamp").reset_index(drop=True)


def _get_tab_export_df(tab: str, session_full_df: pd.DataFrame) -> pd.DataFrame:
    sources = SIM_SOURCES if tab == "simulation" else HIL_SOURCES
    frames = []

    persistent = st.session_state.persistent_history_df
    if not persistent.empty and "source" in persistent.columns:
        filtered = persistent[persistent["source"].astype(str).isin(sources)]
        if not filtered.empty:
            frames.append(filtered)

    if not session_full_df.empty:
        if "source" in session_full_df.columns:
            session_filtered = session_full_df[session_full_df["source"].astype(str).isin(sources)]
            if not session_filtered.empty:
                frames.append(session_filtered)
        else:
            frames.append(session_full_df)

    if not frames:
        return _default_history_df()

    combined = pd.concat(frames, ignore_index=True)
    if "timestamp" in combined.columns:
        combined = combined.drop_duplicates(subset=["timestamp", "source"], keep="last")
    return combined.sort_values("timestamp").reset_index(drop=True)


def _clear_sim_state() -> None:
    st.session_state.sim_history_df = _default_history_df()
    st.session_state.sim_full_history_df = _default_history_df()
    st.session_state.sim_engine = None
    st.session_state.sim_engine_profile = None
    st.session_state.sim_config_signature = None
    st.session_state.sim_started_at = None
    st.session_state.sim_last_step_time = None
    st.session_state.simulation_active = False
    st.session_state.sim_notebook_history.reset()
    st.session_state.history_df = st.session_state.sim_history_df
    st.session_state.full_history_df = pd.concat(
        [st.session_state.sim_full_history_df, st.session_state.hil_full_history_df], ignore_index=True
    )


def _clear_hil_state() -> None:
    st.session_state.hil_history_df = _default_history_df()
    st.session_state.hil_full_history_df = _default_history_df()
    st.session_state.hil_active = False
    close_hil_serial()
    st.session_state.hil_notebook_history.reset()
    st.session_state.full_history_df = pd.concat(
        [st.session_state.sim_full_history_df, st.session_state.hil_full_history_df], ignore_index=True
    )


def build_export_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=EXPORT_COLUMNS)

    export_df = df.copy()
    export_df["ai_prediction"] = export_df.get("predicted_label", "")
    export_df["ai_state"] = export_df.get("system_state", "")
    export_df["ai_confidence"] = export_df.get("confidence", "")
    export_df["rule_prediction"] = export_df.get("rule_status", "")
    export_df["rule_fault_type"] = export_df.get("rule_fault_type", "")

    if "predictions_agree" not in export_df.columns:
        ai_fault = export_df["ai_state"].astype(str).str.lower() == "fault"
        rule_fault = export_df["rule_prediction"].astype(str).str.lower() == "fault"
        export_df["predictions_agree"] = (ai_fault == rule_fault).map({True: "Yes", False: "No"})

    for column in EXPORT_COLUMNS:
        if column not in export_df.columns:
            export_df[column] = ""

    return export_df[EXPORT_COLUMNS]


def _dataframe_to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Predictions") -> bytes:
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name[:31])
    buffer.seek(0)
    return buffer.getvalue()


def _analysis_workbook_bytes(
    parameter_averages: pd.DataFrame,
    alignment_summary: pd.DataFrame,
    sim_vs_hil: pd.DataFrame,
    raw_export: pd.DataFrame,
) -> bytes:
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        parameter_averages.to_excel(writer, index=False, sheet_name="Parameter Averages")
        alignment_summary.to_excel(writer, index=False, sheet_name="AI vs Rules")
        if not sim_vs_hil.empty:
            sim_vs_hil.to_excel(writer, index=False, sheet_name="Simulation vs HIL")
        raw_export.to_excel(writer, index=False, sheet_name="Raw Predictions")
    buffer.seek(0)
    return buffer.getvalue()


def build_parameter_averages(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    sources = ["All", *sorted(df["source"].dropna().astype(str).unique().tolist())]
    rows: list[dict] = []

    for source in sources:
        subset = df if source == "All" else df[df["source"].astype(str) == source]
        if subset.empty:
            continue
        for column in FEATURE_COLUMNS:
            series = subset[column].astype(float)
            meta = ALARM_THRESHOLDS[column]
            rows.append(
                {
                    "source": source,
                    "parameter": meta["label"],
                    "unit": meta["unit"],
                    "samples": len(subset),
                    "mean": round(float(series.mean()), 3),
                    "min": round(float(series.min()), 3),
                    "max": round(float(series.max()), 3),
                    "std": round(float(series.std(ddof=0)), 3),
                }
            )

    return pd.DataFrame(rows)


def build_prediction_alignment_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    sources = ["All", *sorted(df["source"].dropna().astype(str).unique().tolist())]
    rows: list[dict] = []

    for source in sources:
        subset = df if source == "All" else df[df["source"].astype(str) == source]
        if subset.empty:
            continue

        ai_fault = subset["system_state"].astype(str).str.lower() == "fault"
        rule_fault = subset["rule_status"].astype(str).str.lower() == "fault"
        if "predictions_agree" in subset.columns:
            agree = subset["predictions_agree"].astype(str).str.lower() == "yes"
        else:
            agree = ai_fault == rule_fault

        confidence = pd.to_numeric(subset.get("confidence"), errors="coerce")
        agreement_pct = float(agree.mean() * 100) if len(subset) else 0.0

        rows.append(
            {
                "source": source,
                "samples": len(subset),
                "ai_fault_count": int(ai_fault.sum()),
                "rule_fault_count": int(rule_fault.sum()),
                "ai_fault_rate_pct": round(float(ai_fault.mean() * 100), 2),
                "rule_fault_rate_pct": round(float(rule_fault.mean() * 100), 2),
                "predictions_agree_count": int(agree.sum()),
                "prediction_agreement_pct": round(agreement_pct, 2),
                "avg_ai_confidence_pct": round(float(confidence.mean() * 100), 2) if confidence.notna().any() else None,
                "alignment_status": "Aligned" if agreement_pct >= 90 else "Partial" if agreement_pct >= 70 else "Review",
            }
        )

    return pd.DataFrame(rows)


def build_simulation_vs_hil_comparison(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "source" not in df.columns:
        return pd.DataFrame()

    simulation_df = df[df["source"].astype(str) == "Simulation"]
    hil_df = df[df["source"].astype(str).str.contains("HIL", na=False)]
    if simulation_df.empty or hil_df.empty:
        return pd.DataFrame()

    rows: list[dict] = []
    for column in FEATURE_COLUMNS:
        sim_mean = float(simulation_df[column].astype(float).mean())
        hil_mean = float(hil_df[column].astype(float).mean())
        delta = hil_mean - sim_mean
        pct_diff = (delta / sim_mean * 100) if abs(sim_mean) > 1e-9 else 0.0
        meta = ALARM_THRESHOLDS[column]
        rows.append(
            {
                "parameter": meta["label"],
                "unit": meta["unit"],
                "simulation_avg": round(sim_mean, 3),
                "hil_avg": round(hil_mean, 3),
                "difference": round(delta, 3),
                "difference_pct": round(pct_diff, 2),
                "within_10_percent": "Yes" if abs(pct_diff) <= 10 else "No",
            }
        )

    return pd.DataFrame(rows)


def render_analysis_section(df: pd.DataFrame, export_slug: str) -> None:
    st.subheader("Session analysis & averages")

    if df.empty:
        st.info("Run simulation or HIL samples to generate analysis averages.")
        return

    parameter_averages = build_parameter_averages(df)
    alignment_summary = build_prediction_alignment_summary(df)
    sim_vs_hil = build_simulation_vs_hil_comparison(df)
    raw_export = build_export_dataframe(df)

    st.markdown("#### Parameter averages by source")
    st.dataframe(parameter_averages, use_container_width=True, hide_index=True)

    st.markdown("#### AI model vs rule-based alignment")
    st.dataframe(alignment_summary, use_container_width=True, hide_index=True)

    if not sim_vs_hil.empty:
        st.markdown("#### Simulation vs HIL comparison")
        st.caption("Compare average sensor values between Simulation and HIL to check whether they align.")
        st.dataframe(sim_vs_hil, use_container_width=True, hide_index=True)
    else:
        st.caption("Simulation vs HIL comparison appears when both sources are present in the session data.")

    analysis_cols = st.columns(2)
    with analysis_cols[0]:
        st.download_button(
            f"Download {export_slug} analysis summary (CSV)",
            data=parameter_averages.to_csv(index=False).encode("utf-8"),
            file_name=f"mini_grid_{export_slug}_analysis_averages.csv",
            mime="text/csv",
            use_container_width=True,
            key=f"download_{export_slug}_analysis_csv",
        )
    with analysis_cols[1]:
        try:
            st.download_button(
                f"Download {export_slug} analysis workbook (Excel)",
                data=_analysis_workbook_bytes(parameter_averages, alignment_summary, sim_vs_hil, raw_export),
                file_name=f"mini_grid_{export_slug}_analysis_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                key=f"download_{export_slug}_analysis_xlsx",
            )
        except ImportError:
            st.caption("Install openpyxl for Excel export: pip install openpyxl")


def _get_comparison_dataframe() -> pd.DataFrame:
    frames = []
    for key in ("sim_full_history_df", "hil_full_history_df"):
        if not st.session_state[key].empty:
            frames.append(st.session_state[key])
    if not frames:
        return _default_history_df()
    combined = pd.concat(frames, ignore_index=True)
    if "timestamp" in combined.columns:
        combined = combined.sort_values("timestamp").reset_index(drop=True)
    return combined


def _split_sim_hil_frames(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if df.empty or "source" not in df.columns:
        return pd.DataFrame(), pd.DataFrame()
    simulation_df = df[df["source"].astype(str) == "Simulation"].copy()
    hil_df = df[df["source"].astype(str).isin(HIL_SOURCES)].copy()
    return simulation_df, hil_df


def _fig_to_bytes(fig: plt.Figure) -> bytes:
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=180, pad_inches=0.25, facecolor=fig.get_facecolor())
    plt.close(fig)
    buffer.seek(0)
    return buffer.getvalue()


def _build_sensor_average_comparison_chart(sim_vs_hil: pd.DataFrame) -> bytes:
    with _with_chart_theme():
        labels = sim_vs_hil["parameter"].tolist()
        sim_vals = sim_vs_hil["simulation_avg"].astype(float).tolist()
        hil_vals = sim_vs_hil["hil_avg"].astype(float).tolist()
        x = np.arange(len(labels))
        width = 0.36

        fig, ax = plt.subplots(figsize=(11, 5.5))
        ax.bar(x - width / 2, sim_vals, width, label="Simulation", color="#38bdf8", edgecolor="#0ea5e9")
        ax.bar(x + width / 2, hil_vals, width, label="HIL", color="#a78bfa", edgecolor="#8b5cf6")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=18, ha="right")
        ax.set_ylabel("Average value")
        ax.set_title("Average Sensor Readings: Simulation vs HIL", fontweight="bold", pad=12)
        ax.legend(loc="upper right")
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        return _fig_to_bytes(fig)


def _build_trend_overlay_chart(simulation_df: pd.DataFrame, hil_df: pd.DataFrame, max_points: int = 120) -> bytes:
    with _with_chart_theme():
        fig, axes = plt.subplots(len(TREND_SERIES), 1, figsize=(12, 11), sharex=False)
        if len(TREND_SERIES) == 1:
            axes = [axes]

        sim_tail = simulation_df.tail(max_points).reset_index(drop=True)
        hil_tail = hil_df.tail(max_points).reset_index(drop=True)

        for ax, (column, label, unit, color) in zip(axes, TREND_SERIES):
            if not sim_tail.empty:
                ax.plot(
                    range(len(sim_tail)),
                    sim_tail[column].astype(float),
                    color="#38bdf8",
                    linewidth=2,
                    label="Simulation",
                )
            if not hil_tail.empty:
                ax.plot(
                    range(len(hil_tail)),
                    hil_tail[column].astype(float),
                    color="#a78bfa",
                    linewidth=2,
                    linestyle="--",
                    label="HIL",
                )
            ax.set_title(f"{label} ({unit})", loc="left", fontsize=11, fontweight="bold", color=color, pad=8)
            ax.grid(True, axis="y", alpha=0.3)
            ax.set_xlabel("Sample index", fontsize=9)
            ax.legend(loc="upper right", fontsize=8)

        fig.suptitle("Sensor Trend Overlay (recent samples)", fontsize=14, fontweight="bold", y=0.995)
        fig.subplots_adjust(hspace=0.48, top=0.94, bottom=0.08)
        return _fig_to_bytes(fig)


def _build_fault_detection_comparison_chart(alignment_summary: pd.DataFrame) -> bytes:
    compare_df = alignment_summary[alignment_summary["source"].astype(str).isin(["Simulation", *HIL_SOURCES])].copy()
    if compare_df.empty:
        compare_df = alignment_summary[alignment_summary["source"].astype(str) != "All"].copy()
    if compare_df.empty:
        with _with_chart_theme():
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.text(0.5, 0.5, "No comparison data", ha="center", va="center")
            ax.axis("off")
            return _fig_to_bytes(fig)

    labels = compare_df["source"].astype(str).tolist()
    x = np.arange(len(labels))
    width = 0.25

    with _with_chart_theme():
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(x - width, compare_df["ai_fault_rate_pct"], width, label="AI fault rate (%)", color="#f87171")
        ax.bar(x, compare_df["rule_fault_rate_pct"], width, label="Rule fault rate (%)", color="#fbbf24")
        ax.bar(x + width, compare_df["prediction_agreement_pct"], width, label="AI–Rule agreement (%)", color="#4ade80")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=12, ha="right")
        ax.set_ylim(0, 105)
        ax.set_ylabel("Rate (%)")
        ax.set_title("Fault Detection & Agreement: Simulation vs HIL", fontweight="bold", pad=12)
        ax.legend(loc="upper right")
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        return _fig_to_bytes(fig)


def _build_state_distribution_chart(simulation_df: pd.DataFrame, hil_df: pd.DataFrame) -> bytes:
    states = ["normal", "warning", "fault"]
    state_labels = ["Normal", "Warning", "Fault"]

    def _counts(df: pd.DataFrame) -> list[int]:
        if df.empty or "combined_state" not in df.columns:
            return [0, 0, 0]
        series = df["combined_state"].astype(str).str.lower()
        return [int((series == state).sum()) for state in states]

    sim_counts = _counts(simulation_df)
    hil_counts = _counts(hil_df)
    x = np.arange(len(state_labels))
    width = 0.36

    with _with_chart_theme():
        fig, ax = plt.subplots(figsize=(9, 5))
        sim_bars = ax.bar(x - width / 2, sim_counts, width, label="Simulation", color="#38bdf8", edgecolor="#0ea5e9")
        hil_bars = ax.bar(x + width / 2, hil_counts, width, label="HIL", color="#a78bfa", edgecolor="#8b5cf6")
        ax.set_xticks(x)
        ax.set_xticklabels(state_labels)
        ax.set_ylabel("Sample count")
        ax.set_title("Combined System State Distribution", fontweight="bold", pad=12)
        ax.legend(loc="upper right")
        ax.grid(True, axis="y", alpha=0.3)
        for bars in (sim_bars, hil_bars):
            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, height + 0.3, f"{int(height)}", ha="center", fontsize=9)
        fig.tight_layout()
        return _fig_to_bytes(fig)


def _build_comparison_report_figure(
    sim_vs_hil: pd.DataFrame,
    simulation_df: pd.DataFrame,
    hil_df: pd.DataFrame,
    alignment_summary: pd.DataFrame,
) -> bytes:
    with _with_chart_theme():
        fig = plt.figure(figsize=(14, 16))
        gs = fig.add_gridspec(3, 2, height_ratios=[1, 1.2, 1], hspace=0.38, wspace=0.28)

        ax1 = fig.add_subplot(gs[0, :])
        labels = sim_vs_hil["parameter"].tolist()
        x = np.arange(len(labels))
        width = 0.36
        ax1.bar(x - width / 2, sim_vs_hil["simulation_avg"], width, label="Simulation", color="#38bdf8")
        ax1.bar(x + width / 2, sim_vs_hil["hil_avg"], width, label="HIL", color="#a78bfa")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=15, ha="right")
        ax1.set_title("Average Sensor Readings", fontweight="bold")
        ax1.legend()
        ax1.grid(True, axis="y", alpha=0.3)

        ax2 = fig.add_subplot(gs[1, 0])
        sim_tail = simulation_df.tail(80).reset_index(drop=True)
        hil_tail = hil_df.tail(80).reset_index(drop=True)
        if not sim_tail.empty:
            ax2.plot(sim_tail["inverter_temp"], color="#38bdf8", label="Simulation")
        if not hil_tail.empty:
            ax2.plot(hil_tail["inverter_temp"], color="#a78bfa", linestyle="--", label="HIL")
        ax2.set_title("Inverter Temperature Trend", fontweight="bold")
        ax2.set_xlabel("Sample index")
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)

        ax3 = fig.add_subplot(gs[1, 1])
        if not sim_tail.empty:
            ax3.plot(sim_tail["panel_voltage"], color="#38bdf8", label="Simulation")
        if not hil_tail.empty:
            ax3.plot(hil_tail["panel_voltage"], color="#a78bfa", linestyle="--", label="HIL")
        ax3.set_title("Panel Voltage Trend", fontweight="bold")
        ax3.set_xlabel("Sample index")
        ax3.legend(fontsize=8)
        ax3.grid(True, alpha=0.3)

        ax4 = fig.add_subplot(gs[2, 0])
        compare_df = alignment_summary[alignment_summary["source"].astype(str).isin(["Simulation", *HIL_SOURCES])]
        if compare_df.empty:
            compare_df = alignment_summary[alignment_summary["source"].astype(str) != "All"]
        if not compare_df.empty:
            lbls = compare_df["source"].astype(str).tolist()
            xi = np.arange(len(lbls))
            w = 0.25
            ax4.bar(xi - w, compare_df["ai_fault_rate_pct"], w, label="AI fault %", color="#f87171")
            ax4.bar(xi, compare_df["rule_fault_rate_pct"], w, label="Rule fault %", color="#fbbf24")
            ax4.bar(xi + w, compare_df["prediction_agreement_pct"], w, label="Agreement %", color="#4ade80")
            ax4.set_xticks(xi)
            ax4.set_xticklabels(lbls, rotation=12, ha="right")
            ax4.set_ylim(0, 105)
        ax4.set_title("Fault Detection Comparison", fontweight="bold")
        ax4.legend(fontsize=8)
        ax4.grid(True, axis="y", alpha=0.3)

        ax5 = fig.add_subplot(gs[2, 1])
        state_labels = ["Normal", "Warning", "Fault"]
        states = ["normal", "warning", "fault"]
        sim_c = [int((simulation_df["combined_state"].astype(str).str.lower() == s).sum()) for s in states] if not simulation_df.empty else [0, 0, 0]
        hil_c = [int((hil_df["combined_state"].astype(str).str.lower() == s).sum()) for s in states] if not hil_df.empty else [0, 0, 0]
        xs = np.arange(len(state_labels))
        ax5.bar(xs - 0.18, sim_c, 0.36, label="Simulation", color="#38bdf8")
        ax5.bar(xs + 0.18, hil_c, 0.36, label="HIL", color="#a78bfa")
        ax5.set_xticks(xs)
        ax5.set_xticklabels(state_labels)
        ax5.set_title("System State Distribution", fontweight="bold")
        ax5.legend(fontsize=8)
        ax5.grid(True, axis="y", alpha=0.3)

        fig.suptitle("Mini-grid Simulation vs HIL Comparison Report", fontsize=16, fontweight="bold", y=0.995)
        return _fig_to_bytes(fig)


def render_comparison_tab() -> None:
    st.subheader("Simulation vs HIL Comparison")
    st.caption(
        "Compare sensor averages, trends, and fault-detection outcomes between SimPy simulation and "
        "hardware-in-the-loop runs. Use the charts and downloads below for documentation."
    )

    combined_df = _get_comparison_dataframe()
    simulation_df, hil_df = _split_sim_hil_frames(combined_df)

    if simulation_df.empty or hil_df.empty:
        missing = []
        if simulation_df.empty:
            missing.append("Simulation")
        if hil_df.empty:
            missing.append("HIL")
        st.warning(f"Collect data from both sources to enable comparison. Missing: {', '.join(missing)}.")
        if not combined_df.empty:
            st.markdown("#### Available session data")
            st.dataframe(build_export_dataframe(combined_df).tail(30), use_container_width=True, hide_index=True)
        return

    sim_vs_hil = build_simulation_vs_hil_comparison(combined_df)
    alignment_summary = build_prediction_alignment_summary(combined_df)
    parameter_averages = build_parameter_averages(combined_df)
    raw_export = build_export_dataframe(combined_df)

    metric_cols = st.columns(4)
    metric_cols[0].metric("Simulation samples", len(simulation_df))
    metric_cols[1].metric("HIL samples", len(hil_df))
    within_10 = int(sim_vs_hil["within_10_percent"].astype(str).eq("Yes").sum()) if not sim_vs_hil.empty else 0
    metric_cols[2].metric("Sensors within 10%", f"{within_10}/{len(FEATURE_COLUMNS)}")
    sim_align = alignment_summary[alignment_summary["source"].astype(str) == "Simulation"]
    hil_align = alignment_summary[alignment_summary["source"].astype(str).isin(HIL_SOURCES)]
    agree_sim = float(sim_align["prediction_agreement_pct"].iloc[0]) if not sim_align.empty else 0.0
    agree_hil = float(hil_align["prediction_agreement_pct"].mean()) if not hil_align.empty else 0.0
    metric_cols[3].metric("AI–Rule agreement", f"Sim {agree_sim:.0f}% | HIL {agree_hil:.0f}%")

    avg_chart = _build_sensor_average_comparison_chart(sim_vs_hil)
    trend_chart = _build_trend_overlay_chart(simulation_df, hil_df)
    fault_chart = _build_fault_detection_comparison_chart(alignment_summary)
    state_chart = _build_state_distribution_chart(simulation_df, hil_df)
    report_chart = _build_comparison_report_figure(sim_vs_hil, simulation_df, hil_df, alignment_summary)

    chart_tabs = st.tabs(
        ["Sensor averages", "Trend overlay", "Fault detection", "State distribution", "Full report"]
    )
    chart_bytes = [avg_chart, trend_chart, fault_chart, state_chart, report_chart]
    chart_names = [
        "sensor_averages",
        "trend_overlay",
        "fault_detection",
        "state_distribution",
        "comparison_report",
    ]
    for tab, png, name in zip(chart_tabs, chart_bytes, chart_names):
        with tab:
            st.image(png, use_container_width=True)
            st.download_button(
                "Download chart (PNG)",
                data=png,
                file_name=f"mini_grid_{name}.png",
                mime="image/png",
                use_container_width=True,
                key=f"download_compare_{name}",
            )

    st.markdown("### Comparison tables")
    table_cols = st.columns(2)
    with table_cols[0]:
        st.markdown("#### Parameter averages")
        st.dataframe(sim_vs_hil, use_container_width=True, hide_index=True)
    with table_cols[1]:
        st.markdown("#### AI vs rule alignment")
        st.dataframe(alignment_summary, use_container_width=True, hide_index=True)

    download_cols = st.columns(3)
    with download_cols[0]:
        st.download_button(
            "Download full report (PNG)",
            data=report_chart,
            file_name="mini_grid_simulation_vs_hil_report.png",
            mime="image/png",
            use_container_width=True,
            key="download_compare_full_report",
        )
    with download_cols[1]:
        st.download_button(
            "Download comparison data (CSV)",
            data=sim_vs_hil.to_csv(index=False).encode("utf-8"),
            file_name="mini_grid_simulation_vs_hil_comparison.csv",
            mime="text/csv",
            use_container_width=True,
            key="download_compare_csv",
        )
    with download_cols[2]:
        try:
            st.download_button(
                "Download analysis workbook (Excel)",
                data=_analysis_workbook_bytes(parameter_averages, alignment_summary, sim_vs_hil, raw_export),
                file_name="mini_grid_simulation_vs_hil_analysis.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                key="download_compare_xlsx",
            )
        except ImportError:
            st.caption("Install openpyxl for Excel export.")


def render_tab_downloads(export_slug: str, tab: str, session_full_df: pd.DataFrame) -> None:
    st.markdown("**Downloads**")
    export_df = build_export_dataframe(_get_tab_export_df(tab, session_full_df))
    row_count = len(export_df)

    st.download_button(
        f"Download {export_slug} records (CSV, {row_count} rows)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name=f"mini_grid_{export_slug}_predictions.csv",
        mime="text/csv",
        use_container_width=True,
        key=f"download_{export_slug}_csv",
        disabled=row_count == 0,
    )
    try:
        st.download_button(
            f"Download {export_slug} records (Excel, {row_count} rows)",
            data=_dataframe_to_excel_bytes(export_df, sheet_name=export_slug.title()),
            file_name=f"mini_grid_{export_slug}_predictions.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
            key=f"download_{export_slug}_xlsx",
            disabled=row_count == 0,
        )
    except ImportError:
        st.caption("Install openpyxl for Excel export: pip install openpyxl")

    if row_count == 0:
        st.caption(f"No {export_slug} records yet. Run samples in this tab first.")


def render_metric_card(title: str, value: str, subtitle: str, level: str) -> None:
    color_map = {
        "safe": ("#052e16", "#22c55e", "#bbf7d0"),
        "warning": ("#3f2b00", "#f59e0b", "#fde68a"),
        "danger": ("#450a0a", "#ef4444", "#fecaca"),
        "neutral": ("#0b1120", "#38bdf8", "#bae6fd"),
    }
    background, border, accent = color_map.get(level, color_map["neutral"])
    st.markdown(
        f"""
        <div style="background:linear-gradient(135deg,{background},#111827);border:1px solid rgba(255,255,255,0.08);border-left:6px solid {border};padding:20px 22px 18px;border-radius:16px;box-shadow:0 10px 24px rgba(0,0,0,0.2);min-height:140px;margin-bottom:18px;">
            <div style="font-size:13px;letter-spacing:0.08em;text-transform:uppercase;color:{accent};font-weight:800;">{title}</div>
            <div style="font-size:28px;font-weight:800;line-height:1.1;margin-top:10px;color:#ffffff;">{value}</div>
            <div style="font-size:14px;margin-top:12px;color:{accent};font-weight:600;line-height:1.4;">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_signal_cards(latest: pd.Series, fault_count: int, sim_elapsed: float, sim_remaining: float) -> None:
    signal_health = build_signal_health({k: float(latest[k]) for k in FEATURE_COLUMNS})
    ai_state = str(latest["system_state"]).upper()
    rule_state = str(latest.get("rule_status", "Normal")).upper()
    rule_fault_type = str(latest.get("rule_fault_type", "None"))
    predictions_agree = str(latest.get("predictions_agree", "Yes"))

    st.markdown("#### Prediction comparison")
    summary_cols = st.columns(3, gap="large")
    with summary_cols[0]:
        render_metric_card(
            "AI Model Prediction",
            str(latest["predicted_label"]),
            f"State: {ai_state}",
            "danger" if ai_state == "FAULT" else "safe",
        )
    with summary_cols[1]:
        render_metric_card(
            "Rule-Based Prediction",
            rule_state,
            f"Fault type: {rule_fault_type}",
            "danger" if rule_state == "FAULT" else "safe",
        )
    with summary_cols[2]:
        agreement_level = "safe" if predictions_agree == "Yes" else "warning"
        if sim_elapsed > 0 or sim_remaining > 0:
            timer_text = (
                f"Fault count: {fault_count} | "
                f"Sim elapsed: {_format_sim_duration(sim_elapsed)} | "
                f"Remaining: {_format_sim_duration(sim_remaining)}"
            )
        else:
            timer_text = f"Fault count: {fault_count} | Live monitoring"
        render_metric_card(
            "Prediction Agreement",
            predictions_agree,
            timer_text,
            agreement_level,
        )

    st.markdown("#### Sensor readings")
    render_map = {"safe": "safe", "warning": "warning", "danger": "danger"}

    def _render_sensor_card(key: str) -> None:
        meta = signal_health[key]
        render_metric_card(
            meta["label"],
            f"{meta['value']} {meta['unit']}",
            "NORMAL" if meta["level"] == "safe" else "WARNING" if meta["level"] == "warning" else "FAULT",
            render_map[meta["level"]],
        )

    row_one = st.columns(3, gap="large")
    for col, key in zip(row_one, FEATURE_COLUMNS[:3]):
        with col:
            _render_sensor_card(key)

    row_two = st.columns(2, gap="large")
    with row_two[0]:
        _render_sensor_card(FEATURE_COLUMNS[3])
    with row_two[1]:
        _render_sensor_card(FEATURE_COLUMNS[4])


def _trend_x_axis(chart_df: pd.DataFrame) -> tuple[pd.Series | range, str, bool]:
    if "timestamp" in chart_df.columns:
        timestamps = pd.to_datetime(chart_df["timestamp"], errors="coerce")
        if not timestamps.isna().all():
            return timestamps, "Date & Time", True
    return range(len(chart_df)), "Sample", False


def _format_sparkline_stat(value: float, unit: str) -> str:
    return f"{value:.2f} {unit}".strip()


def _render_sparkline_card(chart_df: pd.DataFrame, column: str, label: str, unit: str, color: str) -> None:
    values = chart_df[column].to_numpy(dtype=float)
    if len(values) == 0:
        st.info(f"No data for {label}")
        return

    current = float(values[-1])
    vmin = float(values.min())
    vmax = float(values.max())
    vavg = float(values.mean())
    sample = {key: float(chart_df[key].iloc[-1]) for key in FEATURE_COLUMNS if key in chart_df.columns}
    level = build_signal_health(sample)[column]["level"]
    accent = {"safe": color, "warning": "#f59e0b", "danger": "#ef4444"}.get(level, color)

    st.markdown(
        f"""
        <div style="background:linear-gradient(145deg,#111827,#0b1220);border:1px solid rgba(255,255,255,0.08);
        border-top:3px solid {accent};border-radius:14px;padding:14px 16px 8px;margin-bottom:8px;
        box-shadow:0 8px 20px rgba(0,0,0,0.22);">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;">
                <div>
                    <div style="font-size:12px;letter-spacing:0.06em;text-transform:uppercase;color:{color};font-weight:700;">{label}</div>
                    <div style="font-size:26px;font-weight:800;color:#ffffff;margin-top:4px;">{_format_sparkline_stat(current, unit)}</div>
                </div>
                <div style="text-align:right;font-size:11px;color:#94a3b8;line-height:1.5;">
                    <div>Min <span style="color:#e2e8f0;font-weight:600;">{_format_sparkline_stat(vmin, unit)}</span></div>
                    <div>Avg <span style="color:#e2e8f0;font-weight:600;">{_format_sparkline_stat(vavg, unit)}</span></div>
                    <div>Max <span style="color:#e2e8f0;font-weight:600;">{_format_sparkline_stat(vmax, unit)}</span></div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with _with_chart_theme():
        fig, ax = plt.subplots(figsize=(4.8, 1.9), dpi=130)
        x = range(len(values))
        baseline = vmin - max((vmax - vmin) * 0.08, 0.25)
        ax.fill_between(x, values, baseline, color=color, alpha=0.22)
        ax.plot(x, values, color=color, linewidth=2.2)
        ax.grid(True, axis="y", alpha=0.35)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis="both", labelsize=8, length=0, pad=2)
        ax.set_xticks([])
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.spines["left"].set_alpha(0.35)
        ax.spines["bottom"].set_alpha(0.35)
        ax.margins(x=0.02, y=0.12)
        fig.subplots_adjust(left=0.1, right=0.98, top=0.92, bottom=0.12)
        st.pyplot(fig, use_container_width=True, clear_figure=True)


def render_trend_sparklines(history_df: pd.DataFrame, max_points: int = 500) -> None:
    chart_df = history_df.tail(max_points).reset_index(drop=True)
    if chart_df.empty:
        st.info("No trend data yet.")
        return

    st.markdown(
        """
        <div style="margin:4px 0 12px 0;padding:10px 14px;border-radius:12px;
        background:rgba(56,189,248,0.08);border:1px solid rgba(56,189,248,0.18);color:#bae6fd;font-size:13px;">
        Live sensor trends with min / avg / max for the current session window.
        </div>
        """,
        unsafe_allow_html=True,
    )

    row_one = st.columns(3, gap="medium")
    for col, (column, label, unit, color) in zip(row_one, TREND_SERIES[:3]):
        with col:
            _render_sparkline_card(chart_df, column, label, unit, color)

    row_two = st.columns(2, gap="medium")
    for col, (column, label, unit, color) in zip(row_two, TREND_SERIES[3:]):
        with col:
            _render_sparkline_card(chart_df, column, label, unit, color)


def _build_trend_chart_png(history_df: pd.DataFrame, max_points: int = 500) -> bytes:
    chart_df = history_df.tail(max_points).reset_index(drop=True)
    x_values, x_label, use_datetime = _trend_x_axis(chart_df)

    with _with_chart_theme():
        fig, axes = plt.subplots(
            len(TREND_SERIES),
            1,
            figsize=(12, 11.5),
            sharex=True,
            constrained_layout=False,
        )
        if len(TREND_SERIES) == 1:
            axes = [axes]

        for ax, (column, label, unit, color) in zip(axes, TREND_SERIES):
            y_values = chart_df[column].to_numpy(dtype=float)
            ax.plot(x_values, y_values, color=color, linewidth=2.2)
            ax.set_title(f"{label} ({unit})", loc="left", fontsize=11, fontweight="bold", color=color, pad=10)
            ax.set_ylabel("")
            ax.tick_params(axis="both", labelsize=9, pad=4)
            ax.grid(True, alpha=0.3, axis="y")
            ax.margins(x=0.02)
            if len(y_values) > 0:
                y_min = float(y_values.min())
                y_max = float(y_values.max())
                y_pad = max((y_max - y_min) * 0.14, 0.5)
                ax.set_ylim(y_min - y_pad, y_max + y_pad)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))

        if use_datetime:
            locator = mdates.AutoDateLocator(minticks=4, maxticks=7)
            axes[-1].xaxis.set_major_locator(locator)
            axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
            for tick_label in axes[-1].get_xticklabels():
                tick_label.set_rotation(30)
                tick_label.set_horizontalalignment("right")
                tick_label.set_fontsize(9)

        axes[-1].set_xlabel(x_label, fontsize=10, fontweight="bold", labelpad=10)
        fig.suptitle("Historical Trend", fontsize=15, fontweight="bold", y=0.995)
        fig.subplots_adjust(hspace=0.52, top=0.95, bottom=0.1, left=0.08, right=0.98)

        buffer = BytesIO()
        fig.savefig(buffer, format="png", dpi=180, pad_inches=0.25, facecolor=fig.get_facecolor())
        plt.close(fig)
        buffer.seek(0)
        return buffer.getvalue()


def render_trend_chart(history_df: pd.DataFrame, max_points: int = 500) -> bytes:
    chart_png = _build_trend_chart_png(history_df, max_points=max_points)
    st.image(chart_png, use_container_width=True)
    return chart_png


def render_trend_view(history_df: pd.DataFrame) -> bytes:
    render_trend_sparklines(history_df)
    with st.expander("Detailed timeline chart", expanded=False):
        render_trend_chart(history_df)
    return _build_trend_chart_png(history_df)


def render_dashboard(
    history_df: pd.DataFrame,
    full_history_df: pd.DataFrame,
    export_slug: str,
    tab: str,
    show_sim_timer: bool = False,
    empty_message: str = "No samples yet. Click 'Get Next Sample' or press Run.",
) -> None:
    if history_df.empty:
        st.info(empty_message)
        return

    latest = history_df.iloc[-1]
    fault_count = int((full_history_df.get("combined_state", pd.Series(dtype=str)) == "fault").sum()) if not full_history_df.empty else 0

    sim_elapsed = float(st.session_state.sim_engine.env.now) if show_sim_timer and st.session_state.sim_engine is not None else 0.0
    sim_remaining = float(st.session_state.sim_duration_hours) * 3600 - sim_elapsed if show_sim_timer else 0.0
    warning_alarms, danger_alarms = build_threshold_alarms(
        {k: float(latest[k]) for k in FEATURE_COLUMNS}
    )
    latest_alarms = build_active_alarms(
        {k: float(latest[k]) for k in FEATURE_COLUMNS},
        {
            "predicted_label": latest["predicted_label"],
            "system_state": latest["system_state"],
            "confidence": latest["confidence"],
        },
    )
    rule_status = str(latest.get("rule_status", "Normal")).upper()
    rule_fault_type = str(latest.get("rule_fault_type", "None"))
    ai_state = str(latest["system_state"]).upper()
    combined_state_raw = str(latest.get("combined_state", "normal")).lower()
    combined_state = combined_state_raw.upper()

    st.subheader("Alarm status")
    if combined_state == "FAULT":
        parts = [
            f"System State: {combined_state}",
            f"AI: {ai_state}",
            f"Rule: {rule_status} ({rule_fault_type})",
        ]
        if latest_alarms:
            parts.append(" | ".join(latest_alarms))
        st.error(" | ".join(parts))
    elif combined_state == "WARNING":
        details = " | ".join([*warning_alarms]) if warning_alarms else "Threshold warning detected"
        st.warning(f"System State: {combined_state} | AI: {ai_state} | Rule: {rule_status} ({rule_fault_type}) | {details}")
    else:
        st.success(f"System State: {combined_state} | AI: {ai_state} | Rule: {rule_status} | NORMAL OPERATION")

    st.subheader("Live signal readings")
    render_signal_cards(latest, fault_count, sim_elapsed, sim_remaining)

    if pd.notna(latest["confidence"]):
        st.caption(f"Model confidence: {float(latest['confidence']) * 100:.2f}%")

    st.subheader("Trend view")
    chart_source = full_history_df if not full_history_df.empty else history_df
    chart_png = render_trend_view(chart_source)
    st.download_button(
        f"Download {export_slug} trend chart (PNG)",
        data=chart_png,
        file_name=f"mini_grid_{export_slug}_trend_chart.png",
        mime="image/png",
        key=f"download_{export_slug}_trend_png",
    )

    full_session_df = full_history_df if not full_history_df.empty else history_df
    export_ready_df = build_export_dataframe(full_session_df)
    st.download_button(
        f"Download {export_slug} session (CSV)",
        data=export_ready_df.to_csv(index=False).encode("utf-8"),
        file_name=f"mini_grid_{export_slug}_session_predictions.csv",
        mime="text/csv",
        key=f"download_{export_slug}_session_csv",
    )
    try:
        st.download_button(
            f"Download {export_slug} session (Excel)",
            data=_dataframe_to_excel_bytes(export_ready_df, sheet_name=export_slug.title()),
            file_name=f"mini_grid_{export_slug}_session_predictions.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"download_{export_slug}_session_xlsx",
        )
    except ImportError:
        st.caption("Install openpyxl for Excel export: pip install openpyxl")

    analysis_source = full_session_df if not full_session_df.empty else history_df
    render_analysis_section(analysis_source, export_slug)

    st.subheader("Recent predictions")
    preview_df = build_export_dataframe(analysis_source)
    st.dataframe(preview_df.tail(50), use_container_width=True, hide_index=True)


def _ingest_simulation_sample(
    model,
    sim_profile: str,
    sim_step_seconds: int,
    max_history: int,
    auto_refresh: bool,
    manual_sample: bool,
) -> None:
    if st.session_state.sim_started_at is None:
        st.session_state.sim_started_at = 0.0

    if st.session_state.sim_engine is not None:
        sim_elapsed_now = float(st.session_state.sim_engine.env.now)
        if sim_elapsed_now >= float(st.session_state.sim_duration_hours) * 3600:
            st.info("Simulation duration has completed. Increase the duration or click Clear History to start again.")
            st.session_state.simulation_active = False
            return

    sim_speed = int(st.session_state.sim_speed) if (st.session_state.simulation_active or auto_refresh) else 1

    sample = sample_from_simpy(
        sim_profile,
        sim_step_seconds,
        st.session_state.sim_initial_values,
        speed_multiplier=sim_speed,
    )
    normalized, result = predict_fault(
        model,
        sample,
        history=st.session_state.sim_notebook_history,
    )
    append_history(normalized, result, "Simulation", max_history)


def _ingest_hil_sample(
    model,
    hil_mode: str,
    hil_http_endpoint: str | None,
    com_port: str | None,
    baud_rate: int | None,
    max_history: int,
) -> None:
    if hil_mode == "HIL (HTTP)":
        sample = sample_from_hil_http(str(hil_http_endpoint))
    else:
        sample = sample_from_hil_serial(str(com_port), int(baud_rate))
    normalized, result = predict_fault(
        model,
        sample,
        history=st.session_state.hil_notebook_history,
    )
    append_history(normalized, result, hil_mode, max_history)


def main() -> None:
    st.set_page_config(page_title="Mini-grid Fault Detection (Simulation + HIL)", layout="wide")
    _init_state()

    st.title("AI Fault Detection in Mini-grid Systems")
    st.caption("Use the sidebar for simulation and HIL controls. Tabs show live results; Comparison builds documentation charts.")

    with st.sidebar:
        st.header("Global settings")
        model_path = st.text_input("Model path", DEFAULT_MODEL_PATH)
        max_history = st.slider("Max history rows", min_value=50, max_value=5000, value=300, step=50)
        reset_log = st.button("Reset downloaded records", use_container_width=True)

        if reset_log:
            st.session_state.persistent_history_df = _default_history_df()
            _save_persistent_history_df(st.session_state.persistent_history_df)

        st.divider()
        with st.expander("Simulation controls", expanded=False):
            sim_profile = st.selectbox("Simulation profile", ["Normal profile", "Random fault injection"], key="sim_profile")
            sim_step_seconds = st.slider("SimPy step size (seconds)", min_value=1, max_value=10, value=2, key="sim_step")
            sim_duration_hours = st.number_input(
                "Simulation duration (simulated hours)",
                min_value=0.01,
                max_value=24.0,
                value=float(st.session_state.sim_duration_hours),
                step=0.05,
                format="%.2f",
                key="sim_duration",
            )
            sim_speed = st.slider(
                "Simulation speed",
                min_value=1,
                max_value=360,
                value=int(st.session_state.sim_speed),
                step=1,
                key="sim_speed_slider",
            )
            st.session_state.sim_speed = int(sim_speed)
            st.session_state.sim_duration_hours = float(sim_duration_hours)
            approx_wall_seconds = (float(sim_duration_hours) * 3600) / max(sim_speed, 1)
            st.caption(
                f"At {sim_speed}x speed, {sim_duration_hours:.2f} simulated hour(s) "
                f"take roughly {_format_sim_duration(approx_wall_seconds)} of real time."
            )

            with st.expander("Initial values", expanded=False):
                panel_voltage = st.number_input("Panel voltage (V)", value=float(st.session_state.sim_initial_values["panel_voltage"]), step=0.1, format="%.2f", key="sim_pv")
                panel_current = st.number_input("Panel current (A)", value=float(st.session_state.sim_initial_values["panel_current"]), step=0.1, format="%.2f", key="sim_pc")
                battery_voltage = st.number_input("Battery voltage (V)", value=float(st.session_state.sim_initial_values["battery_voltage"]), step=0.1, format="%.2f", key="sim_bv")
                inverter_temp = st.number_input("Inverter temperature (C)", value=float(st.session_state.sim_initial_values["inverter_temp"]), step=0.5, format="%.2f", key="sim_temp")
                load_current = st.number_input("Load current (A)", value=float(st.session_state.sim_initial_values["load_current"]), step=0.1, format="%.2f", key="sim_lc")
                st.session_state.sim_initial_values = {
                    "panel_voltage": float(panel_voltage),
                    "panel_current": float(panel_current),
                    "battery_voltage": float(battery_voltage),
                    "inverter_temp": float(inverter_temp),
                    "load_current": float(load_current),
                }

            sim_auto_refresh = st.toggle("Auto refresh", value=False, key="sim_auto_refresh")
            sim_refresh_interval = st.slider("Refresh interval (seconds)", min_value=1, max_value=10, value=2, key="sim_refresh_interval")

            run_col, stop_col = st.columns(2)
            run_simulation = run_col.button("Run Simulation", use_container_width=True, key="run_sim")
            stop_simulation = stop_col.button("Stop Simulation", use_container_width=True, key="stop_sim")
            get_sample_sim = st.button("Get Next Sample", use_container_width=True, key="get_sample_sim")
            clear_sim = st.button("Clear Simulation History", use_container_width=True, key="clear_sim")

            st.divider()
            render_tab_downloads("simulation", "simulation", st.session_state.sim_full_history_df)

        with st.expander("HIL controls", expanded=False):
            hil_mode = st.radio(
                "Connection type",
                ["HIL (Serial)", "HIL (HTTP)"],
                index=0 if st.session_state.hil_connection_mode == "HIL (Serial)" else 1,
                key="hil_mode_radio",
            )
            st.session_state.hil_connection_mode = hil_mode

            if hil_mode == "HIL (Serial)":
                com_port = st.text_input("COM port", "COM3", key="hil_com_port")
                baud_rate = st.number_input("Baud rate", min_value=9600, max_value=921600, value=9600, step=100, key="hil_baud")
                hil_http_endpoint = None
                st.caption("Connect Arduino directly. CSV format: panel_V,panel_I,battery_V,temp_C,load_I")
            else:
                hil_http_endpoint = st.text_input("HIL endpoint", "http://127.0.0.1:5001/hil/latest", key="hil_http_endpoint")
                com_port = "COM3"
                baud_rate = 9600
                st.caption(
                    "Terminal 1: py simulation/hil_receiver.py\n\n"
                    "Terminal 2: py simulation/arduino_serial_bridge.py --port COM3"
                )

            hil_auto_refresh = st.toggle("Auto refresh", value=False, key="hil_auto_refresh")
            hil_refresh_interval = st.slider("Refresh interval (seconds)", min_value=1, max_value=10, value=2, key="hil_refresh_interval")

            run_col, stop_col = st.columns(2)
            run_hil = run_col.button("Run HIL", use_container_width=True, key="run_hil")
            stop_hil = stop_col.button("Stop HIL", use_container_width=True, key="stop_hil")
            get_sample_hil = st.button("Get Next Sample", use_container_width=True, key="get_sample_hil")
            clear_hil = st.button("Clear HIL History", use_container_width=True, key="clear_hil")

            st.divider()
            render_tab_downloads("hil", "hil", st.session_state.hil_full_history_df)

    model = get_model(model_path)
    tab_sim, tab_hil, tab_compare = st.tabs(["Simulation", "HIL", "Comparison"])

    with tab_sim:
        if run_simulation:
            st.session_state.simulation_active = True
            st.session_state.hil_active = False
            close_hil_serial()
            if st.session_state.sim_engine is None:
                st.session_state.sim_engine_profile = None
        if stop_simulation:
            st.session_state.simulation_active = False
        if clear_sim:
            _clear_sim_state()

        should_ingest_sim = get_sample_sim or sim_auto_refresh or st.session_state.simulation_active
        if should_ingest_sim:
            try:
                _ingest_simulation_sample(
                    model,
                    sim_profile,
                    sim_step_seconds,
                    max_history,
                    sim_auto_refresh,
                    manual_sample=get_sample_sim and not st.session_state.simulation_active,
                )
            except Exception as exc:
                st.error(f"Simulation ingest failed: {exc}")

        if st.session_state.simulation_active:
            st.success("Simulation running")
        render_dashboard(
            st.session_state.sim_history_df,
            st.session_state.sim_full_history_df,
            export_slug="simulation",
            tab="simulation",
            show_sim_timer=True,
            empty_message="No simulation samples yet. Use the sidebar to run simulation or get the next sample.",
        )

        if sim_auto_refresh or st.session_state.simulation_active:
            time.sleep(sim_refresh_interval)
            st.rerun()

    with tab_hil:
        if run_hil:
            st.session_state.hil_active = True
            st.session_state.simulation_active = False
        if stop_hil:
            st.session_state.hil_active = False
            close_hil_serial()
        if clear_hil:
            _clear_hil_state()

        should_ingest_hil = get_sample_hil or hil_auto_refresh or st.session_state.hil_active
        if should_ingest_hil:
            try:
                _ingest_hil_sample(
                    model,
                    hil_mode,
                    hil_http_endpoint,
                    com_port,
                    baud_rate,
                    max_history,
                )
            except Exception as exc:
                st.error(f"HIL ingest failed: {exc}")

        if st.session_state.hil_active:
            st.success(f"HIL running ({hil_mode})")
        render_dashboard(
            st.session_state.hil_history_df,
            st.session_state.hil_full_history_df,
            export_slug="hil",
            tab="hil",
            show_sim_timer=False,
            empty_message="No HIL samples yet. Use the sidebar HIL controls to connect and run.",
        )

        if hil_auto_refresh or st.session_state.hil_active:
            time.sleep(hil_refresh_interval)
            st.rerun()

    with tab_compare:
        render_comparison_tab()


if __name__ == "__main__":
    main()
