"""
PropVal Analytics — Slim Frontend Card (Streamlit)
==================================================
Single-page front-facing card for manual testing of the FastAPI service.

This module talks to FastAPI strictly over HTTP (API_BASE_URL) and never
imports joblib or loads model files.

Run:
    streamlit run frontend/app.py --server.port 8501
"""

from __future__ import annotations

import os
from typing import Any, Dict, Tuple

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = float(os.getenv("API_TIMEOUT_SECONDS", "30"))

FEATURE_DEFAULTS: Dict[str, Dict[str, float]] = {
    "MedInc": {"value": 8.3252, "min": 0.01, "max": 25.0, "step": 0.1},
    "HouseAge": {"value": 41.0, "min": 0.0, "max": 100.0, "step": 1.0},
    "AveRooms": {"value": 6.9841, "min": 0.01, "max": 200.0, "step": 0.1},
    "AveBedrms": {"value": 1.0238, "min": 0.01, "max": 50.0, "step": 0.1},
    "Population": {"value": 322.0, "min": 1.0, "max": 50000.0, "step": 10.0},
    "AveOccup": {"value": 2.5556, "min": 0.01, "max": 1500.0, "step": 0.1},
    "Latitude": {"value": 37.88, "min": 32.0, "max": 42.5, "step": 0.01},
    "Longitude": {"value": -122.23, "min": -125.0, "max": -114.0, "step": 0.01},
}


def call_api(
    method: str, path: str, payload: Dict[str, Any] | None = None
) -> Tuple[int, Any]:
    """Thin HTTP helper — returns (status_code, parsed_body_or_text)."""
    url = f"{API_BASE_URL}{path}"
    try:
        if method.upper() == "GET":
            response = requests.get(url, timeout=TIMEOUT)
        else:
            response = requests.post(url, json=payload, timeout=TIMEOUT)
    except requests.RequestException as exc:
        return 0, {"error": f"Could not reach FastAPI at {url}: {exc}"}
    try:
        return response.status_code, response.json()
    except ValueError:
        return response.status_code, {"error": response.text}


st.set_page_config(page_title="PropVal Analytics", page_icon="🏠", layout="centered")
st.title("🏠 PropVal Analytics — Housing Valuation")
st.caption(f"FastAPI backend: `{API_BASE_URL}` (HTTP only — no local model loading)")

# --------------------------------------------------------------------------- #
# Health banner
# --------------------------------------------------------------------------- #
health_code, health_body = call_api("GET", "/health")
if health_code == 200:
    st.success(
        f"Server healthy · model_loaded={health_body.get('model_loaded')} · "
        f"version **{health_body.get('model_version')}**"
    )
else:
    st.error(f"Health check failed (status {health_code}): {health_body}")

# --------------------------------------------------------------------------- #
# 1. Prediction form
# --------------------------------------------------------------------------- #
st.subheader("1 · Single property prediction")
with st.form("predict_form"):
    cols = st.columns(2)
    inputs: Dict[str, float] = {}
    for idx, (name, cfg) in enumerate(FEATURE_DEFAULTS.items()):
        with cols[idx % 2]:
            inputs[name] = st.number_input(
                name,
                value=float(cfg["value"]),
                step=float(cfg["step"]),
                format="%.4f",
                help=f"Realistic range: {cfg['min']} .. {cfg['max']}",
            )
    allow_invalid = st.checkbox(
        "Send value as-is (no client-side clamping) — use to demo HTTP 422",
        value=True,
    )
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    payload = {k: float(v) for k, v in inputs.items()}
    if not allow_invalid:
        for name, cfg in FEATURE_DEFAULTS.items():
            payload[name] = min(max(payload[name], cfg["min"]), cfg["max"])
    code, body = call_api("POST", "/predict", payload)
    if code == 200:
        st.metric(
            "Predicted median house value",
            f"${body['predicted_median_value'] * 100_000:,.0f}",
            help=f"Raw model output: {body['predicted_median_value']} (×$100k)",
        )
        c1, c2, c3 = st.columns(3)
        c1.write(f"**model_version**\n\n{body['model_version']}")
        c2.write(f"**latency_ms**\n\n{body['latency_ms']}")
        c3.write(f"**inference_source**\n\n{body['inference_source']}")
        st.json(body)
    elif code == 422:
        st.error("HTTP 422 — validation rejected by FastAPI (out-of-range / missing field)")
        st.json(body)
    else:
        st.error(f"Request failed with status {code}")
        st.json(body)

# --------------------------------------------------------------------------- #
# 2. Model & batch stats card
# --------------------------------------------------------------------------- #
st.subheader("2 · Model & batch stats card")
if st.button("Refresh model & stats"):
    st.session_state["refresh"] = True

info_code, info_body = call_api("GET", "/model/info")
stats_code, stats_body = call_api("GET", "/stats")

left, right = st.columns(2)
with left:
    st.markdown("**GET /model/info**")
    if info_code == 200:
        st.write(f"Version: `{info_body['model_version']}`")
        st.write(f"Family: `{info_body['model_family']}`")
        st.write(
            f"RMSE: `{info_body.get('rmse')}` · MAE: `{info_body.get('mae')}` · "
            f"R²: `{info_body.get('r2')}`"
        )
        st.write(f"Promoted at: `{info_body.get('promoted_at')}`")
        with st.expander("Raw /model/info"):
            st.json(info_body)
    else:
        st.error(f"status {info_code}")
        st.json(info_body)

with right:
    st.markdown("**GET /stats**")
    if stats_code == 200:
        serving = stats_body.get("serving", {})
        st.write(f"Predictions served: `{serving.get('total_predictions_served')}`")
        st.write(f"Mean latency (ms): `{serving.get('mean_latency_ms')}`")
        batch = stats_body.get("batch_scoring")
        if batch:
            st.write(
                f"Airflow batch: `{batch.get('record_count')}` records · "
                f"mean `{batch.get('mean_prediction')}` · "
                f"extremes `{batch.get('extreme_prediction_count')}`"
            )
            st.write(f"Generated at: `{batch.get('generated_at')}`")
        else:
            st.info("No artifacts/batch_stats.json yet — run DAG 2 (batch_scoring_pipeline).")
        with st.expander("Raw /stats"):
            st.json(stats_body)
    else:
        st.error(f"status {stats_code}")
        st.json(stats_body)

# --------------------------------------------------------------------------- #
# 3. Reload champion model
# --------------------------------------------------------------------------- #
st.subheader("3 · Reload champion model")
st.caption("Calls POST /model/reload — hot-swaps the in-memory model without restarting Uvicorn.")
if st.button("Reload Champion Model"):
    code, body = call_api("POST", "/model/reload")
    if code == 200:
        st.success(
            f"Reloaded: `{body['previous_model_version']}` → "
            f"`{body['new_model_version']}` at {body['reloaded_at']}"
        )
        st.json(body)
    else:
        st.error(f"Reload failed with status {code}")
        st.json(body)
