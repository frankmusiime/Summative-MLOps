import os

import pandas as pd
import requests
import streamlit as st

from src.config import API_BASE_URL


st.set_page_config(page_title="UrbanSound8K MLOps", layout="wide")

api_url = st.sidebar.text_input(
    "FastAPI URL",
    value=os.getenv("API_BASE_URL", API_BASE_URL),
).rstrip("/")


def get_json(path: str, timeout: int = 10):
    response = requests.get(f"{api_url}{path}", timeout=timeout)
    response.raise_for_status()
    return response.json()


def post_files(path: str, files, timeout: int = 120):
    response = requests.post(f"{api_url}{path}", files=files, timeout=timeout)
    response.raise_for_status()
    return response.json()


st.title("UrbanSound8K - Environmental Sound Classification")
st.caption("Stereo-preserving log-Mel inference using the exported CNN.")

try:
    health = get_json("/health")
    model_info = get_json("/model/info") if health["model_available"] else {}
except requests.RequestException as exc:
    health, model_info = None, {}
    st.error(f"Cannot reach the API at {api_url}: {exc}")

dashboard, predict_tab, batch_tab, retrain_tab, monitoring_tab = st.tabs(
    ["Dashboard", "Predict audio", "Batch prediction", "Retrain model", "Monitoring"]
)

with dashboard:
    if health:
        api_status, model_status = st.columns(2)
        api_status.metric("API", "Available" if health["api_available"] else "Unavailable")
        model_status.metric(
            "Model",
            "Available" if health["model_available"] else "Unavailable",
        )
        try:
            summary = get_json("/monitoring/summary")
            counters = st.columns(3)
            counters[0].metric("Predictions", summary["predictions"])
            counters[1].metric("Retraining operations", summary["retraining_operations"])
            counters[2].metric("Errors", summary["errors"])
        except requests.RequestException as exc:
            st.warning(f"Monitoring summary is unavailable: {exc}")
        if model_info:
            st.subheader("Loaded model")
            st.json(model_info)
        st.subheader("Recent activity")
        try:
            activity = get_json("/monitoring/events?limit=10")
            if activity["events"]:
                st.dataframe(pd.DataFrame(activity["events"]), use_container_width=True)
            else:
                st.info("No activity recorded yet.")
        except requests.RequestException as exc:
            st.warning(f"Recent activity is unavailable: {exc}")

with predict_tab:
    uploaded_audio = st.file_uploader(
        "Upload a WAV recording",
        type=["wav"],
        key="single_audio",
    )
    if uploaded_audio:
        st.audio(uploaded_audio.getvalue(), format="audio/wav")
        if st.button("Classify recording", type="primary"):
            try:
                result = post_files(
                    "/predict",
                    {"file": (uploaded_audio.name, uploaded_audio.getvalue(), "audio/wav")},
                )
                st.success(f"Prediction: **{result['predicted_class']}**")
                st.metric("Confidence", f"{result['confidence']:.1%}")
                st.caption(f"Processing time: {result['processing_time_ms']:.1f} ms")
                chart = pd.DataFrame(result["class_probabilities"]).set_index("class_name")
                st.bar_chart(chart["probability"])
            except requests.HTTPError as exc:
                st.error(f"Prediction failed: {exc.response.text}")
            except requests.RequestException as exc:
                st.error(f"Prediction request failed: {exc}")

with batch_tab:
    batch_audio = st.file_uploader(
        "Upload WAV recordings",
        type=["wav"],
        accept_multiple_files=True,
        key="batch_audio",
    )
    if batch_audio and st.button("Classify batch"):
        files = [
            ("files", (audio.name, audio.getvalue(), "audio/wav"))
            for audio in batch_audio
        ]
        try:
            response = post_files("/predict/batch", files)
            rows = []
            for audio, item in zip(batch_audio, response["results"]):
                prediction = item.get("prediction")
                rows.append(
                    {
                        "file": audio.name,
                        "predicted_class": prediction["predicted_class"] if prediction else None,
                        "confidence": prediction["confidence"] if prediction else None,
                        "error": item.get("error"),
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        except requests.HTTPError as exc:
            st.error(f"Batch request failed: {exc.response.text}")
        except requests.RequestException as exc:
            st.error(f"Batch request failed: {exc}")

with retrain_tab:
    st.info(
        "Upload a ZIP containing UrbanSound8K metadata and audio, or class-named "
        "folders of WAV files. Each of the ten classes needs at least five recordings. "
        "Promotion requires candidate validation macro-F1 to meet or exceed the current model."
    )
    dataset_zip = st.file_uploader("Labelled dataset ZIP", type=["zip"], key="retrain_zip")
    if dataset_zip and st.button("Start retraining", type="primary"):
        with st.spinner("Training and validating a candidate model…"):
            try:
                result = post_files(
                    "/retrain",
                    {"dataset": (dataset_zip.name, dataset_zip.getvalue(), "application/zip")},
                    timeout=3600,
                )
                st.success(result["message"])
                st.json(result)
            except requests.HTTPError as exc:
                st.error(f"Retraining failed: {exc.response.text}")
            except requests.RequestException as exc:
                st.error(f"Retraining request failed: {exc}")

with monitoring_tab:
    st.subheader("Recent API activity")
    if st.button("Refresh activity"):
        st.rerun()
    try:
        activity = get_json("/monitoring/events?limit=100")
        if activity["events"]:
            st.dataframe(pd.DataFrame(activity["events"]), use_container_width=True)
        else:
            st.info("No events recorded yet.")
    except requests.RequestException as exc:
        st.warning(f"Activity is unavailable: {exc}")
    st.subheader("Application logs")
    try:
        log_lines = get_json("/logs/recent?limit=100")["lines"]
        st.code("".join(log_lines) if log_lines else "No log entries yet.")
    except requests.RequestException as exc:
        st.warning(f"Logs are unavailable: {exc}")
