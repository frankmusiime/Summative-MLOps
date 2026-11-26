from io import BytesIO

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from api.main import app, prediction_service
from src.config import CLASS_NAMES_PATH, SAMPLE_RATE


client = TestClient(app)


def make_wav() -> bytes:
    audio = np.zeros(SAMPLE_RATE, dtype=np.float32)
    buffer = BytesIO()
    sf.write(buffer, audio, SAMPLE_RATE, format="WAV", subtype="FLOAT")
    return buffer.getvalue()


def test_health_and_model_info_report_saved_model():
    health = client.get("/health")
    info = client.get("/model/info")

    assert health.status_code == 200
    assert health.json()["model_available"] is True
    assert info.status_code == 200
    assert info.json()["input_shape"] == [128, 173, 2]
    assert info.json()["output_shape"] == [10]
    assert info.json()["num_classes"] == 10


def test_prediction_endpoint_uses_saved_model_and_returns_probabilities():
    response = client.post(
        "/predict",
        files={"file": ("sample.wav", make_wav(), "audio/wav")},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["predicted_class"] in {
        "air_conditioner",
        "car_horn",
        "children_playing",
        "dog_bark",
        "drilling",
        "engine_idling",
        "gun_shot",
        "jackhammer",
        "siren",
        "street_music",
    }
    assert 0.0 <= result["confidence"] <= 1.0
    assert len(result["class_probabilities"]) == 10
    assert abs(sum(item["probability"] for item in result["class_probabilities"]) - 1) < 1e-4
    assert result["processing_time_ms"] >= 0


def test_batch_endpoint_returns_item_errors_without_failing_whole_batch(monkeypatch):
    class_names = {
        str(index): f"class_{index}" for index in range(10)
    }
    assert CLASS_NAMES_PATH.is_file()

    def fake_predict(source):
        assert source.read(4) == b"RIFF"
        source.seek(0)
        return {
            "predicted_class": "air_conditioner",
            "confidence": 0.9,
            "class_probabilities": [
                {"class_name": name, "probability": 0.1}
                for name in class_names.values()
            ],
            "processing_time_ms": 1.0,
        }

    monkeypatch.setattr(prediction_service, "predict", fake_predict)
    response = client.post(
        "/predict/batch",
        files=[
            ("files", ("ok.wav", make_wav(), "audio/wav")),
            ("files", ("wrong.mp3", b"nope", "audio/mpeg")),
        ],
    )

    assert response.status_code == 200
    items = response.json()["results"]
    assert items[0]["prediction"]["predicted_class"] == "air_conditioner"
    assert items[1]["prediction"] is None
    assert "Only WAV" in items[1]["error"]


def test_monitoring_endpoints_report_prediction_activity():
    summary = client.get("/monitoring/summary")
    events = client.get("/monitoring/events?limit=5")

    assert summary.status_code == 200
    assert summary.json()["predictions"] >= 1
    assert events.status_code == 200
    assert isinstance(events.json()["events"], list)
