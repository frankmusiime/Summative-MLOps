from pathlib import Path

from locust import HttpUser, between, task


SAMPLE_AUDIO = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "samples"
    / "demo_samples"
    / "air_conditioner"
    / "100852-0-0-0.wav"
)


class PredictionUser(HttpUser):
    wait_time = between(0.2, 1.0)

    @task
    def predict_audio(self):
        if not SAMPLE_AUDIO.is_file():
            with self.client.get(
                "/health",
                catch_response=True,
                name="prediction sample missing",
            ) as response:
                response.failure(f"Sample audio not found: {SAMPLE_AUDIO}")
            return
        with SAMPLE_AUDIO.open("rb") as audio:
            response = self.client.post(
                "/predict",
                files={"file": (SAMPLE_AUDIO.name, audio, "audio/wav")},
                name="/predict",
            )
        if response.status_code != 200:
            response.failure(f"Prediction API returned {response.status_code}")
