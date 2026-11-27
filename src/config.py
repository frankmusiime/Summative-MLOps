import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLE_DIR = DATA_DIR / "samples"
LOG_DIR = BASE_DIR / "logs"

MODEL_PATH = MODEL_DIR / "urbansound8k_cnn.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
PREPROCESSING_CONFIG_PATH = MODEL_DIR / "preprocessing_config.json"
MONITORING_DB_PATH = LOG_DIR / "monitoring.sqlite3"

SAMPLE_RATE = 22050
DURATION_SECONDS = 4.0
SAMPLES_PER_TRACK = int(SAMPLE_RATE * DURATION_SECONDS)
CHANNELS = 2
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512
POWER = 2.0
FEATURE_SHAPE = (N_MELS, 173, CHANNELS)
NUM_CLASSES = 10
MODEL_NAME = "urbansound8k_cnn"
SUPPORTED_AUDIO_FORMATS = frozenset({".wav"})

MAX_AUDIO_UPLOAD_BYTES = int(os.getenv("MAX_AUDIO_UPLOAD_BYTES", 25 * 1024 * 1024))
MAX_BATCH_FILES = int(os.getenv("MAX_BATCH_FILES", 16))
MAX_RETRAIN_UPLOAD_BYTES = int(
    os.getenv("MAX_RETRAIN_UPLOAD_BYTES", 250 * 1024 * 1024)
)
MAX_RETRAIN_EXTRACTED_BYTES = int(
    os.getenv("MAX_RETRAIN_EXTRACTED_BYTES", 1024 * 1024 * 1024)
)
MAX_RETRAIN_FILES = int(os.getenv("MAX_RETRAIN_FILES", 10000))
MAX_RETRAIN_RECORDINGS = int(os.getenv("MAX_RETRAIN_RECORDINGS", 512))
RETRAIN_EPOCHS = int(os.getenv("RETRAIN_EPOCHS", 20))
BATCH_SIZE = 32
INITIAL_LEARNING_RATE = 1e-3
FINE_TUNING_LEARNING_RATE = 1e-5
L2_STRENGTH = 1e-4
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
CORS_ORIGINS = tuple(
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:8501,http://127.0.0.1:8501",
    ).split(",")
    if origin.strip()
)
