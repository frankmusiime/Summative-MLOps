from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest
import tensorflow as tf

import src.training.retrain as retrain_module
from src.config import CLASS_NAMES_PATH, FEATURE_SHAPE, SAMPLE_RATE, SAMPLES_PER_TRACK
from src.training.retrain import (
    DatasetValidationError,
    validate_and_extract_dataset,
)


def class_names() -> list[str]:
    import json

    mapping = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    return [mapping[str(index)] for index in range(10)]


def class_folder_zip() -> bytes:
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        for label in class_names():
            for index in range(5):
                archive.writestr(f"dataset/{label}/sample_{index}.wav", b"fake wav")
    return buffer.getvalue()


def test_class_folder_zip_is_validated_and_extracted():
    temporary_dir, samples = validate_and_extract_dataset(class_folder_zip())
    try:
        assert len(samples) == 50
        assert {label for _, label, _ in samples} == set(class_names())
        assert all(path.is_file() for path, _, _ in samples)
        assert len({group for _, _, group in samples}) == 50
    finally:
        temporary_dir.cleanup()


def test_zip_path_traversal_is_rejected():
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("../outside.wav", b"not safe")

    with pytest.raises(DatasetValidationError, match="unsafe file path"):
        validate_and_extract_dataset(buffer.getvalue())


def test_incomplete_class_dataset_is_rejected():
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for index in range(5):
            archive.writestr(f"dataset/{class_names()[0]}/{index}.wav", b"data")

    with pytest.raises(DatasetValidationError, match="At least five"):
        validate_and_extract_dataset(buffer.getvalue())


def test_lower_scoring_candidate_does_not_replace_current_model(monkeypatch):
    class ModelManagerStub:
        def __init__(self):
            self.promoted = False
            self.production_model = object()

        def get_class_names(self):
            return class_names()

        def get_model(self):
            return self.production_model

        def promote(self, candidate_path, candidate_model):
            assert candidate_path.is_file()
            assert candidate_model is not None
            self.promoted = True

        def info(self):
            return {"model_version": "existing"}

    metrics = iter(
        [
            {"macro_f1": 0.70, "accuracy": 0.70},
            {"macro_f1": 0.69, "accuracy": 0.69},
        ]
    )
    def fake_preprocess(path):
        assert path.is_file()
        return (
            np.zeros((2, SAMPLES_PER_TRACK), dtype=np.float32),
            SAMPLE_RATE,
        )

    def fake_extract(audio, sample_rate):
        assert audio.shape == (2, SAMPLES_PER_TRACK)
        assert sample_rate == SAMPLE_RATE
        return np.zeros(FEATURE_SHAPE, dtype=np.float32)

    def fake_evaluate(model, features, labels):
        assert len(features) == len(labels)
        assert len(labels) > 0
        return next(metrics)

    def fake_train(features, labels, validation_data, **kwargs):
        assert len(features) == len(labels)
        assert len(validation_data[0]) == len(validation_data[1])
        assert kwargs["epochs"] > 0
        assert kwargs["pretrained_model"] is manager.production_model
        return object(), None

    monkeypatch.setattr(retrain_module, "preprocess_audio", fake_preprocess)
    monkeypatch.setattr(retrain_module, "extract_log_mel", fake_extract)
    monkeypatch.setattr(retrain_module, "evaluate_model", fake_evaluate)
    monkeypatch.setattr(retrain_module, "train_model", fake_train)

    manager = ModelManagerStub()
    result = retrain_module.retrain_from_zip(class_folder_zip(), manager)

    assert result["promoted"] is False
    assert result["model_version"] == "existing"
    assert manager.promoted is False


@pytest.mark.parametrize("candidate_f1", [0.70, 0.75])
def test_equal_or_better_candidate_is_promoted(monkeypatch, candidate_f1):
    class Candidate:
        def save(self, path):
            path.write_bytes(b"validated candidate")

    class ModelManagerStub:
        def __init__(self):
            self.production_model = object()
            self.promoted = False

        def get_class_names(self):
            return class_names()

        def get_model(self):
            return self.production_model

        def promote(self, candidate_path, candidate_model):
            assert candidate_path.is_file()
            assert isinstance(candidate_model, Candidate)
            self.promoted = True

        def info(self):
            return {"model_version": "existing"}

    manager = ModelManagerStub()
    metrics = iter(
        [
            {"macro_f1": 0.70, "accuracy": 0.70},
            {"macro_f1": candidate_f1, "accuracy": candidate_f1},
        ]
    )
    monkeypatch.setattr(
        retrain_module,
        "preprocess_audio",
        lambda path: (
            np.zeros((2, SAMPLES_PER_TRACK), dtype=np.float32),
            SAMPLE_RATE,
        ),
    )
    monkeypatch.setattr(
        retrain_module,
        "extract_log_mel",
        lambda audio, sample_rate: np.zeros(FEATURE_SHAPE, dtype=np.float32),
    )
    monkeypatch.setattr(retrain_module, "evaluate_model", lambda *args: next(metrics))

    def fake_train(features, labels, validation_data, **kwargs):
        assert kwargs["pretrained_model"] is manager.production_model
        return Candidate(), None

    monkeypatch.setattr(retrain_module, "train_model", fake_train)
    monkeypatch.setattr(
        retrain_module.tf.keras.models,
        "load_model",
        lambda candidate_path: Candidate(),
    )

    result = retrain_module.retrain_from_zip(class_folder_zip(), manager)

    assert result["promoted"] is True
    assert result["candidate_macro_f1"] == candidate_f1
    assert manager.promoted is True
