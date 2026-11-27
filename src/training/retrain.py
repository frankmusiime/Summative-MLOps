from __future__ import annotations

import csv
import hashlib
import logging
import stat
import tempfile
import uuid
import zipfile
from collections import Counter, defaultdict
from io import BytesIO, StringIO
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedGroupKFold

from src.config import (
    CLASS_NAMES_PATH,
    LOG_DIR,
    MAX_RETRAIN_EXTRACTED_BYTES,
    MAX_RETRAIN_FILES,
    MAX_RETRAIN_RECORDINGS,
    MAX_RETRAIN_UPLOAD_BYTES,
    MODEL_DIR,
    NUM_CLASSES,
    RETRAIN_EPOCHS,
)
from src.features.feature_extractor import extract_log_mel
from src.model.model_manager import ModelManager
from src.monitoring import record_event
from src.preprocessing.audio_processor import preprocess_audio
from src.training.evaluate import evaluate_model
from src.training.train import train_model

logger = logging.getLogger(__name__)


class DatasetValidationError(ValueError):
    pass


def _read_class_names() -> list[str]:
    import json

    try:
        mapping = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
        return [mapping[str(index)] for index in range(NUM_CLASSES)]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise RuntimeError("The configured class mapping could not be loaded.") from exc


def _safe_zip_members(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    members = archive.infolist()
    files = [member for member in members if not member.is_dir()]
    if len(files) > MAX_RETRAIN_FILES:
        raise DatasetValidationError(
            f"ZIP contains too many files (maximum {MAX_RETRAIN_FILES})."
        )
    extracted_bytes = 0
    for member in files:
        posix_path = PurePosixPath(member.filename)
        windows_path = PureWindowsPath(member.filename)
        if (
            posix_path.is_absolute()
            or windows_path.is_absolute()
            or windows_path.drive
            or ".." in posix_path.parts
            or ".." in windows_path.parts
        ):
            raise DatasetValidationError("ZIP contains an unsafe file path.")
        file_type = (member.external_attr >> 16) & 0o170000
        if file_type == stat.S_IFLNK:
            raise DatasetValidationError("ZIP symbolic links are not supported.")
        extracted_bytes += member.file_size
        if extracted_bytes > MAX_RETRAIN_EXTRACTED_BYTES:
            raise DatasetValidationError("ZIP expands beyond the configured size limit.")
    return files


def _metadata_labels(
    archive: zipfile.ZipFile,
    files: list[zipfile.ZipInfo],
    class_names: list[str],
) -> list[tuple[zipfile.ZipInfo, str, str]]:
    csv_members = [
        member
        for member in files
        if member.filename.lower().endswith(".csv")
        and PurePosixPath(member.filename).name.lower()
        in {"urbansound8k.csv", "metadata.csv"}
    ]
    if not csv_members:
        return []
    if len(csv_members) > 1:
        raise DatasetValidationError("ZIP must contain only one supported metadata CSV.")

    try:
        with archive.open(csv_members[0]) as file:
            text = file.read(10 * 1024 * 1024 + 1).decode("utf-8-sig")
    except (KeyError, RuntimeError, zipfile.BadZipFile, UnicodeDecodeError) as exc:
        raise DatasetValidationError("Unable to read metadata CSV.") from exc
    if len(text) > 10 * 1024 * 1024:
        raise DatasetValidationError("Metadata CSV exceeds 10 MiB.")
    rows = csv.DictReader(StringIO(text))
    if not rows.fieldnames or "slice_file_name" not in rows.fieldnames:
        raise DatasetValidationError("Metadata CSV requires a slice_file_name column.")
    if not ({"class", "class_name", "classID"} & set(rows.fieldnames)):
        raise DatasetValidationError("Metadata CSV requires class, class_name, or classID.")

    files_by_name: dict[str, list[zipfile.ZipInfo]] = defaultdict(list)
    for member in files:
        if member.filename.lower().endswith(".wav"):
            files_by_name[PurePosixPath(member.filename).name.lower()].append(member)

    labelled: list[tuple[zipfile.ZipInfo, str, str]] = []
    for row in rows:
        filename = (row.get("slice_file_name") or "").strip()
        label = (row.get("class") or row.get("class_name") or "").strip()
        if not label and row.get("classID", "").strip():
            try:
                class_id = int(row["classID"])
            except (ValueError, IndexError):
                raise DatasetValidationError("Metadata contains an invalid classID.")
            if not 0 <= class_id < len(class_names):
                raise DatasetValidationError("Metadata contains an invalid classID.")
            label = class_names[class_id]
        if label not in class_names:
            raise DatasetValidationError(f"Unknown class label in metadata: {label!r}")
        candidates = files_by_name.get(PurePosixPath(filename).name.lower(), [])
        fold = (row.get("fold") or "").strip()
        if fold:
            fold_name = f"fold{fold}".lower()
            matching_fold = [
                candidate
                for candidate in candidates
                if fold_name in {part.lower() for part in PurePosixPath(candidate.filename).parts}
            ]
            if matching_fold:
                candidates = matching_fold
        if len(candidates) != 1:
            raise DatasetValidationError(
                f"Metadata audio reference is missing or ambiguous: {filename!r}"
            )
        group = (row.get("fsID") or "").strip() or filename
        labelled.append((candidates[0], label, group))
    return labelled


def _directory_labels(
    files: list[zipfile.ZipInfo],
    class_names: list[str],
) -> list[tuple[zipfile.ZipInfo, str, str]]:
    labelled: list[tuple[zipfile.ZipInfo, str, str]] = []
    for member in files:
        path = PurePosixPath(member.filename)
        if path.suffix.lower() != ".wav":
            continue
        matching = [part for part in path.parts[:-1] if part in class_names]
        if matching:
            labelled.append((member, matching[-1], member.filename))
    return labelled


def validate_and_extract_dataset(
    zip_bytes: bytes,
) -> tuple[tempfile.TemporaryDirectory[str], list[tuple[Path, str, str]]]:
    """Validate UrbanSound8K-style metadata or class-folder ZIPs, then extract WAVs."""
    if not zip_bytes:
        raise DatasetValidationError("Uploaded ZIP is empty.")
    if len(zip_bytes) > MAX_RETRAIN_UPLOAD_BYTES:
        raise DatasetValidationError("ZIP exceeds the configured upload-size limit.")
    class_names = _read_class_names()
    try:
        archive = zipfile.ZipFile(BytesIO(zip_bytes))
    except (zipfile.BadZipFile, OSError) as exc:
        raise DatasetValidationError("Upload is not a valid ZIP archive.") from exc

    with archive:
        files = _safe_zip_members(archive)
        labelled = _metadata_labels(archive, files, class_names)
        if not labelled:
            labelled = _directory_labels(files, class_names)
        if not labelled:
            raise DatasetValidationError(
                "ZIP must include UrbanSound8K metadata or WAVs under class-name folders."
            )
        if len(labelled) > MAX_RETRAIN_RECORDINGS:
            raise DatasetValidationError(
                f"Dataset contains too many recordings (maximum {MAX_RETRAIN_RECORDINGS})."
            )
        counts = Counter(label for _, label, _ in labelled)
        missing = [name for name in class_names if counts[name] < 5]
        if missing:
            raise DatasetValidationError(
                "At least five labelled WAVs per class are required; insufficient classes: "
                + ", ".join(missing)
            )
        if len(labelled) != len({member.filename for member, _, _ in labelled}):
            raise DatasetValidationError("Dataset metadata contains duplicate audio references.")

        LOG_DIR.mkdir(parents=True, exist_ok=True)
        temporary_dir = tempfile.TemporaryDirectory(
            prefix="urbansound-retrain-",
            dir=LOG_DIR,
        )
        root = Path(temporary_dir.name)
        samples: list[tuple[Path, str, str]] = []
        try:
            for index, (member, label, group) in enumerate(labelled):
                sample_path = root / label / f"sample_{index:05d}.wav"
                sample_path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, sample_path.open("wb") as target:
                    content = source.read(member.file_size + 1)
                    if len(content) != member.file_size:
                        raise DatasetValidationError(
                            f"Unexpected size for audio member {member.filename!r}."
                        )
                    target.write(content)
                samples.append((sample_path, label, group))
        except DatasetValidationError:
            temporary_dir.cleanup()
            raise
        except (OSError, zipfile.BadZipFile, RuntimeError) as exc:
            temporary_dir.cleanup()
            raise DatasetValidationError("Unable to extract labelled WAV recordings.") from exc
    return temporary_dir, samples


def retrain_from_zip(zip_bytes: bytes, model_manager: ModelManager) -> dict[str, Any]:
    """Train and validate a candidate; atomically promote only if macro-F1 does not regress."""
    temporary_dir: tempfile.TemporaryDirectory[str] | None = None
    candidate_path: Path | None = None
    try:
        temporary_dir, samples = validate_and_extract_dataset(zip_bytes)
        class_names = model_manager.get_class_names()
        class_to_id = {name: index for index, name in enumerate(class_names)}
        features_list: list[np.ndarray] = []
        labels: list[int] = []
        groups: list[str] = []
        for sample_path, label, group in samples:
            waveform, sample_rate = preprocess_audio(sample_path)
            features_list.append(extract_log_mel(waveform, sample_rate))
            labels.append(class_to_id[label])
            groups.append(group)
        X = np.stack(features_list).astype(np.float32, copy=False)
        y = np.asarray(labels, dtype=np.int64)
        all_classes = set(range(NUM_CLASSES))
        splits = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        candidates: list[tuple[float, np.ndarray, np.ndarray]] = []
        total_counts = np.bincount(y, minlength=NUM_CLASSES)
        for train_indices, validation_indices in splits.split(X, y, groups):
            train_classes = set(y[train_indices].tolist())
            validation_classes = set(y[validation_indices].tolist())
            if train_classes != all_classes or validation_classes != all_classes:
                continue
            validation_counts = np.bincount(
                y[validation_indices],
                minlength=NUM_CLASSES,
            )
            class_fraction_error = float(
                np.abs(validation_counts / total_counts - 0.2).mean()
            )
            size_error = abs(len(validation_indices) / len(y) - 0.2)
            candidates.append(
                (class_fraction_error + size_error, train_indices, validation_indices)
            )
        if not candidates:
            raise DatasetValidationError(
                "Could not make a source-disjoint train/validation split with all classes."
            )
        _, train_indices, validation_indices = min(candidates, key=lambda item: item[0])
        X_train, X_validation = X[train_indices], X[validation_indices]
        y_train, y_validation = y[train_indices], y[validation_indices]

        baseline_model = model_manager.get_model()
        baseline_metrics = evaluate_model(baseline_model, X_validation, y_validation)
        candidate, _ = train_model(
            X_train,
            y_train,
            (X_validation, y_validation),
            pretrained_model=baseline_model,
            epochs=RETRAIN_EPOCHS,
        )
        candidate_metrics = evaluate_model(candidate, X_validation, y_validation)
        baseline_macro_f1 = baseline_metrics["macro_f1"]
        candidate_macro_f1 = candidate_metrics["macro_f1"]
        baseline_accuracy = baseline_metrics["accuracy"]
        candidate_accuracy = candidate_metrics["accuracy"]

        promoted = candidate_macro_f1 >= baseline_macro_f1
        if promoted:
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            candidate_path = MODEL_DIR / f".candidate-{uuid.uuid4().hex}.keras"
            candidate.save(candidate_path)
            checked_candidate = tf.keras.models.load_model(candidate_path)
            model_version = hashlib.sha256(candidate_path.read_bytes()).hexdigest()[:12]
            model_manager.promote(candidate_path, checked_candidate)
            candidate_path = None
            logger.info(
                "Candidate promoted: baseline_macro_f1=%.4f candidate_macro_f1=%.4f",
                baseline_macro_f1,
                candidate_macro_f1,
            )
        else:
            logger.info(
                "Candidate rejected: baseline_macro_f1=%.4f candidate_macro_f1=%.4f",
                baseline_macro_f1,
                candidate_macro_f1,
            )
            model_version = model_manager.info()["model_version"]

        record_event(
            "model_promotion" if promoted else "candidate_rejected",
            success=True,
            details={
                "baseline_macro_f1": baseline_macro_f1,
                "candidate_macro_f1": candidate_macro_f1,
                "promoted": promoted,
            },
        )
        return {
            "status": "completed",
            "promoted": promoted,
            "baseline_macro_f1": baseline_macro_f1,
            "candidate_macro_f1": candidate_macro_f1,
            "baseline_accuracy": baseline_accuracy,
            "candidate_accuracy": candidate_accuracy,
            "model_version": model_version,
            "message": (
                "Candidate promoted: validation macro-F1 met or exceeded the current model."
                if promoted
                else "Candidate rejected: validation macro-F1 was below the current model."
            ),
        }
    finally:
        if candidate_path is not None and candidate_path.exists():
            candidate_path.unlink()
        if temporary_dir is not None:
            temporary_dir.cleanup()
