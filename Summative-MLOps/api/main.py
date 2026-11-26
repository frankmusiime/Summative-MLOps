import logging
from collections import deque
from io import BytesIO
from pathlib import Path
from time import perf_counter
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import Response

from api.schemas import (
    ActivityResponse,
    BatchPredictionItem,
    BatchPredictionResponse,
    PredictionResponse,
    RetrainingResponse,
)
from src.config import (
    LOG_DIR,
    CORS_ORIGINS,
    MAX_AUDIO_UPLOAD_BYTES,
    MAX_BATCH_FILES,
    MAX_RETRAIN_UPLOAD_BYTES,
    SUPPORTED_AUDIO_FORMATS,
)
from src.monitoring import get_recent_events, get_summary, record_event
from src.prediction.predictor import PredictionService

LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    filename=LOG_DIR / "app.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="UrbanSound8K Audio Classification API",
    version="1.0.0",
    description="Stereo-aligned log-Mel CNN inference and controlled model retraining.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(CORS_ORIGINS),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

prediction_service = PredictionService()


@app.middleware("http")
async def log_api_requests(request: Request, call_next) -> Response:
    started = perf_counter()
    response = await call_next(request)
    logger.info(
        "API request method=%s path=%s status=%s duration_ms=%.2f",
        request.method,
        request.url.path,
        response.status_code,
        (perf_counter() - started) * 1000.0,
    )
    return response


async def _read_upload(upload: UploadFile, limit: int, *, audio: bool) -> bytes:
    filename = upload.filename or ""
    if audio and Path(filename).suffix.lower() not in SUPPORTED_AUDIO_FORMATS:
        raise HTTPException(status_code=415, detail="Only WAV audio files are supported.")
    if not audio and Path(filename).suffix.lower() != ".zip":
        raise HTTPException(status_code=415, detail="Retraining upload must be a ZIP file.")
    content = await upload.read(limit + 1)
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > limit:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds the size limit.")
    return content


async def _predict_one(upload: UploadFile) -> dict[str, Any]:
    content = await _read_upload(upload, MAX_AUDIO_UPLOAD_BYTES, audio=True)
    return await run_in_threadpool(prediction_service.predict, BytesIO(content))


@app.get("/health")
def health() -> dict[str, Any]:
    try:
        prediction_service.model_manager.get_model()
        available = True
        detail = "ready"
    except (FileNotFoundError, OSError, RuntimeError) as exc:
        available = False
        detail = str(exc)
        logger.exception("Model health check failed")
    return {
        "status": "ok" if available else "degraded",
        "api_available": True,
        "model_available": available,
        "detail": detail,
    }


@app.get("/model/info")
def model_info() -> dict[str, Any]:
    try:
        return prediction_service.model_manager.info()
    except (FileNotFoundError, OSError, RuntimeError) as exc:
        logger.exception("Model information unavailable")
        raise HTTPException(status_code=503, detail="Model is unavailable.") from exc


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)) -> dict[str, Any]:
    started = perf_counter()
    try:
        result = await _predict_one(file)
        record_event(
            "prediction",
            success=True,
            predicted_class=result["predicted_class"],
            confidence=result["confidence"],
            duration_ms=result["processing_time_ms"],
        )
        logger.info("Prediction completed")
        return result
    except HTTPException as exc:
        record_event(
            "prediction_error",
            success=False,
            duration_ms=(perf_counter() - started) * 1000.0,
            details={"status_code": exc.status_code},
        )
        raise
    except ValueError as exc:
        record_event(
            "prediction_error",
            success=False,
            duration_ms=(perf_counter() - started) * 1000.0,
            details={"reason": type(exc).__name__},
        )
        logger.warning("Prediction rejected (%s)", type(exc).__name__)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (FileNotFoundError, OSError, RuntimeError) as exc:
        record_event(
            "prediction_error",
            success=False,
            duration_ms=(perf_counter() - started) * 1000.0,
            details={"reason": type(exc).__name__},
        )
        logger.exception("Prediction failed")
        raise HTTPException(status_code=503, detail="Prediction service failed.") from exc


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(
    files: list[UploadFile] = File(...),
) -> BatchPredictionResponse:
    if not files:
        raise HTTPException(status_code=400, detail="Provide at least one audio file.")
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(
            status_code=413,
            detail=f"Batch limit is {MAX_BATCH_FILES} files.",
        )
    results: list[BatchPredictionItem] = []
    for upload in files:
        try:
            result = await _predict_one(upload)
            results.append(BatchPredictionItem(prediction=result))
            record_event(
                "prediction",
                success=True,
                predicted_class=result["predicted_class"],
                confidence=result["confidence"],
                duration_ms=result["processing_time_ms"],
            )
        except HTTPException as exc:
            results.append(BatchPredictionItem(error=str(exc.detail)))
            record_event(
                "prediction_error",
                success=False,
                details={"status_code": exc.status_code},
            )
        except ValueError as exc:
            results.append(BatchPredictionItem(error=str(exc)))
            record_event(
                "prediction_error",
                success=False,
                details={"reason": type(exc).__name__},
            )
        except (FileNotFoundError, OSError, RuntimeError) as exc:
            logger.exception("Batch item prediction failed")
            results.append(BatchPredictionItem(error="Prediction service failed."))
            record_event(
                "prediction_error",
                success=False,
                details={"reason": type(exc).__name__},
            )
    return BatchPredictionResponse(results=results)


@app.post("/retrain", response_model=RetrainingResponse)
async def retrain(dataset: UploadFile = File(...)) -> RetrainingResponse:
    content = await _read_upload(dataset, MAX_RETRAIN_UPLOAD_BYTES, audio=False)
    record_event("retraining_started", success=True)
    logger.info("Retraining started")
    try:
        from src.training.retrain import retrain_from_zip

        result = await run_in_threadpool(
            retrain_from_zip,
            content,
            prediction_service.model_manager,
        )
        record_event(
            "retraining",
            success=True,
            details={
                "promoted": result["promoted"],
                "candidate_macro_f1": result["candidate_macro_f1"],
            },
        )
        logger.info(
            "Retraining completed; promoted=%s macro_f1=%.4f",
            result["promoted"],
            result["candidate_macro_f1"],
        )
        return RetrainingResponse(**result)
    except ValueError as exc:
        record_event(
            "retraining_error",
            success=False,
            details={"reason": type(exc).__name__},
        )
        logger.warning("Retraining dataset rejected (%s)", type(exc).__name__)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (OSError, RuntimeError) as exc:
        record_event(
            "retraining_error",
            success=False,
            details={"reason": type(exc).__name__},
        )
        logger.exception("Retraining failed")
        raise HTTPException(status_code=500, detail="Retraining failed; current model retained.") from exc


@app.get("/monitoring/summary")
def monitoring_summary() -> dict[str, int]:
    return get_summary()


@app.get("/monitoring/events", response_model=ActivityResponse)
def monitoring_events(
    limit: int = Query(default=50, ge=1, le=500),
) -> ActivityResponse:
    return ActivityResponse(summary=get_summary(), events=get_recent_events(limit))


@app.get("/logs/recent")
def recent_logs(limit: int = Query(default=100, ge=1, le=500)) -> dict[str, list[str]]:
    log_path = LOG_DIR / "app.log"
    if not log_path.exists():
        return {"lines": []}
    with log_path.open("r", encoding="utf-8", errors="replace") as log_file:
        return {"lines": list(deque(log_file, maxlen=limit))}
