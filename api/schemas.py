from typing import Any

from pydantic import BaseModel, Field


class ClassProbability(BaseModel):
    class_name: str
    probability: float = Field(ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    predicted_class: str
    confidence: float = Field(ge=0.0, le=1.0)
    class_probabilities: list[ClassProbability]
    processing_time_ms: float = Field(ge=0.0)


class BatchPredictionItem(BaseModel):
    prediction: PredictionResponse | None = None
    error: str | None = None


class BatchPredictionResponse(BaseModel):
    results: list[BatchPredictionItem]


class RetrainingResponse(BaseModel):
    status: str
    promoted: bool
    baseline_macro_f1: float
    candidate_macro_f1: float
    baseline_accuracy: float
    candidate_accuracy: float
    model_version: str
    message: str


class ActivityResponse(BaseModel):
    summary: dict[str, int]
    events: list[dict[str, Any]]
