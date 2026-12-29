"""FastAPI service for the existing speech emotion model."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.src.core.config import (
    ALLOWED_EXTENSIONS,
    LEGACY_LABEL_ENCODER_PATH,
    LEGACY_MODEL_METRICS_PATH,
    LEGACY_MODEL_PATH,
    LABEL_ENCODER_PATH,
    MAX_FILE_SIZE,
    MODEL_METRICS_PATH,
    MODEL_PATH,
    TRANSFORMER_LABEL_ENCODER_PATH,
    TRANSFORMER_MODEL_METRICS_PATH,
    TRANSFORMER_MODEL_PATH,
)


class AudioArrayPayload(BaseModel):
    audio_data: list[float]
    sample_rate: int


def resolve_artifact_paths() -> tuple[Path, Path, Path]:
    if TRANSFORMER_MODEL_PATH.exists() and TRANSFORMER_LABEL_ENCODER_PATH.exists():
        return TRANSFORMER_MODEL_PATH, TRANSFORMER_LABEL_ENCODER_PATH, TRANSFORMER_MODEL_METRICS_PATH
    if MODEL_PATH.exists() and LABEL_ENCODER_PATH.exists():
        return MODEL_PATH, LABEL_ENCODER_PATH, MODEL_METRICS_PATH
    return LEGACY_MODEL_PATH, LEGACY_LABEL_ENCODER_PATH, LEGACY_MODEL_METRICS_PATH


model_path, label_encoder_path, metrics_path = resolve_artifact_paths()
predictor = None
model_startup_error = None
try:
    from backend.src.ml.predictor import EmotionPredictor
    if model_path.exists() and label_encoder_path.exists():
        predictor = EmotionPredictor(model_path, label_encoder_path)
except Exception as exc:
    model_startup_error = f"{type(exc).__name__}: {exc}"

app = FastAPI(title="Speech Emotion Detection API", version="2.0")
configured_origins = [
    origin.strip().rstrip("/")
    for origin in os.getenv("CORS_ORIGINS", "").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        *configured_origins,
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": predictor is not None,
        "model_error": model_startup_error,
        "model_name": predictor.model_metadata.get("name") if predictor else None,
        "model_display_name": predictor.model_metadata.get("display_name") if predictor else None,
        "architecture": predictor.model_metadata.get("architecture") if predictor else None,
        "labels": predictor.emotions.tolist() if predictor else [],
        "sample_rate": predictor.preprocessor.sample_rate if predictor else None,
        "clip_length_seconds": predictor.segment_duration_seconds if predictor else None,
    }


@app.get("/api/model")
def model_details():
    if predictor is None:
        detail = model_startup_error or f"No trained model artifact was found at {model_path}."
        raise HTTPException(status_code=503, detail=detail)
    return {
        "metadata": predictor.model_metadata,
        "labels": predictor.emotions.tolist(),
        "sample_rate": predictor.preprocessor.sample_rate,
        "clip_length_seconds": predictor.segment_duration_seconds,
        "metrics": json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None,
    }


@app.post("/api/predict-array")
def predict_array(payload: AudioArrayPayload):
    if predictor is None:
        detail = model_startup_error or f"No trained model artifact was found at {model_path}."
        raise HTTPException(status_code=503, detail=detail)
    if not payload.audio_data:
        raise HTTPException(status_code=400, detail="No audio samples were provided.")

    audio = np.asarray(payload.audio_data, dtype=np.float32)
    if payload.sample_rate != predictor.preprocessor.sample_rate:
        raise HTTPException(
            status_code=400,
            detail=f"Audio must be resampled to {predictor.preprocessor.sample_rate} Hz.",
        )

    rms = float(np.sqrt(np.mean(np.square(audio))))
    if rms < 0.01:
        raise HTTPException(status_code=422, detail="No audible voice detected.")

    try:
        return predictor.predict_from_array(audio)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc


@app.post("/api/predict")
async def predict_file(audio: UploadFile = File(...)):
    if predictor is None:
        detail = model_startup_error or f"No trained model artifact was found at {model_path}."
        raise HTTPException(status_code=503, detail=detail)
    suffix = Path(audio.filename or "").suffix.lower()
    if suffix.lstrip(".") not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise HTTPException(status_code=400, detail=f"Unsupported format. Allowed: {allowed}")
    if audio.size and audio.size > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="The selected file is larger than 10 MB.")

    temp_path = None
    try:
        with NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_path = Path(temp_file.name)
            temp_file.write(await audio.read())
        result = predictor.predict_emotion(temp_path)
        if result is None:
            raise HTTPException(status_code=422, detail="The audio file could not be decoded.")
        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
