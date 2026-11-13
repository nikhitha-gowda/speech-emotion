"""Flask application factory and HTTP routes."""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from werkzeug.utils import secure_filename

from src.core.config import (
    ALLOWED_EXTENSIONS,
    DEFAULT_MODEL_NAME,
    LEGACY_LABEL_ENCODER_PATH,
    LEGACY_MODEL_METRICS_PATH,
    LEGACY_MODEL_PATH,
    LABEL_ENCODER_PATH,
    MAX_FILE_SIZE,
    MODEL_DESCRIPTION,
    MODEL_DISPLAY_NAME,
    MODEL_METRICS_PATH,
    MODEL_PATH,
    PROJECT_NAME,
    PROJECT_TAGLINE,
    STATIC_DIR,
    TEMPLATES_DIR,
    TRANSFORMER_LABEL_ENCODER_PATH,
    TRANSFORMER_MODEL_METRICS_PATH,
    TRANSFORMER_MODEL_PATH,
    ensure_runtime_directories,
)
from src.core.metrics import load_model_metrics
from src.ml.predictor import EmotionPredictor


def resolve_artifact_paths() -> tuple[Path, Path, Path]:
    """Prefer the configured default model, then fall back to other saved checkpoints."""
    if TRANSFORMER_MODEL_PATH.exists() and TRANSFORMER_LABEL_ENCODER_PATH.exists():
        return TRANSFORMER_MODEL_PATH, TRANSFORMER_LABEL_ENCODER_PATH, TRANSFORMER_MODEL_METRICS_PATH
    if MODEL_PATH.exists() and LABEL_ENCODER_PATH.exists():
        return MODEL_PATH, LABEL_ENCODER_PATH, MODEL_METRICS_PATH
    return LEGACY_MODEL_PATH, LEGACY_LABEL_ENCODER_PATH, LEGACY_MODEL_METRICS_PATH


def allowed_file(filename: str) -> bool:
    """Return True when the uploaded filename has a supported extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_predictor() -> EmotionPredictor | None:
    """Load the trained predictor if model artifacts are present."""
    model_path, label_encoder_path, _metrics_path = resolve_artifact_paths()
    if model_path.exists() and label_encoder_path.exists():
        return EmotionPredictor(model_path, label_encoder_path)
    return None


def create_app() -> Flask:
    """Create the Flask application."""
    ensure_runtime_directories()

    app = Flask(__name__, template_folder=str(TEMPLATES_DIR), static_folder=str(STATIC_DIR))
    app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE
    app.config["EMOTION_PREDICTOR"] = load_predictor()
    CORS(app)

    @app.get("/")
    def index():
        predictor = app.config["EMOTION_PREDICTOR"]
        model_metadata = predictor.model_metadata if predictor is not None else {}
        return render_template(
            "index.html",
            project_name=PROJECT_NAME,
            project_tagline=PROJECT_TAGLINE,
            model_display_name=model_metadata.get("display_name", MODEL_DISPLAY_NAME),
            model_description=model_metadata.get("description", MODEL_DESCRIPTION),
            accepted_formats=", ".join(sorted(ALLOWED_EXTENSIONS)),
            max_upload_mb=MAX_FILE_SIZE // (1024 * 1024),
            max_upload_bytes=MAX_FILE_SIZE,
        )

    @app.post("/predict")
    def predict():
        uploaded_file = request.files.get("audio")
        if uploaded_file is None:
            return jsonify({"error": "No audio file provided"}), 400

        if uploaded_file.filename == "":
            return jsonify({"error": "No file selected"}), 400

        if not allowed_file(uploaded_file.filename):
            return jsonify({"error": "Invalid file type. Allowed: wav, mp3, m4a, flac, ogg"}), 400

        predictor = app.config["EMOTION_PREDICTOR"]
        if predictor is None:
            return jsonify({"error": "Model not loaded. Please train the model first."}), 500

        temp_path = None
        try:
            filename = secure_filename(uploaded_file.filename)
            suffix = Path(filename).suffix or ".wav"
            with NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
                temp_path = Path(temp_file.name)

            uploaded_file.save(temp_path)
            result = predictor.predict_emotion(temp_path)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

        if result is None:
            return jsonify({"error": "Error processing audio file"}), 500

        return jsonify(result)

    @app.post("/predict_array")
    def predict_array():
        payload = request.get_json(silent=True) or {}
        audio_data = payload.get("audio_data")
        if audio_data is None:
            return jsonify({"error": "No audio data provided"}), 400

        predictor = app.config["EMOTION_PREDICTOR"]
        if predictor is None:
            return jsonify({"error": "Model not loaded. Please train the model first."}), 500

        try:
            audio_array = np.asarray(audio_data, dtype=np.float32)
            result = predictor.predict_from_array(audio_array)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

        return jsonify(result)

    @app.get("/health")
    def health():
        _model_path, _label_encoder_path, metrics_path = resolve_artifact_paths()
        metrics = load_model_metrics(metrics_path)
        predictor = app.config["EMOTION_PREDICTOR"]
        model_metadata = predictor.model_metadata if predictor is not None else {}
        return jsonify(
            {
                "status": "healthy",
                "model_loaded": predictor is not None,
                "metrics_available": metrics is not None,
                "model_name": model_metadata.get("name", DEFAULT_MODEL_NAME),
                "model_display_name": model_metadata.get("display_name", MODEL_DISPLAY_NAME),
                "model_description": model_metadata.get("description", MODEL_DESCRIPTION),
                "project_name": PROJECT_NAME,
            }
        )

    @app.get("/metrics")
    def metrics():
        _model_path, _label_encoder_path, metrics_path = resolve_artifact_paths()
        payload = load_model_metrics(metrics_path)
        if payload is None:
            return jsonify({"error": "Metrics not found. Train the model to generate evaluation data."}), 404
        return jsonify(payload)

    return app


app = create_app()


def main() -> None:
    """Run the development server."""
    print("Initializing Speech Emotion Detection API...")
    print("Starting Flask server...")
    app.run(debug=True, host="0.0.0.0", port=5000)
