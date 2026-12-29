"""Inference utilities for speech emotion prediction."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

from backend.src.audio.features import FeatureExtractor
from backend.src.audio.preprocessing import AudioPreprocessor
from backend.src.core.config import (
    DURATION_SECONDS,
    HF_MAX_AUDIO_SECONDS,
    HF_TARGET_SAMPLE_RATE,
    HOP_LENGTH,
    INFERENCE_SEGMENT_OVERLAP,
    INPUT_REPRESENTATION,
    LOW_CONFIDENCE_THRESHOLD,
    LOW_MARGIN_THRESHOLD,
    MAX_INFERENCE_SEGMENTS,
    N_FFT,
    N_MELS,
    N_MFCC,
    SAMPLE_RATE,
)
from backend.src.ml.model import create_classifier, normalize_model_architecture


class BaseEmotionPredictor:
    """Shared helpers for predictor backends."""

    def _build_prediction_payload(self, probabilities: np.ndarray) -> dict:
        predicted_class_idx = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_class_idx])
        sorted_indices = np.argsort(probabilities)[::-1]
        top_two_margin = float(
            probabilities[sorted_indices[0]] - probabilities[sorted_indices[1]]
        ) if len(sorted_indices) > 1 else 1.0

        emotion_probs = {
            self.label_encoder.inverse_transform([index])[0]: float(probability)
            for index, probability in enumerate(probabilities)
        }
        ranked_predictions = [
            {
                "emotion": self.label_encoder.inverse_transform([index])[0],
                "probability": float(probabilities[index]),
            }
            for index in sorted_indices
        ]

        prediction_quality = "stable"
        prediction_note = "Prediction confidence is within the model's normal operating range."
        if confidence < LOW_CONFIDENCE_THRESHOLD or top_two_margin < LOW_MARGIN_THRESHOLD:
            prediction_quality = "review"
            prediction_note = "Prediction is less certain. Review the top alternatives and sample quality."

        return {
            "predicted_emotion": self.label_encoder.inverse_transform([predicted_class_idx])[0],
            "confidence": confidence,
            "top_two_margin": top_two_margin,
            "prediction_quality": prediction_quality,
            "prediction_note": prediction_note,
            "ranked_predictions": ranked_predictions,
            "all_emotions": emotion_probs,
        }

    def _select_segments(self, segments: list[np.ndarray]) -> list[np.ndarray]:
        """Cap inference workload while keeping coverage across the clip."""
        if len(segments) <= MAX_INFERENCE_SEGMENTS:
            return segments

        selected_indices = np.linspace(0, len(segments) - 1, MAX_INFERENCE_SEGMENTS, dtype=int)
        return [segments[index] for index in selected_indices]


class LegacyEmotionPredictor(BaseEmotionPredictor):
    """Predict emotions from audio clips using the legacy spectrogram checkpoint."""

    def __init__(self, model_path, label_encoder_path) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        model_metadata = checkpoint.get("model_metadata", {})
        architecture = normalize_model_architecture(model_metadata.get("architecture"))
        self.model_metadata = dict(model_metadata)
        self.model_metadata.setdefault("architecture", architecture)
        self.classical_ensemble = checkpoint.get("classical_ensemble") or {}
        self.classical_models = dict(self.classical_ensemble.get("models", {}))
        self.ensemble_weights = dict(self.classical_ensemble.get("weights", {}))

        with Path(label_encoder_path).open("rb") as label_file:
            self.label_encoder = pickle.load(label_file)

        feature_config = checkpoint.get("feature_config", {})
        sample_rate = int(feature_config.get("sample_rate", SAMPLE_RATE))
        duration_seconds = int(feature_config.get("duration_seconds", DURATION_SECONDS))
        n_mels = int(feature_config.get("n_mels", N_MELS))
        n_fft = int(feature_config.get("n_fft", N_FFT))
        hop_length = int(feature_config.get("hop_length", HOP_LENGTH))
        input_channels = int(feature_config.get("input_channels", 1))
        input_representation = feature_config.get("input_representation")
        if input_representation is None:
            input_representation = "log_mel" if input_channels == 1 else INPUT_REPRESENTATION
        input_representation = str(input_representation)

        self.preprocessor = AudioPreprocessor(sample_rate=sample_rate, duration=duration_seconds)
        self.feature_extractor = FeatureExtractor(
            sample_rate=sample_rate,
            n_mfcc=N_MFCC,
            n_mels=n_mels,
            n_fft=n_fft,
            hop_length=hop_length,
        )
        self.input_representation = input_representation
        self.input_channels = input_channels
        self.model = create_classifier(
            num_classes=int(checkpoint["num_classes"]),
            architecture=architecture,
            input_channels=input_channels,
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.emotions = self.label_encoder.classes_
        self.segment_duration_seconds = float(duration_seconds)

    def predict_emotion(self, audio_path):
        """Predict emotion from an audio file path."""
        audio = self.preprocessor.load_raw_audio(audio_path)
        if audio is None:
            return None
        return self.predict_from_array(audio)

    def predict_from_array(self, audio_array):
        """Predict emotion from a waveform array."""
        flat_audio = np.asarray(audio_array, dtype=np.float32).flatten()
        input_duration_seconds = float(flat_audio.size / self.preprocessor.sample_rate)
        segments, trimmed_duration_seconds = self.preprocessor.split_audio_segments(
            flat_audio,
            overlap_ratio=INFERENCE_SEGMENT_OVERLAP,
        )
        selected_segments = self._select_segments(segments)
        spectrogram_batch = np.stack(
            [
                self.feature_extractor.extract_model_input(
                    segment,
                    representation=self.input_representation,
                )
                for segment in selected_segments
            ],
            axis=0,
        )
        input_tensor = torch.from_numpy(spectrogram_batch).to(self.device)

        with torch.no_grad():
            logits = self.model(input_tensor)
            segment_probabilities = torch.softmax(logits, dim=1).cpu().numpy()

        probability_sets: dict[str, np.ndarray] = {
            "deep_model": segment_probabilities.mean(axis=0).astype(np.float32)
        }

        if self.classical_models:
            from backend.src.ml.ensemble import predict_component_probabilities
            summary_batch = np.asarray(
                [self.feature_extractor.extract_summary_vector(segment) for segment in selected_segments],
                dtype=np.float32,
            )
            classical_probability_sets = predict_component_probabilities(
                self.classical_models,
                summary_batch,
                num_classes=len(self.emotions),
            )
            for name, probabilities in classical_probability_sets.items():
                probability_sets[name] = probabilities.mean(axis=0).astype(np.float32)

        if self.ensemble_weights and len(probability_sets) > 1:
            from backend.src.ml.ensemble import combine_probability_sets
            averaged_probabilities = combine_probability_sets(probability_sets, self.ensemble_weights)
        else:
            averaged_probabilities = probability_sets["deep_model"]

        payload = self._build_prediction_payload(np.asarray(averaged_probabilities, dtype=np.float32))
        payload.update(
            {
                "input_duration_seconds": input_duration_seconds,
                "trimmed_duration_seconds": trimmed_duration_seconds,
                "segment_count": int(len(selected_segments)),
                "segment_duration_seconds": self.segment_duration_seconds,
                "aggregation_method": "mean_probability",
                "segments_sampled": int(len(selected_segments)),
                "segments_available": int(len(segments)),
                "model_strategy": self.model_metadata.get("ensemble_method", "deep_model_only"),
            }
        )
        return payload


class TransformerEmotionPredictor(BaseEmotionPredictor):
    """Predict emotions from audio clips using a fine-tuned Hugging Face audio classifier."""

    def __init__(self, model_path, label_encoder_path) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModelForAudioClassification.from_pretrained(model_path)
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()

        label_ids = getattr(self.model.config, "id2label", {})
        labels = [label_ids[key] for key in sorted(label_ids, key=lambda value: int(value))]
        if not labels:
            raise ValueError(f"Model config does not contain emotion labels: {model_path}")
        self.label_encoder = _LabelDecoder(labels)

        self.model_metadata = {
            "name": Path(model_path).name,
            "display_name": getattr(self.model.config, "project_name", "Transformer Audio Classifier"),
            "description": getattr(self.model.config, "project_description", "Fine-tuned audio classifier"),
            "architecture": getattr(self.model.config, "project_model_architecture", "audio_transformer"),
            "ensemble_method": "mean_probability",
        }
        sample_rate = int(
            getattr(
                self.model.config,
                "project_input_sample_rate",
                getattr(self.feature_extractor, "sampling_rate", HF_TARGET_SAMPLE_RATE),
            )
        )
        max_audio_seconds = int(getattr(self.model.config, "project_max_audio_seconds", HF_MAX_AUDIO_SECONDS))
        self.preprocessor = AudioPreprocessor(sample_rate=sample_rate, duration=max_audio_seconds)
        self.segment_duration_seconds = float(max_audio_seconds)
        self.emotions = self.label_encoder.classes_

    def predict_emotion(self, audio_path):
        """Predict emotion from an audio file path."""
        audio = self.preprocessor.load_raw_audio(audio_path)
        if audio is None:
            return None
        return self.predict_from_array(audio)

    def predict_from_array(self, audio_array):
        """Predict emotion from a waveform array."""
        flat_audio = np.asarray(audio_array, dtype=np.float32).flatten()
        input_duration_seconds = float(flat_audio.size / self.preprocessor.sample_rate)
        segments, trimmed_duration_seconds = self.preprocessor.split_audio_segments(
            flat_audio,
            overlap_ratio=INFERENCE_SEGMENT_OVERLAP,
        )
        selected_segments = self._select_segments(segments)
        encoded = self.feature_extractor(
            selected_segments,
            sampling_rate=self.preprocessor.sample_rate,
            max_length=int(self.preprocessor.sample_rate * self.segment_duration_seconds),
            truncation=True,
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}

        with torch.no_grad():
            logits = self.model(**encoded).logits
            segment_probabilities = torch.softmax(logits, dim=1).cpu().numpy()

        averaged_probabilities = segment_probabilities.mean(axis=0)
        payload = self._build_prediction_payload(np.asarray(averaged_probabilities, dtype=np.float32))
        payload.update(
            {
                "input_duration_seconds": input_duration_seconds,
                "trimmed_duration_seconds": trimmed_duration_seconds,
                "segment_count": int(len(selected_segments)),
                "segment_duration_seconds": self.segment_duration_seconds,
                "aggregation_method": "mean_probability",
                "segments_sampled": int(len(selected_segments)),
                "segments_available": int(len(segments)),
                "model_strategy": self.model_metadata.get("ensemble_method", "mean_probability"),
            }
        )
        return payload


class EmotionPredictor:
    """Create the appropriate predictor backend for the saved artifact type."""

    def __new__(cls, model_path, label_encoder_path):
        model_path = Path(model_path)
        if model_path.is_dir() and (model_path / "config.json").exists():
            return TransformerEmotionPredictor(model_path, label_encoder_path)
        return LegacyEmotionPredictor(model_path, label_encoder_path)


class _LabelDecoder:
    def __init__(self, labels: list[str]) -> None:
        self.classes_ = np.asarray(labels)

    def inverse_transform(self, indices: list[int] | np.ndarray) -> np.ndarray:
        return self.classes_[np.asarray(indices, dtype=np.int64)]
