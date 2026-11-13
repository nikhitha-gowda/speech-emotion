"""Model, dataset, training, and inference modules."""

from __future__ import annotations

__all__ = [
    "SpeechEmotionCNNBiGRUAttention",
    "SpeechEmotionCRNN",
    "create_classifier",
    "EmotionPredictor",
]


def __getattr__(name: str):
    """Resolve public exports lazily so submodule imports stay lightweight."""
    if name in {"SpeechEmotionCNNBiGRUAttention", "SpeechEmotionCRNN", "create_classifier"}:
        from src.ml.model import (
            SpeechEmotionCNNBiGRUAttention,
            SpeechEmotionCRNN,
            create_classifier,
        )

        exports = {
            "SpeechEmotionCNNBiGRUAttention": SpeechEmotionCNNBiGRUAttention,
            "SpeechEmotionCRNN": SpeechEmotionCRNN,
            "create_classifier": create_classifier,
        }
        return exports[name]

    if name == "EmotionPredictor":
        from src.ml.predictor import EmotionPredictor

        return EmotionPredictor

    raise AttributeError(f"module 'src.ml' has no attribute {name!r}")
