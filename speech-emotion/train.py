"""Root training entrypoint."""

from __future__ import annotations

import os

from runtime_bootstrap import ensure_runtime_dependencies

ensure_runtime_dependencies(("numpy", "sklearn", "librosa", "torch", "transformers"))


def resolve_training_main():
    """Select the training backend for the current run."""
    trainer_name = os.environ.get("SER_TRAINER", "hybrid").strip().lower()
    if trainer_name in {"transformer", "wav2vec2", "hf"}:
        from src.ml.transformer_trainer import main

        return main
    if trainer_name in {"hybrid", "cnn", "cnn_bigru", "cnn_bigru_attention"}:
        from src.ml.trainer import main

        return main
    raise ValueError(f"Unsupported SER_TRAINER value: {trainer_name}")


if __name__ == "__main__":
    resolve_training_main()()
