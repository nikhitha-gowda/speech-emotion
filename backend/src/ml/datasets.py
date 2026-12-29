"""Torch datasets and augmentation helpers for model training."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import Dataset

from backend.src.core.config import (
    SPEC_AUGMENT_FREQ_MASKS,
    SPEC_AUGMENT_MAX_FREQ_WIDTH,
    SPEC_AUGMENT_MAX_TIME_WIDTH,
    SPEC_AUGMENT_TIME_MASKS,
)


def apply_spec_augment(spectrogram: torch.Tensor) -> torch.Tensor:
    """Apply lightweight SpecAugment masking to a spectrogram tensor."""
    augmented = spectrogram.clone()
    _, freq_bins, time_steps = augmented.shape

    for _ in range(SPEC_AUGMENT_FREQ_MASKS):
        width = random.randint(0, min(SPEC_AUGMENT_MAX_FREQ_WIDTH, freq_bins))
        if width == 0 or width >= freq_bins:
            continue
        start = random.randint(0, freq_bins - width)
        augmented[:, start : start + width, :] = 0

    for _ in range(SPEC_AUGMENT_TIME_MASKS):
        width = random.randint(0, min(SPEC_AUGMENT_MAX_TIME_WIDTH, time_steps))
        if width == 0 or width >= time_steps:
            continue
        start = random.randint(0, time_steps - width)
        augmented[:, :, start : start + width] = 0

    return augmented


class SpectrogramDataset(Dataset):
    """Dataset for spectrogram tensors with optional training augmentation."""

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        training: bool = False,
        indices: np.ndarray | None = None,
    ) -> None:
        self.features = features
        self.labels = np.asarray(labels, dtype=np.int64)
        self.indices = (
            np.asarray(indices, dtype=np.int64)
            if indices is not None
            else np.arange(len(self.labels), dtype=np.int64)
        )
        self.training = training

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, index: int):
        source_index = int(self.indices[index])
        features = torch.as_tensor(self.features[source_index], dtype=torch.float32)
        if self.training:
            features = apply_spec_augment(features)
        return features, torch.tensor(int(self.labels[source_index]), dtype=torch.long)
