"""Deep-learning model definition for speech emotion detection."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


LEGACY_CRNN_ARCHITECTURE_NAMES = {"crnn", "cnn_bilstm", "cnn_lstm", "crnn_log_mel", "CRNN"}
DEFAULT_MODEL_ARCHITECTURE = "rescnn_bigru_attention"
LEGACY_BIGRU_ARCHITECTURE_NAMES = {"cnn_bigru_attention", "cnn_gru_attention", "bigru_attention"}


class TemporalAttentionPooling(nn.Module):
    """Attention pooling over temporal encoder outputs."""

    def __init__(self, input_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        """Pool a sequence tensor of shape [batch, time, features]."""
        attention_scores = torch.softmax(self.attention(sequence), dim=1)
        return torch.sum(sequence * attention_scores, dim=1)


class ConvBlock(nn.Module):
    """A compact convolutional block for spectrogram encoding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        pool_kernel: tuple[int, int],
        dropout: float,
    ) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=pool_kernel),
            nn.Dropout2d(p=dropout),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


class SqueezeExcitation(nn.Module):
    """Channel-wise recalibration for spectrogram feature maps."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.layers = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        scale = self.layers(self.pool(inputs))
        return inputs * scale


class ResidualConvBlock(nn.Module):
    """Residual convolutional encoder block with squeeze-excitation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        pool_kernel: tuple[int, int],
        dropout: float,
    ) -> None:
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        )
        self.activation = nn.GELU()
        self.se = SqueezeExcitation(out_channels)
        self.pool = nn.MaxPool2d(kernel_size=pool_kernel)
        self.dropout = nn.Dropout2d(p=dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.main(inputs)
        residual = self.shortcut(inputs)
        features = self.activation(features + residual)
        features = self.se(features)
        features = self.pool(features)
        return self.dropout(features)


class SpeechEmotionCRNN(nn.Module):
    """CRNN for log-mel spectrogram classification."""

    def __init__(
        self,
        num_classes: int,
        input_channels: int = 1,
        cnn_dropout: float = 0.25,
        lstm_dropout: float = 0.25,
        classifier_dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),
            nn.Dropout(p=cnn_dropout),
        )
        self.rnn = nn.LSTM(
            input_size=128 * 16,
            hidden_size=128,
            num_layers=2,
            dropout=lstm_dropout,
            bidirectional=True,
            batch_first=True,
        )
        self.attention = nn.Linear(256, 1)
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=classifier_dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return class logits for a batch of spectrogram tensors."""
        features = self.cnn(inputs)
        batch_size, channels, freq_bins, time_steps = features.shape
        sequence = features.permute(0, 3, 1, 2).contiguous().view(batch_size, time_steps, channels * freq_bins)
        recurrent_output, _ = self.rnn(sequence)
        attention_scores = torch.softmax(self.attention(recurrent_output), dim=1)
        pooled = torch.sum(recurrent_output * attention_scores, dim=1)
        return self.classifier(pooled)


class SpeechEmotionCNNBiGRUAttention(nn.Module):
    """CNN + BiGRU + attention model for speech emotion recognition."""

    def __init__(
        self,
        num_classes: int,
        input_channels: int = 1,
        cnn_dropout: float = 0.12,
        recurrent_dropout: float = 0.25,
        classifier_dropout: float = 0.35,
        recurrent_freq_bins: int = 8,
        recurrent_hidden_size: int = 160,
    ) -> None:
        super().__init__()
        self.recurrent_freq_bins = recurrent_freq_bins
        self.encoder = nn.Sequential(
            ConvBlock(input_channels, 32, pool_kernel=(2, 2), dropout=cnn_dropout),
            ConvBlock(32, 64, pool_kernel=(2, 2), dropout=cnn_dropout),
            ConvBlock(64, 128, pool_kernel=(2, 1), dropout=cnn_dropout),
            nn.Conv2d(128, 160, kernel_size=3, padding=1),
            nn.BatchNorm2d(160),
            nn.GELU(),
            nn.Dropout2d(p=cnn_dropout),
        )
        self.rnn = nn.GRU(
            input_size=160 * recurrent_freq_bins,
            hidden_size=recurrent_hidden_size,
            num_layers=2,
            dropout=recurrent_dropout,
            bidirectional=True,
            batch_first=True,
        )
        encoded_dim = recurrent_hidden_size * 2
        self.attention_pool = TemporalAttentionPooling(encoded_dim, hidden_dim=encoded_dim // 2)
        self.classifier = nn.Sequential(
            nn.LayerNorm(encoded_dim),
            nn.Linear(encoded_dim, 160),
            nn.GELU(),
            nn.Dropout(p=classifier_dropout),
            nn.Linear(160, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return class logits for a batch of spectrogram tensors."""
        features = self.encoder(inputs)
        features = F.adaptive_avg_pool2d(features, (self.recurrent_freq_bins, features.shape[-1]))
        batch_size, channels, freq_bins, time_steps = features.shape
        sequence = features.permute(0, 3, 1, 2).contiguous().view(batch_size, time_steps, channels * freq_bins)
        recurrent_output, _ = self.rnn(sequence)
        pooled = self.attention_pool(recurrent_output)
        return self.classifier(pooled)


class SpeechEmotionResidualCNNBiGRUAttention(nn.Module):
    """Residual CNN + BiGRU + attention model for richer spectrogram inputs."""

    def __init__(
        self,
        num_classes: int,
        input_channels: int = 3,
        cnn_dropout: float = 0.16,
        recurrent_dropout: float = 0.25,
        classifier_dropout: float = 0.4,
        recurrent_freq_bins: int = 8,
        recurrent_hidden_size: int = 192,
    ) -> None:
        super().__init__()
        self.recurrent_freq_bins = recurrent_freq_bins
        self.encoder = nn.Sequential(
            ResidualConvBlock(input_channels, 48, pool_kernel=(2, 2), dropout=cnn_dropout),
            ResidualConvBlock(48, 96, pool_kernel=(2, 2), dropout=cnn_dropout),
            ResidualConvBlock(96, 160, pool_kernel=(2, 1), dropout=cnn_dropout),
            nn.Conv2d(160, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU(),
            SqueezeExcitation(192),
            nn.Dropout2d(p=cnn_dropout),
        )
        self.rnn = nn.GRU(
            input_size=192 * recurrent_freq_bins,
            hidden_size=recurrent_hidden_size,
            num_layers=2,
            dropout=recurrent_dropout,
            bidirectional=True,
            batch_first=True,
        )
        encoded_dim = recurrent_hidden_size * 2
        self.attention_pool = TemporalAttentionPooling(encoded_dim, hidden_dim=encoded_dim // 2)
        self.classifier = nn.Sequential(
            nn.LayerNorm(encoded_dim),
            nn.Linear(encoded_dim, 192),
            nn.GELU(),
            nn.Dropout(p=classifier_dropout),
            nn.Linear(192, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.encoder(inputs)
        features = F.adaptive_avg_pool2d(features, (self.recurrent_freq_bins, features.shape[-1]))
        batch_size, channels, freq_bins, time_steps = features.shape
        sequence = features.permute(0, 3, 1, 2).contiguous().view(batch_size, time_steps, channels * freq_bins)
        recurrent_output, _ = self.rnn(sequence)
        pooled = self.attention_pool(recurrent_output)
        return self.classifier(pooled)


def normalize_model_architecture(architecture: str | None) -> str:
    """Map saved or user-facing architecture labels to a factory key."""
    if architecture in LEGACY_CRNN_ARCHITECTURE_NAMES:
        return "crnn"
    if architecture in LEGACY_BIGRU_ARCHITECTURE_NAMES:
        return "cnn_bigru_attention"
    if architecture in {None, "", DEFAULT_MODEL_ARCHITECTURE, "rescnn_gru_attention", "res_bigru_attention"}:
        return DEFAULT_MODEL_ARCHITECTURE
    raise ValueError(f"Unsupported model architecture: {architecture}")


def create_classifier(
    num_classes: int,
    architecture: str | None = None,
    input_channels: int = 1,
) -> nn.Module:
    """Create a classifier for the requested model architecture."""
    normalized_architecture = normalize_model_architecture(architecture)
    if normalized_architecture == "crnn":
        return SpeechEmotionCRNN(num_classes=num_classes, input_channels=input_channels)
    if normalized_architecture == "cnn_bigru_attention":
        return SpeechEmotionCNNBiGRUAttention(num_classes=num_classes, input_channels=input_channels)
    if normalized_architecture == DEFAULT_MODEL_ARCHITECTURE:
        return SpeechEmotionResidualCNNBiGRUAttention(num_classes=num_classes, input_channels=input_channels)
    raise ValueError(f"Unsupported model architecture: {normalized_architecture}")
