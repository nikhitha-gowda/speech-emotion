"""Speech feature extraction helpers."""

from __future__ import annotations

import librosa
import numpy as np


class FeatureScaler:
    """Minimal standard scaler for feature summary utilities."""

    def __init__(self) -> None:
        self.mean_ = None
        self.scale_ = None

    def fit_transform(self, values: np.ndarray) -> np.ndarray:
        self.mean_ = np.mean(values, axis=0)
        self.scale_ = np.std(values, axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return (values - self.mean_) / self.scale_


class FeatureExtractor:
    """Extract fixed-size features used by deep-learning and classical models."""

    def __init__(
        self,
        sample_rate: int = 22050,
        n_mfcc: int = 13,
        n_mels: int = 128,
        n_fft: int = 2048,
        hop_length: int = 512,
    ) -> None:
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.scaler = FeatureScaler()

    @staticmethod
    def _sanitize_feature(feature: np.ndarray) -> np.ndarray:
        """Return a finite float32 feature array with at least one time step."""
        feature = np.asarray(feature, dtype=np.float32)
        feature = np.nan_to_num(feature, nan=0.0, neginf=0.0, posinf=0.0)
        if feature.ndim == 1:
            feature = feature[:, np.newaxis]
        if feature.shape[0] == 0:
            feature = np.zeros((1, 1), dtype=np.float32)
        return feature.astype(np.float32)

    @staticmethod
    def _summarize_feature(
        feature: np.ndarray,
        *,
        include_extrema: bool = False,
        include_percentiles: bool = False,
    ) -> np.ndarray:
        """Reduce a time-major feature matrix into a compact statistics vector."""
        feature = FeatureExtractor._sanitize_feature(feature)
        summary_parts = [
            np.mean(feature, axis=0),
            np.std(feature, axis=0),
        ]

        if include_extrema:
            summary_parts.extend(
                [
                    np.min(feature, axis=0),
                    np.max(feature, axis=0),
                ]
            )

        if include_percentiles:
            summary_parts.extend(
                [
                    np.percentile(feature, 25, axis=0),
                    np.percentile(feature, 50, axis=0),
                    np.percentile(feature, 75, axis=0),
                ]
            )

        return np.concatenate(summary_parts, axis=0).astype(np.float32)

    def extract_mfcc(self, audio: np.ndarray) -> np.ndarray:
        """Extract MFCC features with time on the first axis."""
        mfccs = librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=self.n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
        )
        return mfccs.T.astype(np.float32)

    def extract_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """Extract a log-mel spectrogram with time on the first axis."""
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        mel_spec_db = np.nan_to_num(mel_spec_db, nan=0.0, neginf=0.0, posinf=0.0)
        return mel_spec_db.T.astype(np.float32)

    def extract_log_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """Extract a normalized log-mel spectrogram for the neural classifier."""
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
        )
        log_mel = librosa.power_to_db(mel_spec, ref=np.max)
        log_mel = np.nan_to_num(log_mel, nan=0.0, neginf=0.0, posinf=0.0)
        log_mel = (log_mel - np.mean(log_mel)) / (np.std(log_mel) + 1e-6)
        return log_mel.astype(np.float32)

    def extract_log_mel_delta_stack(self, audio: np.ndarray) -> np.ndarray:
        """Extract log-mel, delta, and delta-delta channels for the neural classifier."""
        log_mel = self.extract_log_mel_spectrogram(audio)
        delta = librosa.feature.delta(log_mel, order=1)
        delta2 = librosa.feature.delta(log_mel, order=2)

        channels = []
        for channel in (log_mel, delta, delta2):
            channel = np.nan_to_num(channel, nan=0.0, neginf=0.0, posinf=0.0)
            channel = (channel - np.mean(channel)) / (np.std(channel) + 1e-6)
            channels.append(channel.astype(np.float32))

        return np.stack(channels, axis=0).astype(np.float32)

    def extract_model_input(self, audio: np.ndarray, representation: str = "log_mel") -> np.ndarray:
        """Extract the configured model input tensor."""
        if representation in {"log_mel", "log_mel_spectrogram"}:
            return self.extract_log_mel_spectrogram(audio)[np.newaxis, :, :].astype(np.float32)
        if representation == "log_mel_delta_stack":
            return self.extract_log_mel_delta_stack(audio)
        raise ValueError(f"Unsupported input representation: {representation}")

    def extract_chroma(self, audio: np.ndarray) -> np.ndarray:
        """Extract chroma features with time on the first axis."""
        chroma = librosa.feature.chroma_stft(
            y=audio,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
        )
        chroma = np.nan_to_num(chroma, nan=0.0, neginf=0.0, posinf=0.0)
        return chroma.T.astype(np.float32)

    def extract_mfcc_deltas(self, audio: np.ndarray | None = None, order: int = 1, mfcc: np.ndarray | None = None) -> np.ndarray:
        """Extract MFCC deltas with time on the first axis."""
        if mfcc is None:
            if audio is None:
                raise ValueError("audio or mfcc must be provided to compute MFCC deltas")
            mfcc = librosa.feature.mfcc(
                y=audio,
                sr=self.sample_rate,
                n_mfcc=self.n_mfcc,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
            )
        else:
            mfcc = np.asarray(mfcc, dtype=np.float32)
            if mfcc.ndim == 2 and mfcc.shape[1] == self.n_mfcc:
                mfcc = mfcc.T

        delta = librosa.feature.delta(np.asarray(mfcc, dtype=np.float32), order=order)
        delta = np.nan_to_num(delta, nan=0.0, neginf=0.0, posinf=0.0)
        return delta.T.astype(np.float32)

    def extract_spectral_contrast(self, audio: np.ndarray) -> np.ndarray:
        """Extract spectral contrast with time on the first axis."""
        contrast = librosa.feature.spectral_contrast(
            y=audio,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
        )
        contrast = np.nan_to_num(contrast, nan=0.0, neginf=0.0, posinf=0.0)
        return contrast.T.astype(np.float32)

    def extract_tonnetz(self, audio: np.ndarray) -> np.ndarray:
        """Extract tonal centroid features with time on the first axis."""
        harmonic = librosa.effects.harmonic(audio)
        tonnetz = librosa.feature.tonnetz(y=harmonic, sr=self.sample_rate)
        tonnetz = np.nan_to_num(tonnetz, nan=0.0, neginf=0.0, posinf=0.0)
        return tonnetz.T.astype(np.float32)

    def extract_scalar_feature(self, audio: np.ndarray, feature_name: str) -> np.ndarray:
        """Extract scalar spectral features as a time-major column vector."""
        if feature_name == "rms":
            feature = librosa.feature.rms(y=audio, frame_length=self.n_fft, hop_length=self.hop_length)
        elif feature_name == "zcr":
            feature = librosa.feature.zero_crossing_rate(
                y=audio,
                frame_length=self.n_fft,
                hop_length=self.hop_length,
            )
        elif feature_name == "spectral_centroid":
            feature = librosa.feature.spectral_centroid(
                y=audio,
                sr=self.sample_rate,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
            )
        elif feature_name == "spectral_bandwidth":
            feature = librosa.feature.spectral_bandwidth(
                y=audio,
                sr=self.sample_rate,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
            )
        elif feature_name == "spectral_rolloff":
            feature = librosa.feature.spectral_rolloff(
                y=audio,
                sr=self.sample_rate,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
            )
        elif feature_name == "spectral_flatness":
            feature = librosa.feature.spectral_flatness(
                y=audio,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
            )
        else:
            raise ValueError(f"Unsupported scalar feature: {feature_name}")

        feature = np.nan_to_num(feature, nan=0.0, neginf=0.0, posinf=0.0)
        return feature.T.astype(np.float32)

    def extract_all_features(self, audio: np.ndarray) -> dict[str, np.ndarray]:
        """Extract MFCC, mel-spectrogram, and chroma features."""
        mfcc = self.extract_mfcc(audio)
        return {
            "mfcc": mfcc,
            "mfcc_delta": self.extract_mfcc_deltas(order=1, mfcc=mfcc),
            "mfcc_delta2": self.extract_mfcc_deltas(order=2, mfcc=mfcc),
            "mel_spectrogram": self.extract_mel_spectrogram(audio),
            "chroma": self.extract_chroma(audio),
            "spectral_contrast": self.extract_spectral_contrast(audio),
            "tonnetz": self.extract_tonnetz(audio),
            "rms": self.extract_scalar_feature(audio, "rms"),
            "zcr": self.extract_scalar_feature(audio, "zcr"),
            "spectral_centroid": self.extract_scalar_feature(audio, "spectral_centroid"),
            "spectral_bandwidth": self.extract_scalar_feature(audio, "spectral_bandwidth"),
            "spectral_rolloff": self.extract_scalar_feature(audio, "spectral_rolloff"),
            "spectral_flatness": self.extract_scalar_feature(audio, "spectral_flatness"),
        }

    def extract_summary_vector(self, audio: np.ndarray) -> np.ndarray:
        """Extract a fixed-length feature vector for classical ML baselines."""
        feats = self.extract_all_features(audio)
        summary_vectors = [
            self._summarize_feature(feats["mfcc"], include_extrema=True),
            self._summarize_feature(feats["mfcc_delta"]),
            self._summarize_feature(feats["mfcc_delta2"]),
            self._summarize_feature(feats["chroma"], include_extrema=True),
            self._summarize_feature(feats["mel_spectrogram"]),
            self._summarize_feature(feats["spectral_contrast"], include_extrema=True),
            self._summarize_feature(feats["tonnetz"], include_extrema=True),
            self._summarize_feature(feats["rms"], include_extrema=True),
            self._summarize_feature(feats["zcr"], include_extrema=True),
            self._summarize_feature(feats["spectral_centroid"], include_extrema=True),
            self._summarize_feature(feats["spectral_bandwidth"], include_extrema=True),
            self._summarize_feature(feats["spectral_rolloff"], include_extrema=True),
            self._summarize_feature(feats["spectral_flatness"], include_extrema=True),
        ]
        return np.concatenate(summary_vectors, axis=0).astype(np.float32)

    def extract_features_batch(self, audio_array: np.ndarray) -> dict[str, np.ndarray]:
        """Extract and pad feature sequences for a batch of audio clips."""
        mfcc_features = []
        mel_features = []
        chroma_features = []

        print("Extracting features...")
        for idx, audio in enumerate(audio_array, start=1):
            if idx % 500 == 0:
                print(f"Processed {idx}/{len(audio_array)} files...")

            features = self.extract_all_features(audio)
            mfcc_features.append(features["mfcc"])
            mel_features.append(features["mel_spectrogram"])
            chroma_features.append(features["chroma"])

        max_length = max(feature.shape[0] for feature in mfcc_features)
        mfcc_padded = []
        mel_padded = []
        chroma_padded = []

        for mfcc, mel, chroma in zip(mfcc_features, mel_features, chroma_features):
            mfcc_pad = np.pad(mfcc, ((0, max_length - mfcc.shape[0]), (0, 0)), mode="constant")
            mel_pad = np.pad(mel, ((0, max_length - mel.shape[0]), (0, 0)), mode="constant")
            chroma_pad = np.pad(chroma, ((0, max_length - chroma.shape[0]), (0, 0)), mode="constant")

            mfcc_padded.append(mfcc_pad)
            mel_padded.append(mel_pad)
            chroma_padded.append(chroma_pad)

        return {
            "mfcc": np.asarray(mfcc_padded, dtype=np.float32),
            "mel_spectrogram": np.asarray(mel_padded, dtype=np.float32),
            "chroma": np.asarray(chroma_padded, dtype=np.float32),
        }

    def normalize_features(self, features_dict: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Normalize feature tensors using StandardScaler."""
        normalized = {}

        for key, features in features_dict.items():
            original_shape = features.shape
            features_reshaped = features.reshape(-1, features.shape[-1])
            features_normalized = self.scaler.fit_transform(features_reshaped)
            normalized[key] = features_normalized.reshape(original_shape).astype(np.float32)

        return normalized

    def get_scaler(self) -> FeatureScaler:
        """Return the scaler used for classical feature normalization."""
        return self.scaler
