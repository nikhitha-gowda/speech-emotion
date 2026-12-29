"""Audio loading, normalization, and dataset preparation."""

from __future__ import annotations

import warnings
from pathlib import Path

import librosa
import numpy as np

from backend.src.core.config import TRAIN_AUDIO_EXTENSIONS

warnings.filterwarnings("ignore", module="librosa")


class LabelEncoder:
    """Small label encoder with sklearn-compatible sorted class ordering."""

    def __init__(self) -> None:
        self.classes_ = np.asarray([], dtype=str)

    def fit_transform(self, labels: np.ndarray) -> np.ndarray:
        self.classes_, encoded = np.unique(np.asarray(labels), return_inverse=True)
        return encoded

    def inverse_transform(self, indices: list[int] | np.ndarray) -> np.ndarray:
        return self.classes_[np.asarray(indices, dtype=np.int64)]


class AudioPreprocessor:
    """Load audio clips and prepare fixed-length signals for training or inference."""

    def __init__(
        self,
        sample_rate: int = 22050,
        duration: int = 3,
        n_mfcc: int = 13,
        trim_silence: bool = True,
    ) -> None:
        self.sample_rate = sample_rate
        self.duration = duration
        self.n_mfcc = n_mfcc
        self.trim_silence = trim_silence
        self.max_length = int(sample_rate * duration)
        self.label_encoder = LabelEncoder()
        self.emotion_map = {
            "ANG": "angry",
            "DIS": "disgust",
            "FEA": "fear",
            "HAP": "happy",
            "NEU": "neutral",
            "SAD": "sad",
        }

    def _trim_and_normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """Trim silence and normalize an audio array without enforcing a fixed length."""
        audio = np.asarray(audio, dtype=np.float32).flatten()
        if audio.size == 0:
            return np.zeros(0, dtype=np.float32)

        if self.trim_silence:
            audio, _ = librosa.effects.trim(audio, top_db=25)
            if audio.size == 0:
                return np.zeros(0, dtype=np.float32)

        audio = librosa.util.normalize(audio)
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
        return audio.astype(np.float32)

    def normalize_audio_array(self, audio: np.ndarray) -> np.ndarray:
        """Public wrapper for trimming and normalization without fixed-length padding."""
        return self._trim_and_normalize_audio(audio)

    def extract_emotion_from_filename(self, filename: str) -> str:
        """Extract the emotion code embedded in a dataset filename."""
        parts = Path(filename).stem.upper().split("_")
        for part in parts:
            emotion = self.emotion_map.get(part)
            if emotion is not None:
                return emotion
        raise ValueError(f"Emotion code not found in filename: {filename}")

    def prepare_audio_array(self, audio: np.ndarray) -> np.ndarray:
        """Normalize, trim, and pad any audio array into the model's fixed input size."""
        audio = self._trim_and_normalize_audio(audio)
        if audio.size == 0:
            return np.zeros(self.max_length, dtype=np.float32)

        if len(audio) < self.max_length:
            audio = np.pad(audio, (0, self.max_length - len(audio)), mode="constant")
        else:
            audio = audio[: self.max_length]

        return audio.astype(np.float32)

    def load_raw_audio(self, file_path) -> np.ndarray | None:
        """Load an audio file at the configured sample rate without padding or truncation."""
        try:
            audio, _ = librosa.load(file_path, sr=self.sample_rate, mono=True)
        except Exception as exc:
            print(f"Error loading audio {file_path}: {exc}")
            return None

        return np.asarray(audio, dtype=np.float32)

    def load_audio(self, file_path) -> np.ndarray | None:
        """Load and preprocess an audio file."""
        audio = self.load_raw_audio(file_path)
        if audio is None:
            return None

        return self.prepare_audio_array(audio)

    def split_audio_segments(self, audio: np.ndarray, overlap_ratio: float = 0.5) -> tuple[list[np.ndarray], float]:
        """Split an audio array into overlapping fixed-size segments for inference."""
        normalized_audio = self._trim_and_normalize_audio(audio)
        trimmed_duration_seconds = float(normalized_audio.size / self.sample_rate)

        if normalized_audio.size == 0:
            return [np.zeros(self.max_length, dtype=np.float32)], 0.0

        if normalized_audio.size <= self.max_length:
            return [self.prepare_audio_array(normalized_audio)], trimmed_duration_seconds

        overlap_ratio = float(np.clip(overlap_ratio, 0.0, 0.95))
        step = max(int(self.max_length * (1.0 - overlap_ratio)), 1)
        last_start = max(normalized_audio.size - self.max_length, 0)
        start_positions = list(range(0, last_start + 1, step))

        if not start_positions or start_positions[-1] != last_start:
            start_positions.append(last_start)

        segments: list[np.ndarray] = []
        for start in start_positions:
            segment = normalized_audio[start : start + self.max_length]
            prepared_segment = self.prepare_audio_array(segment)
            if np.any(np.abs(prepared_segment) > 1e-4):
                segments.append(prepared_segment)

        if not segments:
            segments.append(self.prepare_audio_array(normalized_audio))

        return segments, trimmed_duration_seconds

    def list_audio_files(self, data_dir) -> list[Path]:
        """Return supported dataset files recursively from the dataset directory."""
        data_dir = Path(data_dir)
        return sorted(
            path
            for path in data_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in TRAIN_AUDIO_EXTENSIONS
        )

    def scan_dataset(self, data_dir):
        """Collect dataset file paths and labels without loading audio into memory."""
        file_paths: list[Path] = []
        labels: list[str] = []

        audio_files = self.list_audio_files(data_dir)
        if not audio_files:
            raise FileNotFoundError(f"No supported audio files found in {Path(data_dir).resolve()}")

        print(f"Scanning {len(audio_files)} audio files...")

        skipped_count = 0
        for idx, file_path in enumerate(audio_files, start=1):
            if idx % 500 == 0:
                print(f"Scanned {idx}/{len(audio_files)} files...")

            try:
                emotion = self.extract_emotion_from_filename(file_path.name)
            except ValueError as exc:
                skipped_count += 1
                print(f"Skipping file with unknown label: {file_path.name} ({exc})")
                continue

            file_paths.append(file_path)
            labels.append(emotion)

        if not file_paths:
            raise RuntimeError("No valid dataset entries were found.")

        label_array = np.asarray(labels)
        y_encoded = self.label_encoder.fit_transform(label_array).astype(np.int64)

        print("\nDataset scan completed!")
        print(f"Total entries: {len(file_paths)}")
        print(f"Emotions: {np.unique(label_array)}")
        if skipped_count:
            print(f"Skipped unlabeled files: {skipped_count}")
        print("Label distribution:")
        for emotion in np.unique(label_array):
            count = int(np.sum(label_array == emotion))
            print(f"  {emotion}: {count}")

        return file_paths, y_encoded, label_array

    def load_dataset(self, data_dir):
        """Load the dataset and encode class labels."""
        X: list[np.ndarray] = []
        y: list[str] = []
        filenames: list[str] = []

        audio_files = self.list_audio_files(data_dir)
        if not audio_files:
            raise FileNotFoundError(f"No supported audio files found in {Path(data_dir).resolve()}")

        print(f"Loading {len(audio_files)} audio files...")

        skipped_count = 0
        for idx, file_path in enumerate(audio_files, start=1):
            if idx % 500 == 0:
                print(f"Processed {idx}/{len(audio_files)} files...")

            try:
                emotion = self.extract_emotion_from_filename(file_path.name)
            except ValueError as exc:
                skipped_count += 1
                print(f"Skipping file with unknown label: {file_path.name} ({exc})")
                continue

            audio = self.load_audio(file_path)
            if audio is None:
                continue

            X.append(audio)
            y.append(emotion)
            filenames.append(file_path.name)

        if not X:
            raise RuntimeError("No valid audio samples were loaded from the dataset.")

        X_array = np.stack(X).astype(np.float32)
        y_array = np.asarray(y)
        y_encoded = self.label_encoder.fit_transform(y_array).astype(np.int64)

        print("\nDataset loaded successfully!")
        print(f"Total samples: {len(X_array)}")
        print(f"Audio shape: {X_array.shape}")
        print(f"Emotions: {np.unique(y_array)}")
        if skipped_count:
            print(f"Skipped unlabeled files: {skipped_count}")
        print("Label distribution:")
        for emotion in np.unique(y_array):
            count = int(np.sum(y_array == emotion))
            print(f"  {emotion}: {count}")

        return X_array, y_encoded, y_array, filenames

    def get_label_encoder(self) -> LabelEncoder:
        """Return the fitted label encoder."""
        return self.label_encoder
