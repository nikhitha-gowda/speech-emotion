"""Training entrypoint for the speech emotion classifier."""

from __future__ import annotations

import copy
import hashlib
import os
import pickle
import random

import numpy as np
import torch
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from torch.amp import GradScaler, autocast
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from backend.src.audio.features import FeatureExtractor
from backend.src.audio.preprocessing import AudioPreprocessor
from backend.src.core.config import (
    DATA_DIR,
    DEFAULT_MODEL_NAME,
    DURATION_SECONDS,
    EARLY_STOPPING_PATIENCE,
    ENABLE_CLASSICAL_ENSEMBLE,
    FEATURE_CACHE_DIR,
    GRADIENT_CLIP_NORM,
    HOP_LENGTH,
    INPUT_REPRESENTATION,
    LABEL_ENCODER_PATH,
    LABEL_SMOOTHING,
    MIXUP_ALPHA,
    MIXUP_PROBABILITY,
    MODEL_ARCHITECTURE,
    MODEL_DESCRIPTION,
    MODEL_DISPLAY_NAME,
    MODEL_METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    N_FFT,
    N_MELS,
    N_MFCC,
    RANDOM_SEED,
    SAMPLE_RATE,
    TEST_SPLIT,
    TRAIN_BATCH_SIZE,
    TRAIN_EPOCHS,
    TRAIN_LEARNING_RATE,
    TRAIN_SPLIT,
    TRAIN_WEIGHT_DECAY,
    VALIDATION_SPLIT,
)
from backend.src.core.metrics import build_split_metrics, save_evaluation_metrics
from backend.src.ml.datasets import SpectrogramDataset
from backend.src.ml.ensemble import (
    combine_probability_sets,
    derive_ensemble_weights,
    predict_component_probabilities,
    score_component,
    train_classical_components,
)
from backend.src.ml.model import create_classifier, normalize_model_architecture


def set_random_seed(seed: int = RANDOM_SEED) -> None:
    """Seed Python, NumPy, and Torch for repeatable training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_class_weights(y_train: np.ndarray, num_classes: int) -> np.ndarray:
    """Create normalized inverse-frequency class weights."""
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    counts = np.clip(counts, 1.0, None)
    inverse_frequency = counts.sum() / counts
    normalized = inverse_frequency / inverse_frequency.mean()
    return normalized.astype(np.float32)


def get_env_flag(name: str, default: bool = False) -> bool:
    """Return a boolean flag from environment variables."""
    raw_value = os.environ.get(name, "").strip().lower()
    if not raw_value:
        return default
    return raw_value in {"1", "true", "yes", "on"}


def resolve_training_batch_size() -> int:
    """Allow batch size overrides without editing the config file."""
    raw_value = os.environ.get("SER_BATCH_SIZE", "").strip()
    if not raw_value:
        return TRAIN_BATCH_SIZE
    return max(int(raw_value), 1)


def build_feature_cache_key(file_paths, input_representation: str, include_summary_features: bool) -> str:
    """Create a stable cache key for the current dataset view and feature settings."""
    digest = hashlib.sha1()
    digest.update(DEFAULT_MODEL_NAME.encode("utf-8"))
    digest.update(input_representation.encode("utf-8"))
    digest.update(str(bool(include_summary_features)).encode("utf-8"))
    digest.update(str(SAMPLE_RATE).encode("utf-8"))
    digest.update(str(DURATION_SECONDS).encode("utf-8"))
    digest.update(str(N_MELS).encode("utf-8"))
    digest.update(str(N_FFT).encode("utf-8"))
    digest.update(str(HOP_LENGTH).encode("utf-8"))
    digest.update(str(len(file_paths)).encode("utf-8"))
    for file_path in file_paths:
        digest.update(str(file_path).encode("utf-8"))
    return digest.hexdigest()[:16]


def get_feature_cache_paths(file_paths, input_representation: str, include_summary_features: bool):
    """Return cache file paths for spectrogram and summary features."""
    FEATURE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_key = build_feature_cache_key(file_paths, input_representation, include_summary_features)
    cache_stem = (
        f"{DEFAULT_MODEL_NAME}_sr{SAMPLE_RATE}_dur{DURATION_SECONDS}_{input_representation}_"
        f"mel{N_MELS}_fft{N_FFT}_hop{HOP_LENGTH}_{cache_key}"
    )
    spectrogram_path = FEATURE_CACHE_DIR / f"{cache_stem}_spectrograms.npy"
    summary_path = FEATURE_CACHE_DIR / f"{cache_stem}_summaries.npy"
    return spectrogram_path, summary_path


def write_numpy_cache(cache_path, values: np.ndarray) -> np.ndarray:
    """Write a cache atomically and reopen it as a memory-mapped array."""
    temp_path = cache_path.with_name(f"{cache_path.name}.tmp")
    with temp_path.open("wb") as cache_file:
        np.save(cache_file, values)
    temp_path.replace(cache_path)
    return np.load(cache_path, mmap_mode="r")


def extract_spectrograms(
    audio_batches: np.ndarray,
    feature_extractor: FeatureExtractor,
    input_representation: str,
) -> np.ndarray:
    """Convert raw audio clips into model-ready spectrogram tensors."""
    spectrograms = []
    for index, audio in enumerate(audio_batches, start=1):
        if index % 500 == 0:
            print(f"Spectrogramized {index}/{len(audio_batches)} files...")
        spectrograms.append(feature_extractor.extract_model_input(audio, representation=input_representation))
    return np.asarray(spectrograms, dtype=np.float32)


def infer_feature_shapes(
    file_paths,
    preprocessor: AudioPreprocessor,
    feature_extractor: FeatureExtractor,
    input_representation: str,
    include_summary_features: bool,
):
    """Infer cached feature shapes from the first readable audio file."""
    for file_path in file_paths:
        audio = preprocessor.load_audio(file_path)
        if audio is None:
            continue
        spectrogram_shape = feature_extractor.extract_model_input(audio, representation=input_representation).shape
        summary_shape = (
            feature_extractor.extract_summary_vector(audio).shape
            if include_summary_features
            else None
        )
        return spectrogram_shape, summary_shape
    raise RuntimeError("Could not infer feature shapes from the dataset")


def build_feature_caches(
    file_paths,
    preprocessor: AudioPreprocessor,
    feature_extractor: FeatureExtractor,
    input_representation: str,
    include_summary_features: bool,
):
    """Precompute compact features and reuse disk caches across runs."""
    spectrogram_cache_path, summary_cache_path = get_feature_cache_paths(
        file_paths,
        input_representation,
        include_summary_features,
    )
    if spectrogram_cache_path.exists() and (not include_summary_features or summary_cache_path.exists()):
        try:
            print("\n[Step 2] Loading cached feature arrays...")
            spectrograms = np.load(spectrogram_cache_path, mmap_mode="r")
            summaries = (
                np.load(summary_cache_path, mmap_mode="r")
                if include_summary_features and summary_cache_path.exists()
                else None
            )
            print(f"Loaded spectrogram cache: {spectrogram_cache_path.name}")
            if summaries is not None:
                print(f"Loaded summary cache: {summary_cache_path.name}")
            return spectrograms, summaries
        except Exception as exc:
            print(f"Feature cache load failed, rebuilding cache from source audio: {exc}")

    spectrogram_shape, summary_shape = infer_feature_shapes(
        file_paths,
        preprocessor,
        feature_extractor,
        input_representation,
        include_summary_features,
    )
    print("\n[Step 2] Building compact in-memory feature arrays...")
    try:
        spectrograms = np.empty((len(file_paths), *spectrogram_shape), dtype=np.float16)
        summaries = (
            np.empty((len(file_paths), *summary_shape), dtype=np.float32)
            if include_summary_features
            else None
        )
    except MemoryError as exc:
        raise MemoryError(
            "Not enough RAM to build the feature arrays for training on this machine."
        ) from exc

    for index, file_path in enumerate(file_paths, start=1):
        if index % 250 == 0:
            print(f"Prepared features for {index}/{len(file_paths)} files...")

        audio = preprocessor.load_audio(file_path)
        if audio is None:
            raise RuntimeError(f"Failed to load audio while caching features: {file_path}")

        spectrograms[index - 1] = feature_extractor.extract_model_input(
            audio,
            representation=input_representation,
        ).astype(np.float16)
        if summaries is not None:
            summaries[index - 1] = feature_extractor.extract_summary_vector(audio).astype(np.float32)

    spectrograms = write_numpy_cache(spectrogram_cache_path, spectrograms)
    print(f"Saved spectrogram cache: {spectrogram_cache_path.name}")
    if summaries is not None:
        summaries = write_numpy_cache(summary_cache_path, summaries)
        print(f"Saved summary cache: {summary_cache_path.name}")

    return spectrograms, summaries


def create_data_loader(
    features,
    labels,
    batch_size: int,
    shuffle: bool,
    training: bool,
    indices: np.ndarray | None = None,
) -> DataLoader:
    """Create a torch DataLoader from numpy arrays."""
    dataset = SpectrogramDataset(features, labels, training=training, indices=indices)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=training and len(dataset) > batch_size,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def build_amp_context(device: torch.device) -> dict:
    """Return the autocast context for the current device."""
    if device.type == "cuda":
        return {"device_type": "cuda", "dtype": torch.float16, "enabled": True}
    return {"device_type": device.type, "enabled": False}


def prepare_batch_features(features: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Move features onto the target device with a GPU-friendly memory layout."""
    features = features.to(device, non_blocking=True)
    if device.type == "cuda":
        return features.contiguous(memory_format=torch.channels_last)
    return features


def build_smoothed_targets(labels: torch.Tensor, num_classes: int, smoothing: float) -> torch.Tensor:
    """Create smoothed one-hot targets for hard labels."""
    smooth_value = smoothing / max(num_classes - 1, 1)
    targets = torch.full(
        (labels.size(0), num_classes),
        fill_value=smooth_value,
        device=labels.device,
        dtype=torch.float32,
    )
    targets.scatter_(1, labels.unsqueeze(1), 1.0 - smoothing)
    return targets


def apply_mixup(features: torch.Tensor, labels: torch.Tensor, num_classes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Mix a batch of features and smoothed labels."""
    if MIXUP_ALPHA <= 0.0 or random.random() >= MIXUP_PROBABILITY:
        targets = build_smoothed_targets(labels, num_classes=num_classes, smoothing=LABEL_SMOOTHING)
        return features, targets

    lam = float(np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA))
    index = torch.randperm(features.size(0), device=features.device)
    mixed_features = lam * features + (1.0 - lam) * features[index]

    targets_a = build_smoothed_targets(labels, num_classes=num_classes, smoothing=LABEL_SMOOTHING)
    targets_b = build_smoothed_targets(labels[index], num_classes=num_classes, smoothing=LABEL_SMOOTHING)
    mixed_targets = lam * targets_a + (1.0 - lam) * targets_b
    return mixed_features, mixed_targets


def soft_target_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, class_weights: torch.Tensor) -> torch.Tensor:
    """Cross-entropy for probabilistic targets with optional class weighting."""
    log_probs = F.log_softmax(logits, dim=1)
    weighted_targets = targets * class_weights.unsqueeze(0)
    return -(weighted_targets * log_probs).sum(dim=1).mean()


def train_one_epoch(model, loader, optimizer, scheduler, device, class_weights, num_classes: int, scaler: GradScaler):
    """Run a single training epoch."""
    model.train()
    total_loss = 0.0
    total_samples = 0
    total_correct = 0

    for features, labels in loader:
        features = prepare_batch_features(features, device)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        features, soft_targets = apply_mixup(features, labels, num_classes=num_classes)
        with autocast(**build_amp_context(device)):
            logits = model(features)
            loss = soft_target_cross_entropy(logits, soft_targets, class_weights)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRADIENT_CLIP_NORM)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item() * labels.size(0)
        predictions = logits.argmax(dim=1)
        total_correct += (predictions == labels).sum().item()
        total_samples += labels.size(0)

    return (
        total_loss / max(total_samples, 1),
        total_correct / max(total_samples, 1),
    )


def evaluate_model(model, loader, criterion, device):
    """Evaluate the model and return loss plus labels/predictions."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    true_labels = []
    predicted_labels = []

    with torch.no_grad():
        for features, labels in loader:
            features = prepare_batch_features(features, device)
            labels = labels.to(device, non_blocking=True)

            with autocast(**build_amp_context(device)):
                logits = model(features)
                loss = criterion(logits, labels)
            predictions = logits.argmax(dim=1)

            total_loss += loss.item() * labels.size(0)
            total_samples += labels.size(0)
            true_labels.extend(labels.cpu().numpy().tolist())
            predicted_labels.extend(predictions.cpu().numpy().tolist())

    return (
        total_loss / max(total_samples, 1),
        np.asarray(true_labels, dtype=np.int64),
        np.asarray(predicted_labels, dtype=np.int64),
    )


def evaluate_model_with_probabilities(model, loader, criterion, device):
    """Evaluate the model and keep per-class probabilities for ensembling."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    true_labels = []
    predicted_labels = []
    probability_batches = []

    with torch.no_grad():
        for features, labels in loader:
            features = prepare_batch_features(features, device)
            labels = labels.to(device, non_blocking=True)

            with autocast(**build_amp_context(device)):
                logits = model(features)
                loss = criterion(logits, labels)
            probabilities = torch.softmax(logits, dim=1)
            predictions = probabilities.argmax(dim=1)

            total_loss += loss.item() * labels.size(0)
            total_samples += labels.size(0)
            true_labels.extend(labels.cpu().numpy().tolist())
            predicted_labels.extend(predictions.cpu().numpy().tolist())
            probability_batches.append(probabilities.cpu().numpy())

    probabilities = (
        np.concatenate(probability_batches, axis=0).astype(np.float32)
        if probability_batches
        else np.zeros((0, 0), dtype=np.float32)
    )
    return (
        total_loss / max(total_samples, 1),
        np.asarray(true_labels, dtype=np.int64),
        np.asarray(predicted_labels, dtype=np.int64),
        probabilities,
    )


def save_model_checkpoint(
    model,
    label_names,
    input_shape,
    device,
    batch_size,
    epochs_trained,
    best_validation_macro_f1,
    input_representation,
    classical_components=None,
    ensemble_weights=None,
):
    """Persist the trained checkpoint and metadata."""
    normalized_architecture = normalize_model_architecture(MODEL_ARCHITECTURE)
    component_names = ["deep_model"]
    display_name = MODEL_DISPLAY_NAME
    description = MODEL_DESCRIPTION
    if classical_components:
        component_names.extend(sorted(classical_components))
        display_name = MODEL_DISPLAY_NAME
        description = (
            "Validation-weighted fusion of the CNN-BiGRU attention spectrogram model and "
            "classical summary-feature classifiers for more stable speech-emotion predictions"
        )
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "num_classes": int(len(label_names)),
        "model_metadata": {
            "name": DEFAULT_MODEL_NAME,
            "display_name": display_name,
            "description": description,
            "architecture": normalized_architecture,
            "ensemble_enabled": bool(classical_components),
            "ensemble_method": (
                "validation_weighted_probability_average" if classical_components else "deep_model_only"
            ),
            "ensemble_components": component_names,
            "parameters": {
                "epochs_trained": int(epochs_trained),
                "batch_size": int(batch_size),
                "learning_rate": float(TRAIN_LEARNING_RATE),
                "weight_decay": float(TRAIN_WEIGHT_DECAY),
                "early_stopping_patience": int(EARLY_STOPPING_PATIENCE),
                "label_smoothing": float(LABEL_SMOOTHING),
                "input_shape": [int(value) for value in input_shape],
                "best_validation_macro_f1": float(best_validation_macro_f1),
                "device": str(device),
            },
        },
        "feature_config": {
            "sample_rate": SAMPLE_RATE,
            "duration_seconds": DURATION_SECONDS,
            "n_mels": N_MELS,
            "n_fft": N_FFT,
            "hop_length": HOP_LENGTH,
            "input_representation": input_representation,
            "input_channels": int(input_shape[0]),
        },
        "labels": label_names,
    }
    if classical_components:
        checkpoint["classical_ensemble"] = {
            "models": classical_components,
            "weights": dict(ensemble_weights or {}),
        }
    torch.save(checkpoint, MODEL_PATH)
    return checkpoint


def main():
    """Main training function."""
    if not np.isclose(TRAIN_SPLIT + VALIDATION_SPLIT + TEST_SPLIT, 1.0):
        raise ValueError("TRAIN_SPLIT, VALIDATION_SPLIT, and TEST_SPLIT must sum to 1.0")

    set_random_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    print("=" * 60)
    print("Speech Emotion Detection System - Training")
    print("=" * 60)

    train_epochs = TRAIN_EPOCHS
    train_batch_size = resolve_training_batch_size()
    use_classical_ensemble = get_env_flag("SER_ENABLE_CLASSICAL_ENSEMBLE", ENABLE_CLASSICAL_ENSEMBLE)
    train_epochs_raw = os.environ.get("SER_EPOCHS", "").strip()
    if train_epochs_raw:
        train_epochs = max(int(train_epochs_raw), 1)
        print(f"Epoch override enabled: {train_epochs}")
    if train_batch_size != TRAIN_BATCH_SIZE:
        print(f"Batch size override enabled: {train_batch_size}")
    if use_classical_ensemble != ENABLE_CLASSICAL_ENSEMBLE:
        print(f"Classical ensemble override enabled: {use_classical_ensemble}")

    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Dataset directory not found: {DATA_DIR}")

    print("\n[Step 1] Scanning dataset...")
    preprocessor = AudioPreprocessor(sample_rate=SAMPLE_RATE, duration=DURATION_SECONDS)
    file_paths, y_encoded, y_labels = preprocessor.scan_dataset(DATA_DIR)
    label_names = preprocessor.get_label_encoder().classes_.tolist()

    sample_limit_raw = os.environ.get("SER_SAMPLE_LIMIT", "").strip()
    if sample_limit_raw:
        sample_limit = max(min(int(sample_limit_raw), len(file_paths)), len(label_names) * 2)
        if sample_limit < len(file_paths):
            subset_indices, _unused_indices, subset_targets, _unused_targets = train_test_split(
                np.arange(len(file_paths), dtype=np.int64),
                y_encoded,
                train_size=sample_limit,
                random_state=RANDOM_SEED,
                stratify=y_encoded,
            )
            subset_indices = np.sort(subset_indices)
            file_paths = [file_paths[index] for index in subset_indices]
            y_encoded = y_encoded[subset_indices]
            y_labels = y_labels[subset_indices]
            print(f"Using fast stratified subset: {len(file_paths)} samples")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with LABEL_ENCODER_PATH.open("wb") as label_encoder_file:
        pickle.dump(preprocessor.get_label_encoder(), label_encoder_file)

    feature_extractor = FeatureExtractor(
        sample_rate=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_mels=N_MELS,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )
    spectrogram_features, summary_features = build_feature_caches(
        file_paths,
        preprocessor,
        feature_extractor,
        INPUT_REPRESENTATION,
        include_summary_features=use_classical_ensemble,
    )

    print(f"\nModel input tensor shape: {spectrogram_features.shape}")
    if summary_features is not None:
        print(f"Summary feature shape: {summary_features.shape}")

    print("\n[Step 3] Splitting data...")
    holdout_ratio = VALIDATION_SPLIT + TEST_SPLIT
    all_indices = np.arange(len(y_encoded), dtype=np.int64)
    train_indices, temp_indices, y_train, y_temp = train_test_split(
        all_indices,
        y_encoded,
        test_size=holdout_ratio,
        random_state=RANDOM_SEED,
        stratify=y_encoded,
    )
    val_indices, test_indices, y_val, y_test = train_test_split(
        temp_indices,
        y_temp,
        test_size=TEST_SPLIT / holdout_ratio,
        random_state=RANDOM_SEED,
        stratify=y_temp,
    )
    X_train_summary = X_val_summary = X_test_summary = None
    if summary_features is not None:
        X_train_summary = np.asarray(summary_features[train_indices], dtype=np.float32)
        X_val_summary = np.asarray(summary_features[val_indices], dtype=np.float32)
        X_test_summary = np.asarray(summary_features[test_indices], dtype=np.float32)

    print(f"Training samples: {len(train_indices)}")
    print(f"Validation samples: {len(val_indices)}")
    print(f"Test samples: {len(test_indices)}")

    train_loader = create_data_loader(
        spectrogram_features,
        y_encoded,
        train_batch_size,
        shuffle=True,
        training=True,
        indices=train_indices,
    )
    val_loader = create_data_loader(
        spectrogram_features,
        y_encoded,
        train_batch_size,
        shuffle=False,
        training=False,
        indices=val_indices,
    )
    test_loader = create_data_loader(
        spectrogram_features,
        y_encoded,
        train_batch_size,
        shuffle=False,
        training=False,
        indices=test_indices,
    )

    print(f"\n[Step 4] Training deep-learning model ({MODEL_DISPLAY_NAME})...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
        print(f"CUDA build: {torch.version.cuda}")
    print(f"Input representation: {INPUT_REPRESENTATION}")

    model = create_classifier(
        num_classes=len(label_names),
        architecture=MODEL_ARCHITECTURE,
        input_channels=int(spectrogram_features.shape[1]),
    ).to(device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        model = model.to(memory_format=torch.channels_last)
    class_weights = build_class_weights(y_train, len(label_names))
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=TRAIN_LEARNING_RATE,
        weight_decay=TRAIN_WEIGHT_DECAY,
    )
    scaler = GradScaler("cuda", enabled=device.type == "cuda")
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=TRAIN_LEARNING_RATE,
        epochs=train_epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.1,
        anneal_strategy="cos",
        div_factor=20.0,
        final_div_factor=100.0,
    )

    best_state_dict = copy.deepcopy(model.state_dict())
    best_val_macro_f1 = -1.0
    epochs_without_improvement = 0
    epochs_trained = 0
    training_history = []

    for epoch in range(1, train_epochs + 1):
        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            device,
            class_weights_tensor,
            num_classes=len(label_names),
            scaler=scaler,
        )
        val_loss, y_val_eval, val_pred = evaluate_model(model, val_loader, criterion, device)
        val_metrics = build_split_metrics(y_val_eval, val_pred)
        epochs_trained = epoch
        training_history.append(
            {
                "epoch": int(epoch),
                "train_loss": float(train_loss),
                "train_accuracy": float(train_accuracy),
                "validation_loss": float(val_loss),
                "validation_accuracy": float(val_metrics["accuracy"]),
                "validation_macro_f1": float(val_metrics["macro_f1"]),
                "learning_rate": float(scheduler.get_last_lr()[0]),
            }
        )

        print(f"\nEpoch {epoch}/{train_epochs}")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Train Accuracy: {train_accuracy:.4f}")
        print(f"  Validation Loss: {val_loss:.4f}")
        print(f"  Validation Accuracy: {val_metrics['accuracy']:.4f}")
        print(f"  Validation Macro F1: {val_metrics['macro_f1']:.4f}")
        print(f"  Learning Rate: {scheduler.get_last_lr()[0]:.6f}")

        if val_metrics["macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = val_metrics["macro_f1"]
            best_state_dict = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                print("\nEarly stopping triggered.")
                break

    model.load_state_dict(best_state_dict)
    _, y_val_eval, val_pred, deep_val_probabilities = evaluate_model_with_probabilities(
        model,
        val_loader,
        criterion,
        device,
    )
    test_loss, y_test_eval, deep_test_predictions, deep_test_probabilities = evaluate_model_with_probabilities(
        model,
        test_loader,
        criterion,
        device,
    )
    deep_validation_metrics = build_split_metrics(y_val_eval, val_pred)
    deep_test_metrics = build_split_metrics(y_test_eval, deep_test_predictions)

    component_metrics = {
        "deep_model": {
            "validation": deep_validation_metrics,
            "test": deep_test_metrics,
        }
    }
    component_scores = {"deep_model": score_component(deep_validation_metrics)}
    validation_metrics = deep_validation_metrics
    test_metrics = deep_test_metrics
    ensemble_val_predictions = val_pred
    ensemble_test_predictions = deep_test_predictions
    ensemble_weights = None
    classical_models = None

    if use_classical_ensemble and X_train_summary is not None and X_val_summary is not None and X_test_summary is not None:
        print("\n[Step 5] Training classical ensemble components...")
        classical_bundle = train_classical_components(
            X_train_summary,
            y_train,
            X_val_summary,
            y_val_eval,
            random_state=RANDOM_SEED,
        )
        classical_val_probabilities = classical_bundle["validation_probabilities"]
        classical_test_probabilities = predict_component_probabilities(
            classical_bundle["models"],
            X_test_summary,
            num_classes=len(label_names),
        )

        for name, metrics in classical_bundle["component_metrics"].items():
            component_test_predictions = classical_test_probabilities[name].argmax(axis=1)
            component_test_metrics = build_split_metrics(y_test_eval, component_test_predictions)
            component_metrics[name] = {
                "validation": metrics,
                "test": component_test_metrics,
            }
            component_scores[name] = classical_bundle["component_scores"][name]

        ensemble_weights = derive_ensemble_weights(component_scores)

        validation_probability_sets = {
            "deep_model": deep_val_probabilities,
            **classical_val_probabilities,
        }
        test_probability_sets = {
            "deep_model": deep_test_probabilities,
            **classical_test_probabilities,
        }

        ensemble_val_probabilities = combine_probability_sets(validation_probability_sets, ensemble_weights)
        ensemble_test_probabilities = combine_probability_sets(test_probability_sets, ensemble_weights)
        ensemble_val_predictions = ensemble_val_probabilities.argmax(axis=1)
        ensemble_test_predictions = ensemble_test_probabilities.argmax(axis=1)

        validation_metrics = build_split_metrics(y_val_eval, ensemble_val_predictions)
        test_metrics = build_split_metrics(y_test_eval, ensemble_test_predictions)

        component_metrics["hybrid_ensemble"] = {
            "validation": validation_metrics,
            "test": test_metrics,
        }
        classical_models = classical_bundle["models"]

    print("\n[Step 6] Evaluating fused hybrid model...")
    print("\nValidation component summary:")
    for name, metrics in component_metrics.items():
        print(
            f"  {name}: accuracy={metrics['validation']['accuracy']:.4f}, "
            f"macro_f1={metrics['validation']['macro_f1']:.4f}"
        )
    if ensemble_weights:
        print("\nValidation-selected ensemble weights:")
        for name, weight in sorted(ensemble_weights.items(), key=lambda item: item[1], reverse=True):
            print(f"  {name}: {weight:.4f}")
    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Validation Accuracy: {validation_metrics['accuracy']:.4f}")
    print(f"Validation Macro F1: {validation_metrics['macro_f1']:.4f}")
    print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Macro Precision: {test_metrics['macro_precision']:.4f}")
    print(f"Macro Recall: {test_metrics['macro_recall']:.4f}")
    print(f"Macro F1: {test_metrics['macro_f1']:.4f}")
    print(f"Balanced Accuracy: {test_metrics['balanced_accuracy']:.4f}")
    print("\nClassification report:\n")
    print(
        classification_report(
            y_test_eval,
            ensemble_test_predictions,
            labels=list(range(len(label_names))),
            target_names=label_names,
            zero_division=0,
        )
    )

    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print("=" * 60)

    checkpoint = save_model_checkpoint(
        model=model,
        label_names=label_names,
        input_shape=spectrogram_features.shape[1:],
        device=device,
        batch_size=train_batch_size,
        epochs_trained=epochs_trained,
        best_validation_macro_f1=best_val_macro_f1,
        input_representation=INPUT_REPRESENTATION,
        classical_components=classical_models,
        ensemble_weights=ensemble_weights,
    )
    print(f"\nModel saved to: {MODEL_PATH}")

    metrics_payload = save_evaluation_metrics(
        metrics_path=MODEL_METRICS_PATH,
        y_labels=y_labels,
        label_names=label_names,
        X_train=train_indices,
        X_val=val_indices,
        X_test=test_indices,
        y_val=y_val_eval,
        val_pred=ensemble_val_predictions,
        y_test=y_test_eval,
        test_pred=ensemble_test_predictions,
        checkpoint=checkpoint,
        training_history=training_history,
        class_weights=class_weights.tolist(),
        component_metrics=component_metrics,
        ensemble_weights=ensemble_weights,
    )
    print(f"Metrics saved to: {MODEL_METRICS_PATH}")
    print(
        "Saved test metrics summary: "
        f"accuracy={metrics_payload['test_metrics']['accuracy']:.4f}, "
        f"macro_f1={metrics_payload['test_metrics']['macro_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
