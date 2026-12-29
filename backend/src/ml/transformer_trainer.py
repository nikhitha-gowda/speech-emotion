"""Transfer-learning trainer for speech emotion recognition using Hugging Face audio models."""

from __future__ import annotations

import copy
import math
import os
import pickle
import random
import time

import numpy as np
import torch
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from torch.amp import GradScaler, autocast
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification, get_cosine_schedule_with_warmup

from backend.src.audio.preprocessing import AudioPreprocessor
from backend.src.core.config import (
    DATA_DIR,
    GRADIENT_CLIP_NORM,
    HF_FREEZE_FEATURE_ENCODER,
    HF_MAX_AUDIO_SECONDS,
    HF_PRETRAINED_MODEL_ID,
    HF_TARGET_SAMPLE_RATE,
    HF_UNFREEZE_LAST_N_LAYERS,
    INPUT_REPRESENTATION,
    MODELS_DIR,
    RANDOM_SEED,
    TEST_SPLIT,
    TRAIN_SPLIT,
    TRANSFORMER_EARLY_STOPPING_PATIENCE as EARLY_STOPPING_PATIENCE,
    TRANSFORMER_EVAL_BATCH_SIZE as EVAL_BATCH_SIZE,
    TRANSFORMER_LABEL_ENCODER_PATH as LABEL_ENCODER_PATH,
    TRANSFORMER_LABEL_SMOOTHING as LABEL_SMOOTHING,
    TRANSFORMER_MODEL_ARCHITECTURE as MODEL_ARCHITECTURE,
    TRANSFORMER_MODEL_DESCRIPTION as MODEL_DESCRIPTION,
    TRANSFORMER_MODEL_DISPLAY_NAME as MODEL_DISPLAY_NAME,
    TRANSFORMER_MODEL_METRICS_PATH as MODEL_METRICS_PATH,
    TRANSFORMER_MODEL_PATH as MODEL_PATH,
    TRANSFORMER_TRAIN_BATCH_SIZE as TRAIN_BATCH_SIZE,
    TRANSFORMER_TRAIN_EPOCHS as TRAIN_EPOCHS,
    TRANSFORMER_TRAIN_GRADIENT_ACCUMULATION_STEPS as TRAIN_GRADIENT_ACCUMULATION_STEPS,
    TRANSFORMER_TRAIN_LEARNING_RATE as TRAIN_LEARNING_RATE,
    TRANSFORMER_TRAIN_WARMUP_RATIO as TRAIN_WARMUP_RATIO,
    TRANSFORMER_TRAIN_WEIGHT_DECAY as TRAIN_WEIGHT_DECAY,
    VALIDATION_SPLIT,
)
from backend.src.core.metrics import build_split_metrics, save_evaluation_metrics


class RawAudioEmotionDataset(Dataset):
    """Load raw audio clips lazily for transformer fine-tuning."""

    def __init__(
        self,
        file_paths,
        labels,
        *,
        preprocessor: AudioPreprocessor,
        max_audio_seconds: int,
        training: bool,
    ) -> None:
        self.file_paths = list(file_paths)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.preprocessor = preprocessor
        self.max_samples = int(preprocessor.sample_rate * max_audio_seconds)
        self.training = training

    def __len__(self) -> int:
        return int(len(self.labels))

    def _clip_audio(self, audio: np.ndarray) -> np.ndarray:
        if audio.size <= self.max_samples:
            return audio
        if self.training:
            start = random.randint(0, audio.size - self.max_samples)
        else:
            start = (audio.size - self.max_samples) // 2
        return audio[start : start + self.max_samples]

    def _augment_audio(self, audio: np.ndarray) -> np.ndarray:
        if audio.size == 0:
            return audio

        augmented = audio.astype(np.float32, copy=True)
        if random.random() < 0.5:
            augmented *= np.float32(random.uniform(0.85, 1.15))

        if random.random() < 0.3:
            noise_scale = np.float32(random.uniform(0.001, 0.006))
            augmented += np.random.normal(0.0, noise_scale, size=augmented.shape).astype(np.float32)

        if random.random() < 0.25 and augmented.size > 8:
            max_shift = max(int(0.08 * augmented.size), 1)
            shift = random.randint(-max_shift, max_shift)
            augmented = np.roll(augmented, shift)
            if shift > 0:
                augmented[:shift] = 0.0
            elif shift < 0:
                augmented[shift:] = 0.0

        return np.clip(augmented, -1.0, 1.0)

    def __getitem__(self, index: int):
        file_path = self.file_paths[index]
        label = int(self.labels[index])

        audio = self.preprocessor.load_raw_audio(file_path)
        if audio is None:
            audio = np.zeros(self.preprocessor.sample_rate // 2, dtype=np.float32)
        else:
            audio = self.preprocessor.normalize_audio_array(audio)
            audio = self._clip_audio(audio)
            if self.training:
                audio = self._augment_audio(audio)

        if audio.size == 0:
            audio = np.zeros(self.preprocessor.sample_rate // 2, dtype=np.float32)

        return {"audio": audio.astype(np.float32), "label": label}


class AudioClassificationCollator:
    """Batch raw waveform arrays with a Hugging Face feature extractor."""

    def __init__(self, feature_extractor, sample_rate: int, max_audio_seconds: int) -> None:
        self.feature_extractor = feature_extractor
        self.sample_rate = int(sample_rate)
        self.max_length = int(sample_rate * max_audio_seconds)

    def __call__(self, batch):
        audio_list = [item["audio"] for item in batch]
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        encoded = self.feature_extractor(
            audio_list,
            sampling_rate=self.sample_rate,
            max_length=self.max_length,
            truncation=True,
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        encoded["labels"] = labels
        return encoded


def set_random_seed(seed: int = RANDOM_SEED) -> None:
    """Seed Python, NumPy, and Torch for repeatable training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_class_weights(y_train: np.ndarray, num_classes: int) -> np.ndarray:
    """Create normalized inverse-frequency class weights."""
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    counts = np.clip(counts, 1.0, None)
    inverse_frequency = counts.sum() / counts
    normalized = inverse_frequency / inverse_frequency.mean()
    return normalized.astype(np.float32)


def resolve_int_env(name: str, default: int, minimum: int = 1) -> int:
    """Resolve an integer override from the environment."""
    raw_value = os.environ.get(name, "").strip()
    if not raw_value:
        return int(default)
    return max(int(raw_value), minimum)


def count_trainable_parameters(model) -> tuple[int, int]:
    """Return total and trainable parameter counts."""
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return int(total), int(trainable)


def set_module_trainable(module, trainable: bool) -> None:
    """Toggle training on all parameters within a module."""
    if module is None:
        return
    if isinstance(module, torch.nn.Parameter):
        module.requires_grad = trainable
        return
    for parameter in module.parameters():
        parameter.requires_grad = trainable


def configure_trainable_layers(model) -> None:
    """Freeze most of the backbone and keep the classifier plus top layers trainable."""
    for parameter in model.parameters():
        parameter.requires_grad = False

    for module_name in ("projector", "classifier"):
        set_module_trainable(getattr(model, module_name, None), True)

    base_model = getattr(model, getattr(model, "base_model_prefix", ""), None)
    if base_model is None:
        base_model = getattr(model, "base_model", None)

    if base_model is None:
        return

    if HF_FREEZE_FEATURE_ENCODER and hasattr(model, "freeze_feature_encoder"):
        model.freeze_feature_encoder()
    elif HF_FREEZE_FEATURE_ENCODER and hasattr(base_model, "feature_extractor"):
        set_module_trainable(base_model.feature_extractor, False)

    encoder = getattr(base_model, "encoder", None)
    encoder_layers = getattr(encoder, "layers", None)
    if encoder_layers:
        for layer in encoder_layers[-HF_UNFREEZE_LAST_N_LAYERS:]:
            set_module_trainable(layer, True)

    for module_name in ("encoder", "masked_spec_embed", "feature_projection"):
        module = getattr(base_model, module_name, None)
        if module_name == "encoder" or module is None:
            continue
        set_module_trainable(module, True)

    if encoder is not None:
        set_module_trainable(getattr(encoder, "layer_norm", None), True)


def create_model_and_feature_extractor(label_names):
    """Load the pretrained backbone and adapt it to the local labels."""
    load_kwargs = {
        "num_labels": len(label_names),
        "label2id": {label: index for index, label in enumerate(label_names)},
        "id2label": {index: label for index, label in enumerate(label_names)},
        "ignore_mismatched_sizes": True,
    }
    try:
        feature_extractor = AutoFeatureExtractor.from_pretrained(
            HF_PRETRAINED_MODEL_ID,
            local_files_only=True,
        )
        model = AutoModelForAudioClassification.from_pretrained(
            HF_PRETRAINED_MODEL_ID,
            local_files_only=True,
            **load_kwargs,
        )
        print("Loaded pretrained backbone from local Hugging Face cache.")
    except Exception:
        print("Local Hugging Face cache is incomplete. Falling back to online download.")
        feature_extractor = AutoFeatureExtractor.from_pretrained(HF_PRETRAINED_MODEL_ID)
        model = AutoModelForAudioClassification.from_pretrained(
            HF_PRETRAINED_MODEL_ID,
            **load_kwargs,
        )
    model.config.problem_type = "single_label_classification"
    model.config.project_name = MODEL_DISPLAY_NAME
    model.config.project_description = MODEL_DESCRIPTION
    model.config.project_input_representation = INPUT_REPRESENTATION
    model.config.project_input_sample_rate = HF_TARGET_SAMPLE_RATE
    model.config.project_max_audio_seconds = HF_MAX_AUDIO_SECONDS
    model.config.project_pretrained_model_id = HF_PRETRAINED_MODEL_ID
    model.config.project_model_architecture = MODEL_ARCHITECTURE
    configure_trainable_layers(model)
    return model, feature_extractor


def move_batch_to_device(batch, device):
    """Move a collated feature-extractor batch to the selected device."""
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def build_amp_context(device):
    """Return the autocast context configuration for the current device."""
    if device.type == "cuda":
        return {"device_type": "cuda", "dtype": torch.float16, "enabled": True}
    return {"device_type": device.type, "enabled": False}


def train_one_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    device,
    criterion,
    gradient_accumulation_steps: int,
    scaler: GradScaler,
    *,
    epoch: int,
    total_epochs: int,
    progress_interval: int,
):
    """Run one fine-tuning epoch."""
    model.train()
    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    total_samples = 0
    total_correct = 0
    epoch_start = time.perf_counter()

    for step, batch in enumerate(loader, start=1):
        batch = move_batch_to_device(batch, device)
        labels = batch.pop("labels")
        with autocast(**build_amp_context(device)):
            outputs = model(**batch)
            logits = outputs.logits
            loss = criterion(logits, labels) / gradient_accumulation_steps
        scaler.scale(loss).backward()

        predictions = logits.argmax(dim=1)
        total_correct += (predictions == labels).sum().item()
        total_samples += labels.size(0)
        total_loss += loss.item() * labels.size(0) * gradient_accumulation_steps

        if step % gradient_accumulation_steps == 0 or step == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRADIENT_CLIP_NORM)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        if progress_interval and (step % progress_interval == 0 or step == len(loader)):
            elapsed_seconds = time.perf_counter() - epoch_start
            average_seconds_per_batch = elapsed_seconds / max(step, 1)
            remaining_batches = max(len(loader) - step, 0)
            eta_minutes = (average_seconds_per_batch * remaining_batches) / 60.0
            running_loss = total_loss / max(total_samples, 1)
            running_accuracy = total_correct / max(total_samples, 1)
            print(
                f"  Epoch {epoch}/{total_epochs} batch {step}/{len(loader)} "
                f"- loss={running_loss:.4f} acc={running_accuracy:.4f} "
                f"lr={scheduler.get_last_lr()[0]:.8f} eta={eta_minutes:.1f}m"
            )

    return (
        total_loss / max(total_samples, 1),
        total_correct / max(total_samples, 1),
    )


def evaluate_model(model, loader, criterion, device, *, stage_name: str | None = None, progress_interval: int = 0):
    """Evaluate the fine-tuned transformer model."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    true_labels = []
    predicted_labels = []
    probability_batches = []
    evaluation_start = time.perf_counter()

    with torch.no_grad():
        for step, batch in enumerate(loader, start=1):
            batch = move_batch_to_device(batch, device)
            labels = batch.pop("labels")
            with autocast(**build_amp_context(device)):
                outputs = model(**batch)
                logits = outputs.logits
                loss = criterion(logits, labels)
            probabilities = torch.softmax(logits, dim=1)
            predictions = probabilities.argmax(dim=1)

            total_loss += loss.item() * labels.size(0)
            total_samples += labels.size(0)
            true_labels.extend(labels.cpu().numpy().tolist())
            predicted_labels.extend(predictions.cpu().numpy().tolist())
            probability_batches.append(probabilities.cpu().numpy())

            if stage_name and progress_interval and (step % progress_interval == 0 or step == len(loader)):
                elapsed_seconds = time.perf_counter() - evaluation_start
                average_seconds_per_batch = elapsed_seconds / max(step, 1)
                remaining_batches = max(len(loader) - step, 0)
                eta_minutes = (average_seconds_per_batch * remaining_batches) / 60.0
                print(
                    f"  {stage_name} batch {step}/{len(loader)} "
                    f"- loss={total_loss / max(total_samples, 1):.4f} eta={eta_minutes:.1f}m"
                )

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


def save_transformer_artifacts(
    model,
    feature_extractor,
    label_encoder,
    *,
    train_batch_size: int,
    eval_batch_size: int,
    gradient_accumulation_steps: int,
    epochs_trained: int,
    best_validation_macro_f1: float,
    device,
) -> dict:
    """Save the local fine-tuned checkpoint and metadata."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MODEL_PATH)
    feature_extractor.save_pretrained(MODEL_PATH)
    with LABEL_ENCODER_PATH.open("wb") as label_encoder_file:
        pickle.dump(label_encoder, label_encoder_file)

    return {
        "model_metadata": {
            "name": MODEL_PATH.name,
            "display_name": MODEL_DISPLAY_NAME,
            "description": MODEL_DESCRIPTION,
            "architecture": MODEL_ARCHITECTURE,
            "parameters": {
                "pretrained_model_id": HF_PRETRAINED_MODEL_ID,
                "train_batch_size": int(train_batch_size),
                "eval_batch_size": int(eval_batch_size),
                "gradient_accumulation_steps": int(gradient_accumulation_steps),
                "learning_rate": float(TRAIN_LEARNING_RATE),
                "weight_decay": float(TRAIN_WEIGHT_DECAY),
                "epochs": int(epochs_trained),
                "label_smoothing": float(LABEL_SMOOTHING),
                "freeze_feature_encoder": bool(HF_FREEZE_FEATURE_ENCODER),
                "unfreeze_last_n_layers": int(HF_UNFREEZE_LAST_N_LAYERS),
                "best_validation_macro_f1": float(best_validation_macro_f1),
                "device": str(device),
            },
        },
        "feature_config": {
            "sample_rate": HF_TARGET_SAMPLE_RATE,
            "duration_seconds": HF_MAX_AUDIO_SECONDS,
            "input_representation": "raw_waveform_transformer",
            "backbone_model_id": HF_PRETRAINED_MODEL_ID,
            "input_channels": 1,
        },
    }


def main() -> None:
    """Fine-tune an emotion-pretrained Wav2Vec2 model on the local dataset."""
    if not np.isclose(TRAIN_SPLIT + VALIDATION_SPLIT + TEST_SPLIT, 1.0):
        raise ValueError("TRAIN_SPLIT, VALIDATION_SPLIT, and TEST_SPLIT must sum to 1.0")

    set_random_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    print("=" * 60)
    print("Speech Emotion Detection System - Transformer Fine-Tuning")
    print("=" * 60)

    train_epochs = resolve_int_env("SER_EPOCHS", TRAIN_EPOCHS)
    train_batch_size = resolve_int_env("SER_BATCH_SIZE", TRAIN_BATCH_SIZE)
    eval_batch_size = resolve_int_env("SER_EVAL_BATCH_SIZE", EVAL_BATCH_SIZE)
    gradient_accumulation_steps = resolve_int_env(
        "SER_GRADIENT_ACCUMULATION_STEPS",
        TRAIN_GRADIENT_ACCUMULATION_STEPS,
    )
    train_progress_interval = resolve_int_env("SER_PROGRESS_EVERY", 100)
    eval_progress_interval = resolve_int_env("SER_EVAL_PROGRESS_EVERY", 200)
    if train_epochs != TRAIN_EPOCHS:
        print(f"Epoch override enabled: {train_epochs}")
    if train_batch_size != TRAIN_BATCH_SIZE:
        print(f"Train batch size override enabled: {train_batch_size}")
    if eval_batch_size != EVAL_BATCH_SIZE:
        print(f"Eval batch size override enabled: {eval_batch_size}")
    if gradient_accumulation_steps != TRAIN_GRADIENT_ACCUMULATION_STEPS:
        print(f"Gradient accumulation override enabled: {gradient_accumulation_steps}")
    print(f"Training progress log interval: every {train_progress_interval} batches")
    print(f"Evaluation progress log interval: every {eval_progress_interval} batches")

    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Dataset directory not found: {DATA_DIR}")

    preprocessor = AudioPreprocessor(sample_rate=HF_TARGET_SAMPLE_RATE, duration=HF_MAX_AUDIO_SECONDS)

    print("\n[Step 1] Scanning dataset...")
    file_paths, y_encoded, y_labels = preprocessor.scan_dataset(DATA_DIR)
    label_names = preprocessor.get_label_encoder().classes_.tolist()

    sample_limit_raw = os.environ.get("SER_SAMPLE_LIMIT", "").strip()
    if sample_limit_raw:
        sample_limit = max(min(int(sample_limit_raw), len(file_paths)), len(label_names) * 2)
        if sample_limit < len(file_paths):
            subset_indices, _unused_indices, _subset_targets, _unused_targets = train_test_split(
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
            print(f"Using stratified subset: {len(file_paths)} samples")

    print("\n[Step 2] Splitting dataset...")
    holdout_ratio = VALIDATION_SPLIT + TEST_SPLIT
    train_paths, temp_paths, y_train, y_temp = train_test_split(
        file_paths,
        y_encoded,
        test_size=holdout_ratio,
        random_state=RANDOM_SEED,
        stratify=y_encoded,
    )
    val_paths, test_paths, y_val, y_test = train_test_split(
        temp_paths,
        y_temp,
        test_size=TEST_SPLIT / holdout_ratio,
        random_state=RANDOM_SEED,
        stratify=y_temp,
    )

    print(f"Training samples: {len(train_paths)}")
    print(f"Validation samples: {len(val_paths)}")
    print(f"Test samples: {len(test_paths)}")

    print("\n[Step 3] Loading pretrained backbone...")
    model, feature_extractor = create_model_and_feature_extractor(label_names)
    total_params, trainable_params = count_trainable_parameters(model)
    print(f"Backbone: {HF_PRETRAINED_MODEL_ID}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    collator = AudioClassificationCollator(
        feature_extractor=feature_extractor,
        sample_rate=HF_TARGET_SAMPLE_RATE,
        max_audio_seconds=HF_MAX_AUDIO_SECONDS,
    )
    train_dataset = RawAudioEmotionDataset(
        train_paths,
        y_train,
        preprocessor=preprocessor,
        max_audio_seconds=HF_MAX_AUDIO_SECONDS,
        training=True,
    )
    val_dataset = RawAudioEmotionDataset(
        val_paths,
        y_val,
        preprocessor=preprocessor,
        max_audio_seconds=HF_MAX_AUDIO_SECONDS,
        training=False,
    )
    test_dataset = RawAudioEmotionDataset(
        test_paths,
        y_test,
        preprocessor=preprocessor,
        max_audio_seconds=HF_MAX_AUDIO_SECONDS,
        training=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collator,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collator,
    )

    print("\n[Step 4] Fine-tuning...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
        print(f"CUDA build: {torch.version.cuda}")
    else:
        print("CUDA not available in the active PyTorch runtime; training will run on CPU.")

    class_weights = build_class_weights(y_train, len(label_names))
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor, label_smoothing=LABEL_SMOOTHING)
    scaler = GradScaler("cuda", enabled=device.type == "cuda")

    optimizer = AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=TRAIN_LEARNING_RATE,
        weight_decay=TRAIN_WEIGHT_DECAY,
    )
    steps_per_epoch = max(math.ceil(len(train_loader) / gradient_accumulation_steps), 1)
    total_optimizer_steps = steps_per_epoch * train_epochs
    warmup_steps = int(total_optimizer_steps * TRAIN_WARMUP_RATIO)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optimizer_steps,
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
            criterion,
            gradient_accumulation_steps,
            scaler,
            epoch=epoch,
            total_epochs=train_epochs,
            progress_interval=train_progress_interval,
        )
        val_loss, y_val_eval, val_pred, _val_probabilities = evaluate_model(
            model,
            val_loader,
            criterion,
            device,
            stage_name="Validation",
            progress_interval=eval_progress_interval,
        )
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
        print(f"  Learning Rate: {scheduler.get_last_lr()[0]:.8f}")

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

    print("\n[Step 5] Evaluating best checkpoint...")
    val_loss, y_val_eval, val_pred, _val_probabilities = evaluate_model(
        model,
        val_loader,
        criterion,
        device,
        stage_name="Validation",
        progress_interval=eval_progress_interval,
    )
    test_loss, y_test_eval, test_pred, _test_probabilities = evaluate_model(
        model,
        test_loader,
        criterion,
        device,
        stage_name="Test",
        progress_interval=eval_progress_interval,
    )
    validation_metrics = build_split_metrics(y_val_eval, val_pred)
    test_metrics = build_split_metrics(y_test_eval, test_pred)

    print(f"\nValidation Accuracy: {validation_metrics['accuracy']:.4f}")
    print(f"Validation Macro F1: {validation_metrics['macro_f1']:.4f}")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Macro Precision: {test_metrics['macro_precision']:.4f}")
    print(f"Macro Recall: {test_metrics['macro_recall']:.4f}")
    print(f"Macro F1: {test_metrics['macro_f1']:.4f}")
    print(f"Balanced Accuracy: {test_metrics['balanced_accuracy']:.4f}")
    print("\nClassification report:\n")
    print(
        classification_report(
            y_test_eval,
            test_pred,
            labels=list(range(len(label_names))),
            target_names=label_names,
            zero_division=0,
        )
    )

    print("\n[Step 6] Saving model artifacts...")
    checkpoint = save_transformer_artifacts(
        model=model,
        feature_extractor=feature_extractor,
        label_encoder=preprocessor.get_label_encoder(),
        train_batch_size=train_batch_size,
        eval_batch_size=eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        epochs_trained=epochs_trained,
        best_validation_macro_f1=best_val_macro_f1,
        device=device,
    )
    metrics_payload = save_evaluation_metrics(
        metrics_path=MODEL_METRICS_PATH,
        y_labels=y_labels,
        label_names=label_names,
        X_train=train_paths,
        X_val=val_paths,
        X_test=test_paths,
        y_val=y_val_eval,
        val_pred=val_pred,
        y_test=y_test_eval,
        test_pred=test_pred,
        checkpoint=checkpoint,
        training_history=training_history,
        class_weights=class_weights.tolist(),
    )

    print(f"Model saved to: {MODEL_PATH}")
    print(f"Metrics saved to: {MODEL_METRICS_PATH}")
    print(
        "Saved test metrics summary: "
        f"accuracy={metrics_payload['test_metrics']['accuracy']:.4f}, "
        f"macro_f1={metrics_payload['test_metrics']['macro_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
