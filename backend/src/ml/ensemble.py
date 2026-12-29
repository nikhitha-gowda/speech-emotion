"""Hybrid ensemble helpers for speech emotion classification."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from backend.src.core.metrics import build_split_metrics


def extract_summary_vectors(audio_batches, feature_extractor) -> np.ndarray:
    """Extract one fixed-length summary feature vector per audio clip."""
    summary_vectors = []
    total = len(audio_batches)

    for index, audio in enumerate(audio_batches, start=1):
        if index % 500 == 0:
            print(f"Summary-vectorized {index}/{total} files...")
        summary_vectors.append(feature_extractor.extract_summary_vector(audio))

    return np.asarray(summary_vectors, dtype=np.float32)


def create_classical_model_specs(random_state: int) -> dict[str, Any]:
    """Create a diverse set of classical classifiers for soft-voting."""
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=220,
            max_features="sqrt",
            min_samples_split=4,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=320,
            max_features="sqrt",
            min_samples_split=3,
            min_samples_leaf=1,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "svm_rbf": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    SVC(
                        kernel="rbf",
                        C=12.0,
                        gamma="scale",
                        class_weight="balanced",
                        probability=True,
                        cache_size=512,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "logistic_regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=2.0,
                        max_iter=2500,
                        class_weight="balanced",
                        multi_class="multinomial",
                        solver="lbfgs",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def align_class_probabilities(probabilities: np.ndarray, classes, num_classes: int) -> np.ndarray:
    """Align model probabilities to the common numeric label order."""
    probabilities = np.asarray(probabilities, dtype=np.float32)
    aligned = np.zeros((probabilities.shape[0], num_classes), dtype=np.float32)

    for source_index, class_id in enumerate(np.asarray(classes, dtype=np.int64)):
        aligned[:, int(class_id)] = probabilities[:, source_index]

    return aligned


def get_model_classes(model) -> np.ndarray:
    """Return fitted class ids for plain estimators or sklearn pipelines."""
    classes = getattr(model, "classes_", None)
    if classes is not None:
        return np.asarray(classes, dtype=np.int64)

    if hasattr(model, "named_steps") and "classifier" in model.named_steps:
        classes = getattr(model.named_steps["classifier"], "classes_", None)
        if classes is not None:
            return np.asarray(classes, dtype=np.int64)

    raise AttributeError(f"Could not determine fitted classes for model: {type(model).__name__}")


def predict_component_probabilities(models: dict[str, Any], features: np.ndarray, num_classes: int) -> dict[str, np.ndarray]:
    """Return aligned class probabilities for every classical component."""
    probability_sets: dict[str, np.ndarray] = {}

    for name, model in models.items():
        raw_probabilities = model.predict_proba(features)
        probability_sets[name] = align_class_probabilities(raw_probabilities, get_model_classes(model), num_classes)

    return probability_sets


def score_component(metrics: dict[str, float]) -> float:
    """Blend accuracy and macro F1 so fusion weights reflect both."""
    return float((0.6 * metrics["macro_f1"]) + (0.4 * metrics["accuracy"]))


def derive_ensemble_weights(component_scores: dict[str, float]) -> dict[str, float]:
    """Convert validation scores into normalized ensemble weights."""
    floored_scores = {name: max(float(score), 1e-6) for name, score in component_scores.items()}
    total_score = float(sum(floored_scores.values()))
    return {name: float(score / total_score) for name, score in floored_scores.items()}


def combine_probability_sets(probability_sets: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    """Compute a weighted average over multiple probability tensors."""
    weighted_sum = None

    for name, probabilities in probability_sets.items():
        weight = float(weights.get(name, 0.0))
        if weight <= 0.0:
            continue
        contribution = np.asarray(probabilities, dtype=np.float32) * weight
        weighted_sum = contribution if weighted_sum is None else weighted_sum + contribution

    if weighted_sum is None:
        raise ValueError("At least one probability set with positive weight is required")

    normalization = float(sum(max(weights.get(name, 0.0), 0.0) for name in probability_sets))
    normalization = normalization if normalization > 0.0 else 1.0
    return weighted_sum / normalization


def train_classical_components(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    random_state: int,
) -> dict[str, Any]:
    """Train classical models and collect validation-time diagnostics."""
    models = {}
    validation_probabilities = {}
    component_metrics = {}
    component_scores = {}

    specs = create_classical_model_specs(random_state=random_state)
    num_classes = int(len(np.unique(y_train)))

    for name, model in specs.items():
        print(f"Training classical component: {name}")
        model.fit(X_train, y_train)
        models[name] = model

        probabilities = align_class_probabilities(
            model.predict_proba(X_val),
            get_model_classes(model),
            num_classes,
        )
        predictions = probabilities.argmax(axis=1)
        metrics = build_split_metrics(y_val, predictions)

        validation_probabilities[name] = probabilities
        component_metrics[name] = metrics
        component_scores[name] = score_component(metrics)

    return {
        "models": models,
        "validation_probabilities": validation_probabilities,
        "component_metrics": component_metrics,
        "component_scores": component_scores,
    }
