"""Evaluation helpers shared by training and the web app."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


def build_split_metrics(y_true, y_pred) -> dict[str, float]:
    """Create a metric summary for one dataset split."""
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
    }


def build_classification_report_rows(report_dict, labels) -> list[dict[str, float | int | str]]:
    """Convert sklearn's report dict into a frontend-friendly row list."""
    rows = []
    for label in list(labels) + ["macro avg", "weighted avg"]:
        metrics = report_dict.get(label)
        if metrics is None:
            continue
        rows.append(
            {
                "label": label,
                "precision": float(metrics["precision"]),
                "recall": float(metrics["recall"]),
                "f1_score": float(metrics["f1-score"]),
                "support": int(metrics["support"]),
            }
        )
    return rows


def load_model_metrics(metrics_path: Path) -> dict | None:
    """Load persisted model evaluation metrics when available."""
    if not metrics_path.exists():
        return None

    with metrics_path.open("r", encoding="utf-8") as metrics_file:
        return json.load(metrics_file)


def save_evaluation_metrics(
    *,
    metrics_path: Path,
    y_labels,
    label_names,
    X_train,
    X_val,
    X_test,
    y_val,
    val_pred,
    y_test,
    test_pred,
    checkpoint,
    training_history,
    class_weights,
    component_metrics: dict | None = None,
    ensemble_weights: dict | None = None,
) -> dict:
    """Persist evaluation metrics for the frontend dashboard."""
    label_counts = Counter(y_labels)
    label_ids = list(range(len(label_names)))
    report_dict = classification_report(
        y_test,
        test_pred,
        labels=label_ids,
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )
    raw_confusion = confusion_matrix(y_test, test_pred, labels=label_ids)
    normalized_confusion = confusion_matrix(y_test, test_pred, labels=label_ids, normalize="true")

    evaluation_payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": {
            **checkpoint["model_metadata"],
            "feature_config": checkpoint["feature_config"],
        },
        "dataset": {
            "total_samples": int(len(y_labels)),
            "train_samples": int(len(X_train)),
            "validation_samples": int(len(X_val)),
            "test_samples": int(len(X_test)),
            "labels": label_names,
            "label_distribution": {label: int(label_counts[label]) for label in label_names},
        },
        "training": {
            "history": training_history,
            "class_weights": {label: float(weight) for label, weight in zip(label_names, class_weights)},
        },
        "validation_metrics": build_split_metrics(y_val, val_pred),
        "test_metrics": build_split_metrics(y_test, test_pred),
        "classification_report": build_classification_report_rows(report_dict, label_names),
        "confusion_matrix": {
            "labels": label_names,
            "counts": raw_confusion.astype(int).tolist(),
            "normalized": normalized_confusion.round(4).tolist(),
        },
    }

    if component_metrics:
        evaluation_payload["component_metrics"] = component_metrics

    if ensemble_weights:
        evaluation_payload["ensemble_weights"] = ensemble_weights

    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        json.dump(evaluation_payload, metrics_file, indent=2)

    return evaluation_payload
