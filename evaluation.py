"""
evaluation.py - Module 6: Model Evaluation
Loads the saved model and test data, then produces:
  - Overall accuracy
  - Confusion matrix
  - Per-class classification report (precision, recall, F1)
"""

import os
import json
import logging
import numpy as np
from pathlib import Path

logger = logging.getLogger("evaluation")

try:
    import tensorflow as tf
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from sklearn.metrics import (
        confusion_matrix, classification_report, accuracy_score
    )
except ImportError:
    raise ImportError("Run: pip install tensorflow scikit-learn")


def run_evaluation(
    data_path: str = "outputs/augmented",
    model_path: str = "outputs/best_model.h5",
    img_size: int = 224,
    batch_size: int = 16
) -> dict:
    """
    Evaluate the saved model on data from data_path.
    Uses a 20% validation split (same seed as training).

    Returns accuracy, confusion matrix, and classification report.
    """
    logger.info(f"Evaluating model: {model_path} on data: {data_path}")

    data_path  = Path(data_path)
    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Train first!")
    if not data_path.exists():
        raise FileNotFoundError(f"Data path not found: {data_path}")

    # ── Load model ────────────────────────────────────────────────────────
    model = tf.keras.models.load_model(str(model_path))
    logger.info("Model loaded successfully")

    # ── Load class index mapping ──────────────────────────────────────────
    class_idx_file = "outputs/class_indices.json"
    if os.path.exists(class_idx_file):
        with open(class_idx_file, "r") as f:
            class_map = json.load(f)   # {0: "cats", 1: "dogs", ...}
        class_names = [class_map[str(i)] for i in range(len(class_map))]
    else:
        class_names = None

    # ── Data generator (validation split only) ────────────────────────────
    datagen = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=0.2)
    val_gen = datagen.flow_from_directory(
        str(data_path),
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="sparse",
        subset="validation",
        shuffle=False,
        seed=42
    )

    if class_names is None:
        idx_to_class = {v: k for k, v in val_gen.class_indices.items()}
        class_names = [idx_to_class[i] for i in range(len(idx_to_class))]

    # ── Predict ───────────────────────────────────────────────────────────
    logger.info("Running predictions on validation set...")
    y_prob = model.predict(val_gen, verbose=0)
    y_true = val_gen.classes

    # For binary classification (sigmoid output)
    if y_prob.shape[-1] == 1:
        y_pred = (y_prob.flatten() > 0.5).astype(int)
    else:
        y_pred = np.argmax(y_prob, axis=1)

    # ── Metrics ───────────────────────────────────────────────────────────
    accuracy = accuracy_score(y_true, y_pred)

    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(
        y_true, y_pred,
        target_names=class_names,
        output_dict=True
    )

    # Convert numpy arrays to plain Python for JSON serialisation
    cm_list = cm.tolist()

    # Build per-class stats list for the UI
    per_class = []
    for name in class_names:
        stats = report.get(name, {})
        per_class.append({
            "class": name,
            "precision": round(stats.get("precision", 0), 3),
            "recall":    round(stats.get("recall", 0), 3),
            "f1_score":  round(stats.get("f1-score", 0), 3),
            "support":   int(stats.get("support", 0))
        })

    logger.info(f"Evaluation complete. Accuracy: {accuracy:.4f}")
    return {
        "accuracy": round(float(accuracy), 4),
        "confusion_matrix": cm_list,
        "class_names": class_names,
        "per_class_report": per_class,
        "macro_avg": {
            "precision": round(report["macro avg"]["precision"], 3),
            "recall":    round(report["macro avg"]["recall"], 3),
            "f1_score":  round(report["macro avg"]["f1-score"], 3)
        },
        "weighted_avg": {
            "precision": round(report["weighted avg"]["precision"], 3),
            "recall":    round(report["weighted avg"]["recall"], 3),
            "f1_score":  round(report["weighted avg"]["f1-score"], 3)
        },
        "num_samples": int(len(y_true))
    }
