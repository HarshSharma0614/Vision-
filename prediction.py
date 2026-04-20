"""
prediction.py - Module 7: Single Image Prediction
Loads the saved model, preprocesses a single uploaded image,
and returns the predicted class with confidence score.
"""

import os
import json
import logging
import base64
import io
from pathlib import Path

logger = logging.getLogger("prediction")

try:
    import numpy as np
    import tensorflow as tf
    from PIL import Image
except ImportError:
    raise ImportError("Run: pip install tensorflow Pillow numpy")


def predict_image(
    image_path: str,
    model_path: str = "outputs/best_model.h5",
    img_size: int = 224
) -> dict:
    """
    Predict the class of a single image.

    Returns:
        predicted_class  : class label string
        confidence       : float 0–1
        all_scores       : list of {class, score} for all classes
        image_preview    : base64 data-URI for display
    """
    logger.info(f"Predicting: {image_path} using model: {model_path}")

    model_path = Path(model_path)
    image_path = Path(image_path)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Train first!")
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # ── Load model ────────────────────────────────────────────────────────
    model = tf.keras.models.load_model(str(model_path))

    # ── Load class index mapping ──────────────────────────────────────────
    class_idx_file = "outputs/class_indices.json"
    if os.path.exists(class_idx_file):
        with open(class_idx_file, "r") as f:
            class_map = json.load(f)        # {"0": "cats", "1": "dogs"}
    else:
        class_map = {"0": "Class_0", "1": "Class_1"}

    # ── Preprocess image ──────────────────────────────────────────────────
    img = Image.open(image_path).convert("RGB")
    img_resized = img.resize((img_size, img_size), Image.LANCZOS)
    img_array  = np.array(img_resized) / 255.0          # normalize to [0,1]
    img_array  = np.expand_dims(img_array, axis=0)      # add batch dimension

    # ── Run inference ─────────────────────────────────────────────────────
    predictions = model.predict(img_array, verbose=0)

    # Handle binary (sigmoid) vs multi-class (softmax)
    if predictions.shape[-1] == 1:
        prob = float(predictions[0][0])
        scores = {
            class_map.get("0", "Class 0"): round(1 - prob, 4),
            class_map.get("1", "Class 1"): round(prob, 4)
        }
        predicted_idx = "1" if prob > 0.5 else "0"
        confidence    = prob if prob > 0.5 else 1 - prob
    else:
        probs = predictions[0]
        scores = {
            class_map.get(str(i), f"Class_{i}"): round(float(p), 4)
            for i, p in enumerate(probs)
        }
        predicted_idx = str(int(np.argmax(probs)))
        confidence    = float(np.max(probs))

    predicted_class = class_map.get(predicted_idx, f"Class_{predicted_idx}")

    # ── Build image preview (base64) ──────────────────────────────────────
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode()
    image_preview = f"data:image/jpeg;base64,{b64}"

    # Sort scores descending
    all_scores = sorted(
        [{"class": k, "score": v} for k, v in scores.items()],
        key=lambda x: x["score"],
        reverse=True
    )

    logger.info(f"Predicted: {predicted_class} ({confidence:.2%} confidence)")
    return {
        "predicted_class": predicted_class,
        "confidence": round(float(confidence), 4),
        "confidence_pct": f"{confidence:.1%}",
        "all_scores": all_scores,
        "image_preview": image_preview,
        "filename": image_path.name
    }
