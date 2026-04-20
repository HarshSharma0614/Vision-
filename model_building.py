"""
model_building.py - Module 4: Transfer Learning Model Builder
Loads a pretrained base (ResNet50 or MobileNetV2), freezes its weights,
and attaches a custom classification head with Dropout regularization.
"""

import os
import logging
from pathlib import Path

logger = logging.getLogger("model_building")

try:
    import tensorflow as tf
    from tensorflow.keras import layers, Model
    from tensorflow.keras.applications import ResNet50, MobileNetV2
    from tensorflow.keras.optimizers import Adam
except ImportError:
    raise ImportError("Run: pip install tensorflow")

# Save directory for model architecture summary
os.makedirs("outputs", exist_ok=True)


def build_transfer_model(
    model_type: str = "MobileNetV2",
    num_classes: int = 2,
    dropout_rate: float = 0.5,
    img_size: int = 224
) -> dict:
    """
    Build and compile a transfer learning model.

    Architecture:
        Pretrained base (frozen) → GlobalAveragePooling2D
        → Dense(256, relu) → BatchNorm → Dropout
        → Dense(128, relu) → Dropout
        → Dense(num_classes, softmax)

    Returns a summary dict (does NOT save weights here — training does that).
    """
    logger.info(f"Building model: {model_type}, {num_classes} classes, dropout={dropout_rate}")

    input_shape = (img_size, img_size, 3)

    # ── Load pretrained base ───────────────────────────────────────────────
    if model_type == "ResNet50":
        base = ResNet50(weights="imagenet", include_top=False, input_shape=input_shape)
    elif model_type == "MobileNetV2":
        base = MobileNetV2(weights="imagenet", include_top=False, input_shape=input_shape)
    else:
        raise ValueError(f"Unknown model_type '{model_type}'. Choose ResNet50 or MobileNetV2.")

    # Freeze all base layers (transfer learning - don't update pretrained weights)
    base.trainable = False
    frozen_layers = len(base.layers)
    logger.info(f"Frozen {frozen_layers} base layers")

    # ── Custom classification head ─────────────────────────────────────────
    x = base.output
    x = layers.GlobalAveragePooling2D()(x)          # Flatten spatial dims

    x = layers.Dense(256, activation="relu")(x)     # First dense layer
    x = layers.BatchNormalization()(x)               # Stabilize training
    x = layers.Dropout(dropout_rate)(x)              # Regularization

    x = layers.Dense(128, activation="relu")(x)     # Second dense layer
    x = layers.Dropout(dropout_rate / 2)(x)

    # Output layer
    if num_classes == 2:
        output = layers.Dense(1, activation="sigmoid")(x)  # Binary
        loss = "binary_crossentropy"
    else:
        output = layers.Dense(num_classes, activation="softmax")(x)  # Multi-class
        loss = "sparse_categorical_crossentropy"

    model = Model(inputs=base.input, outputs=output)

    # ── Compile ───────────────────────────────────────────────────────────
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss=loss,
        metrics=["accuracy"]
    )

    # ── Save model architecture to JSON ───────────────────────────────────
    arch_path = "outputs/model_architecture.json"
    with open(arch_path, "w") as f:
        f.write(model.to_json())

    # Build a human-readable layer summary
    summary_lines = []
    model.summary(print_fn=lambda line: summary_lines.append(line))
    summary_text = "\n".join(summary_lines)

    total_params    = model.count_params()
    trainable_params = sum(tf.size(w).numpy() for w in model.trainable_weights)

    logger.info(f"Model built: {total_params:,} total params, {trainable_params:,} trainable")
    return {
        "model_type": model_type,
        "num_classes": num_classes,
        "dropout_rate": dropout_rate,
        "img_size": img_size,
        "frozen_layers": frozen_layers,
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "loss_function": loss,
        "architecture_saved": arch_path,
        "summary": summary_text
    }
