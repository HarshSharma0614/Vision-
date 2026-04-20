"""
training.py - Module 5: Model Training
Trains the transfer learning model with:
  - EarlyStopping  (stop when val_loss stops improving)
  - ModelCheckpoint (save best weights automatically)
  - ReduceLROnPlateau (lower LR when stuck)
"""

import os
import json
import logging
from pathlib import Path

logger = logging.getLogger("training")

try:
    import tensorflow as tf
    from tensorflow.keras import layers, Model
    from tensorflow.keras.applications import ResNet50, MobileNetV2
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from tensorflow.keras.callbacks import (
        EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, CSVLogger
    )
except ImportError:
    raise ImportError("Run: pip install tensorflow")

os.makedirs("outputs", exist_ok=True)


def build_model_directly(model_type, num_classes, learning_rate, img_size=224):
    """
    Build the model directly without JSON save/reload.
    Always produces correct softmax output for any number of classes.
    """
    input_shape = (img_size, img_size, 3)

    # Load pretrained base
    if model_type == "ResNet50":
        base = ResNet50(weights="imagenet", include_top=False, input_shape=input_shape)
    else:
        base = MobileNetV2(weights="imagenet", include_top=False, input_shape=input_shape)

    # Freeze base layers
    base.trainable = False

    # Custom classification head
    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.25)(x)

    # Output layer — always softmax for any number of classes
    output = layers.Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base.input, outputs=output)

    # Compile with correct loss
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    logger.info(f"Model built: {model_type}, {num_classes} classes, "
                f"{model.count_params():,} total params")
    return model


def run_training(
    data_path: str = "outputs/augmented",
    model_type: str = "MobileNetV2",
    epochs: int = 20,
    batch_size: int = 16,
    learning_rate: float = 0.001,
    img_size: int = 224,
    validation_split: float = 0.2,
    model_save_path: str = None
) -> dict:
    """
    Full training pipeline:
      1. Load data from folder structure (class_name/images)
      2. Split into train / validation
      3. Build transfer model directly (no JSON reload)
      4. Train with callbacks
      5. Save best model to outputs/best_model.h5

    Returns per-epoch loss/accuracy history.
    """
    logger.info(f"Starting training: model={model_type}, epochs={epochs}, batch={batch_size}")

    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Data path not found: {data_path}")

    # ── Data generators ────────────────────────────────────────────────────
    datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=validation_split
    )

    train_gen = datagen.flow_from_directory(
        str(data_path),
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="sparse",
        subset="training",
        shuffle=True,
        seed=42
    )

    val_gen = datagen.flow_from_directory(
        str(data_path),
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="sparse",
        subset="validation",
        shuffle=False,
        seed=42
    )

    num_classes = len(train_gen.class_indices)
    logger.info(f"Classes found: {train_gen.class_indices}")
    logger.info(f"Train samples: {train_gen.samples}, Val samples: {val_gen.samples}")
    logger.info(f"Number of classes: {num_classes}")

    # ── Build model directly (NO JSON reload) ─────────────────────────────
    model = build_model_directly(
        model_type=model_type,
        num_classes=num_classes,
        learning_rate=learning_rate,
        img_size=img_size
    )

    # Verify output shape matches num_classes
    output_shape = model.output_shape
    logger.info(f"Model output shape: {output_shape}  — expected (None, {num_classes})")
    assert output_shape[-1] == num_classes, (
        f"Model output {output_shape[-1]} != num_classes {num_classes}. "
        "Delete outputs/ folder and retrain."
    )

    # ── Callbacks ─────────────────────────────────────────────────────────
    if not model_save_path:
        model_save_path = "outputs/best_model.h5"
    import os as _os; _os.makedirs(_os.path.dirname(model_save_path) or ".", exist_ok=True)
    csv_log_path    = "outputs/training_log.csv"

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=model_save_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1
        ),
        CSVLogger(csv_log_path, append=False)
    ]

    # ── Train ──────────────────────────────────────────────────────────────
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )

    # ── Save class index mapping ───────────────────────────────────────────
    class_map = {v: k for k, v in train_gen.class_indices.items()}
    with open("outputs/class_indices.json", "w") as f:
        json.dump(class_map, f)

    # ── Package history for the UI ─────────────────────────────────────────
    hist = history.history
    epochs_run   = len(hist["loss"])
    best_val_acc  = max(hist.get("val_accuracy", [0]))
    best_val_loss = min(hist.get("val_loss", [999]))

    logger.info(f"Training complete. Best val_acc={best_val_acc:.4f}, saved to {model_save_path}")
    return {
        "epochs_run": epochs_run,
        "best_val_accuracy": round(float(best_val_acc), 4),
        "best_val_loss": round(float(best_val_loss), 4),
        "model_saved": model_save_path,
        "class_map": class_map,
        "history": {
            "loss":         [round(v, 4) for v in hist["loss"]],
            "val_loss":     [round(v, 4) for v in hist.get("val_loss", [])],
            "accuracy":     [round(v, 4) for v in hist.get("accuracy", [])],
            "val_accuracy": [round(v, 4) for v in hist.get("val_accuracy", [])]
        }
    }
