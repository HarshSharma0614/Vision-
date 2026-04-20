"""
data_analysis.py - Module 1: Dataset Analysis
Loads the dataset and returns statistics, class distribution,
and sample image paths for visualization in the UI.
"""

import os
import json
import logging
import base64
from pathlib import Path
from collections import Counter

logger = logging.getLogger("data_analysis")


def analyze_dataset(dataset_path: str) -> dict:
    """
    Analyze a dataset organized as:
        dataset/
            class_A/  image1.jpg, image2.jpg ...
            class_B/  image1.jpg ...

    Returns a dict with stats, class counts, and sample images (base64).
    """
    logger.info(f"Analyzing dataset at: {dataset_path}")

    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset path not found: {dataset_path}")

    # ── Collect class folders ──────────────────────────────────────────────
    valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
    class_counts = {}
    all_images = []

    for class_dir in sorted(dataset_path.iterdir()):
        if not class_dir.is_dir():
            continue
        images = [
            f for f in class_dir.iterdir()
            if f.suffix.lower() in valid_ext
        ]
        class_counts[class_dir.name] = len(images)
        all_images.extend(images)

    if not class_counts:
        raise ValueError("No class subdirectories found in dataset.")

    total_images = sum(class_counts.values())
    num_classes = len(class_counts)

    # ── Sample images (up to 8, one per class if possible) ────────────────
    samples = []
    for class_dir in sorted(dataset_path.iterdir()):
        if not class_dir.is_dir():
            continue
        images = [
            f for f in class_dir.iterdir()
            if f.suffix.lower() in valid_ext
        ]
        if images:
            img_path = images[0]
            try:
                with open(img_path, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("utf-8")
                ext = img_path.suffix.lower().strip(".")
                mime = "jpeg" if ext in ("jpg", "jpeg") else ext
                samples.append({
                    "class": class_dir.name,
                    "filename": img_path.name,
                    "data": f"data:image/{mime};base64,{b64}"
                })
            except Exception as e:
                logger.warning(f"Could not read sample image {img_path}: {e}")
        if len(samples) >= 8:
            break

    # ── File size stats ────────────────────────────────────────────────────
    sizes = []
    for img in all_images[:200]:   # sample first 200 for speed
        try:
            sizes.append(os.path.getsize(img))
        except Exception:
            pass
    avg_size_kb = round(sum(sizes) / len(sizes) / 1024, 1) if sizes else 0

    result = {
        "total_images": total_images,
        "num_classes": num_classes,
        "class_counts": class_counts,
        "avg_file_size_kb": avg_size_kb,
        "sample_images": samples,
        "dataset_path": str(dataset_path.resolve())
    }

    logger.info(f"Analysis complete: {total_images} images, {num_classes} classes")
    return result
