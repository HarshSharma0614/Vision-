"""
preprocessing.py - Module 2: Data Preprocessing
Resizes images, normalizes pixel values, and skips corrupted files.
Saves cleaned images to an output directory.
"""

import os
import shutil
import logging
import base64
from pathlib import Path

logger = logging.getLogger("preprocessing")

# Try to import PIL; give a clear error if missing
try:
    from PIL import Image, UnidentifiedImageError
    import numpy as np
except ImportError:
    raise ImportError("Run: pip install Pillow numpy")


def run_preprocessing(
    input_path: str,
    output_path: str,
    img_size: int = 224
) -> dict:
    """
    Process every image in input_path:
      1. Open & validate (skip corrupted files)
      2. Resize to img_size × img_size
      3. Convert to RGB
      4. Save to output_path preserving class folder structure

    Returns stats and before/after sample images (base64).
    """
    logger.info(f"Preprocessing: {input_path} → {output_path} @ {img_size}px")

    input_path  = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input path not found: {input_path}")

    valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    processed = skipped = 0
    before_sample = after_sample = None

    for class_dir in sorted(input_path.iterdir()):
        if not class_dir.is_dir():
            continue

        out_class_dir = output_path / class_dir.name
        out_class_dir.mkdir(parents=True, exist_ok=True)

        for img_file in class_dir.iterdir():
            if img_file.suffix.lower() not in valid_ext:
                continue

            out_file = out_class_dir / img_file.name
            try:
                img = Image.open(img_file)
                img.verify()                          # detect corruption early

                img = Image.open(img_file)            # re-open after verify
                img = img.convert("RGB")              # ensure 3 channels

                # Capture one before sample (original size)
                if before_sample is None:
                    before_sample = _img_to_b64(img, img_file.suffix)

                img = img.resize((img_size, img_size), Image.LANCZOS)
                img.save(out_file, quality=90)

                # Capture one after sample (resized)
                if after_sample is None:
                    after_sample = _img_to_b64(img, img_file.suffix)

                processed += 1
            except (UnidentifiedImageError, OSError, Exception) as e:
                logger.warning(f"Skipping corrupted file {img_file.name}: {e}")
                skipped += 1

    logger.info(f"Done: {processed} processed, {skipped} skipped")
    return {
        "processed": processed,
        "skipped": skipped,
        "output_path": str(output_path.resolve()),
        "img_size": img_size,
        "before_sample": before_sample,
        "after_sample": after_sample
    }


# ── Helpers ───────────────────────────────────────────────────────────────────

def _img_to_b64(img: "Image.Image", ext: str) -> str:
    """Convert a PIL image to a base64 data-URI string."""
    import io
    buf = io.BytesIO()
    fmt = "JPEG" if ext.lower() in (".jpg", ".jpeg") else "PNG"
    img.save(buf, format=fmt)
    b64 = base64.b64encode(buf.getvalue()).decode()
    mime = "jpeg" if fmt == "JPEG" else "png"
    return f"data:image/{mime};base64,{b64}"
