"""
augmentation.py - Module 3: Data Augmentation
Applies random transformations to expand a small dataset.
Transforms: horizontal flip, rotation, zoom, brightness, contrast.
"""

import os
import random
import logging
import base64
import io
from pathlib import Path

logger = logging.getLogger("augmentation")

try:
    from PIL import Image, ImageEnhance, ImageFilter
    import numpy as np
except ImportError:
    raise ImportError("Run: pip install Pillow numpy")


# ── Core transformation functions ─────────────────────────────────────────────

def random_flip(img):
    """Randomly flip image horizontally."""
    return img.transpose(Image.FLIP_LEFT_RIGHT) if random.random() > 0.5 else img

def random_rotate(img, max_angle=25):
    """Rotate image by a random angle within ±max_angle degrees."""
    angle = random.uniform(-max_angle, max_angle)
    return img.rotate(angle, fillcolor=(128, 128, 128))

def random_zoom(img, zoom_range=(0.85, 1.15)):
    """Zoom in or out randomly."""
    w, h = img.size
    factor = random.uniform(*zoom_range)
    new_w, new_h = int(w * factor), int(h * factor)
    img = img.resize((new_w, new_h), Image.LANCZOS)
    # Crop or pad back to original size
    if factor > 1:    # zoom in → crop center
        left = (new_w - w) // 2
        top  = (new_h - h) // 2
        img = img.crop((left, top, left + w, top + h))
    else:             # zoom out → pad with gray
        padded = Image.new("RGB", (w, h), (128, 128, 128))
        paste_x = (w - new_w) // 2
        paste_y = (h - new_h) // 2
        padded.paste(img, (paste_x, paste_y))
        img = padded
    return img

def random_brightness(img, factor_range=(0.7, 1.3)):
    """Adjust brightness randomly."""
    enhancer = ImageEnhance.Brightness(img)
    return enhancer.enhance(random.uniform(*factor_range))

def random_contrast(img, factor_range=(0.8, 1.2)):
    """Adjust contrast randomly."""
    enhancer = ImageEnhance.Contrast(img)
    return enhancer.enhance(random.uniform(*factor_range))


def augment_image(img: "Image.Image") -> "Image.Image":
    """Apply a random combination of transformations to one image."""
    transforms = [random_flip, random_rotate, random_zoom,
                  random_brightness, random_contrast]
    # Randomly apply 2–4 transformations
    chosen = random.sample(transforms, k=random.randint(2, 4))
    for t in chosen:
        img = t(img)
    return img


# ── Main function ─────────────────────────────────────────────────────────────

def run_augmentation(
    input_path: str,
    output_path: str,
    augment_factor: int = 3
) -> dict:
    """
    For every image in input_path, generate `augment_factor` augmented copies
    and save them alongside the original in output_path.

    Returns stats and preview images (base64).
    """
    logger.info(f"Augmenting: {input_path} → {output_path} (×{augment_factor})")

    input_path  = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input path not found: {input_path}")

    valid_ext = {".jpg", ".jpeg", ".png"}
    original_count = augmented_count = 0
    previews = []       # up to 4 before/after pairs

    for class_dir in sorted(input_path.iterdir()):
        if not class_dir.is_dir():
            continue
        out_class_dir = output_path / class_dir.name
        out_class_dir.mkdir(parents=True, exist_ok=True)

        for img_file in class_dir.iterdir():
            if img_file.suffix.lower() not in valid_ext:
                continue

            try:
                img = Image.open(img_file).convert("RGB")
                # Copy original
                img.save(out_class_dir / img_file.name, quality=90)
                original_count += 1

                # Generate augmented copies
                for i in range(augment_factor):
                    aug_img = augment_image(img)
                    stem = img_file.stem
                    aug_name = f"{stem}_aug{i+1}{img_file.suffix}"
                    aug_img.save(out_class_dir / aug_name, quality=90)
                    augmented_count += 1

                # Capture preview pair (first 4 originals)
                if len(previews) < 4:
                    previews.append({
                        "class": class_dir.name,
                        "original": _img_to_b64(img),
                        "augmented": _img_to_b64(augment_image(img))
                    })
            except Exception as e:
                logger.warning(f"Skipping {img_file.name}: {e}")

    total = original_count + augmented_count
    logger.info(f"Done: {original_count} originals + {augmented_count} augmented = {total} total")
    return {
        "original_count": original_count,
        "augmented_count": augmented_count,
        "total_images": total,
        "augment_factor": augment_factor,
        "output_path": str(output_path.resolve()),
        "previews": previews
    }


# ── Helper ────────────────────────────────────────────────────────────────────

def _img_to_b64(img: "Image.Image") -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
