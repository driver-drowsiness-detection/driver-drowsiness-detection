"""Deterministic preprocessing shared by training and live inference."""

import numpy as np
from PIL import Image


PREPROCESS = {
    "width": 64,
    "height": 32,
    "channels": 1,
    "scale": "0_to_1",
    "resize": "PIL_BILINEAR",
    "crop": "width_1.6_height_0.8",
}

RGB_PREPROCESS = {
    **PREPROCESS,
    "channels": 3,
    "order": "RGB",
    "scale": "channel_standardize",
    "min_std_pixels": 12.0,
}


def resize_rgb(crop: np.ndarray) -> np.ndarray:
    """BGR camera pixels to the RGB byte array cached by the trainer."""
    image = Image.fromarray(crop[:, :, ::-1].copy())
    return np.asarray(image.resize((64, 32), Image.Resampling.BILINEAR))


def normalize_rgb(rgb: np.ndarray) -> np.ndarray:
    """Keep local contrast while bounding gain for nearly flat crops."""
    x = rgb.astype(np.float32).transpose(2, 0, 1).copy()
    x -= x.mean(axis=(1, 2), keepdims=True)
    std = np.sqrt((x * x).mean(axis=(1, 2), keepdims=True))
    return x / np.maximum(std, RGB_PREPROCESS["min_std_pixels"])


def array_from_image(image: Image.Image) -> np.ndarray:
    """Convert a PIL eye crop into a float32 tensor-shaped array, ``(1, 32, 64)``."""
    image = image.convert("L").resize((PREPROCESS["width"], PREPROCESS["height"]),
                                       Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32)[None, :, :] / 255.0


def validate_crop(crop):
    if not isinstance(crop, np.ndarray) or crop.ndim != 3 or crop.shape[2] != 3:
        raise ValueError("Expected a non-empty BGR image with three channels")
    if crop.dtype != np.uint8:
        raise ValueError("Expected uint8 BGR pixels")
    if crop.shape[0] == 0 or crop.shape[1] == 0:
        raise ValueError("Cannot preprocess an empty eye crop")


def array_from_bgr(crop: np.ndarray, preprocess=PREPROCESS) -> np.ndarray:
    """Apply the model's training transform to a camera crop."""
    validate_crop(crop)
    if preprocess == RGB_PREPROCESS:
        return normalize_rgb(resize_rgb(crop))
    if preprocess != PREPROCESS:
        raise ValueError("Unknown eye preprocessing")
    return array_from_image(Image.fromarray(crop[:, :, ::-1].copy()))
