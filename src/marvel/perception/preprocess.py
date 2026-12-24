"""Opt-in low-light image preprocessing helpers (disabled by default)."""
import math


def apply_clahe_bgr(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    """Apply CLAHE on the LAB luminance channel without mutating the source image.

    This is an experimental low-light contrast enhancement option. It cannot
    recover visual signal absent from the sensor and is disabled by default so
    baseline model parity remains unchanged.
    """
    if image is None or getattr(image, "size", 0) == 0:
        raise ValueError("Cannot apply CLAHE to an empty image")
    if image.ndim != 3 or image.shape[2] != 3 or str(image.dtype) != "uint8":
        raise ValueError("CLAHE expects a uint8 3-channel BGR image")
    if not math.isfinite(clip_limit) or clip_limit <= 0:
        raise ValueError("clip_limit must be finite and positive")
    if (len(tile_grid_size) != 2
            or any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in tile_grid_size)):
        raise ValueError("tile_grid_size must be two positive integers")

    import cv2

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(tile_grid_size))
    enhanced = cv2.merge((clahe.apply(l_channel), a_channel, b_channel))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
