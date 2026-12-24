"""Independent EAR baseline. Owner: Vishruth; reviewer: Arushi."""
import math
import json

from marvel.contracts import Estimate, OPEN, CLOSED, UNKNOWN
from .features import aspect_ratio, sigmoid


def load_fit(path, settings):
    """Use the fitted midpoint only with its original perception settings."""
    from .cnn_inference import sha256

    report = json.loads(path.read_text(encoding="utf-8"))
    prep = report["preparation"]
    if (report["schema"] != 1 or report["test_evaluated"] is not False
            or report["validation_labels_used_for_fit"] is not False
            or report["fit"]["at_direction_boundary"] or report["calibration_usable"] < 2
            or prep["geometry"] != "six_original_pixel_points"
            or prep["model_sha256"] != sha256(settings["landmarker"])
            or any(prep[key] != settings[key] for key in ("driver_roi", "quality"))):
        raise ValueError("EAR fit incompatible with perception settings or calibration protocol")
    mapping = report["ear_calibration"]
    slope, intercept = mapping["slope"], mapping["intercept"]
    if not (math.isfinite(slope) and slope < 0 and math.isfinite(intercept) and intercept > 0):
        raise ValueError("EAR fit must decrease through a positive midpoint")
    return mapping, -intercept / slope


def measure(eye):
    """Retain the perception identity; never measure rejected geometry."""
    value = aspect_ratio(eye.points) if eye.geometry_ok else None
    reason = "" if value is not None else (
        ",".join(eye.reasons) or "geometry_invalid")
    return Estimate(eye.sample_id, eye.t, eye.track, eye.side, "ear",
                    value, value is not None, reason)


def state(estimate, threshold):
    """Explicit raw-EAR threshold. Equality is OPEN; no default fitted cutoff."""
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("EAR threshold must be finite and positive")
    if estimate.method != "ear":
        raise ValueError("Expected raw EAR, not a CNN or calibrated score")
    if not estimate.valid:
        return UNKNOWN
    return CLOSED if estimate.value < threshold else OPEN


def probability(estimate, calibration):
    """Apply externally fitted coefficients; this function does not fit them."""
    slope, intercept = calibration["slope"], calibration["intercept"]
    if not all(math.isfinite(x) for x in (slope, intercept)) or slope >= 0:
        raise ValueError("EAR mapping needs a finite negative slope and finite intercept")
    if estimate.method != "ear":
        raise ValueError("Expected raw EAR")
    value = sigmoid(slope * estimate.value + intercept) if estimate.valid else None
    return Estimate(estimate.sample_id, estimate.t, estimate.track, estimate.side,
                    "ear_probability", value, value is not None, estimate.reason)
