"""Guided personal open-eye EAR baseline calibration.

Collects verified open-eye bilateral EAR observations from the live webcam (or
a recorded video/frames session for offline testing), computes a robust median
open-eye reference, and writes an EAR fit JSON compatible with ``--ear-fit``.
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from marvel.cognition.cnn_inference import sha256
from marvel.cognition.ear_classifier import measure
from marvel.contracts import Frame
from marvel.perception.config import load_config
from marvel.perception.detection import Detector
from marvel.perception.pipeline import process_frame


def fit_personal_baseline(ear_samples, settings, *, ratio=0.72, slope=-50.0, min_samples=15):
    """Derive a frozen personal EAR cutoff and decreasing logistic mapping."""
    values = sorted(float(v) for v in ear_samples if math.isfinite(v) and v > 0)
    if len(values) < min_samples:
        raise ValueError(
            f"Need at least {min_samples} usable bilateral open-eye samples; got {len(values)}"
        )
    if not math.isfinite(ratio) or not 0.4 <= ratio <= 0.9:
        raise ValueError("ratio must be in [0.4, 0.9]")
    if not math.isfinite(slope) or slope >= 0:
        raise ValueError("slope must be finite and negative")

    # Drop the lowest 15% of frames to avoid normal blinks biasing the open-eye reference.
    trim = int(len(values) * 0.15)
    open_values = values[trim:]
    median_open = statistics.median(open_values)
    q1 = open_values[len(open_values) // 4]
    q3 = open_values[(3 * len(open_values)) // 4]
    iqr = q3 - q1
    if median_open < 0.15:
        raise ValueError(
            f"Observed median open EAR ({median_open:.3f}) is too low; keep eyes open and centered"
        )
    if iqr > 0.15:
        raise ValueError(
            f"Observed open-eye EAR varied too widely (IQR={iqr:.3f}); hold steady during calibration"
        )

    threshold = max(0.12, min(0.35, ratio * median_open))
    intercept = -slope * threshold
    return {
        "schema": 1,
        "method": "guided_open_eye_baseline",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "test_evaluated": False,
        "validation_labels_used_for_fit": False,
        "calibration_usable": len(open_values),
        "total_collected": len(values),
        "preparation": {
            "geometry": "six_original_pixel_points",
            "model_sha256": sha256(settings["landmarker"]),
            "driver_roi": settings["driver_roi"],
            "quality": settings["quality"],
        },
        "fit": {
            "at_direction_boundary": False,
            "median_open_ear": median_open,
            "iqr_open_ear": iqr,
            "threshold_ratio": ratio,
            "derived_ear_threshold": threshold,
        },
        "ear_calibration": {
            "slope": float(slope),
            "intercept": float(intercept),
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", action="store_true", help="Use live webcam (default)")
    source.add_argument("--video", type=Path, help="Offline calibration video")
    source.add_argument("--frames", type=Path, help="Offline recorder frames.csv")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/runtime.yaml")
    parser.add_argument("--seconds", type=float, default=20.0, help="Live capture duration")
    parser.add_argument("--ratio", type=float, default=0.72, help="Cutoff fraction of median open EAR")
    parser.add_argument("--min-samples", type=int, default=15)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--output", type=Path, required=True, help="New JSON output path")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Choose a new output path so earlier calibrations are preserved")
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be finite and positive")

    settings = load_config(args.config, ROOT)
    use_camera = not (args.video or args.frames)
    import cv2

    detector = Detector(settings["landmarker"], settings["driver_roi"], settings["quality"])
    capture = recording = None
    samples = []
    try:
        if use_camera:
            from marvel.perception.capture import LiveCapture
            capture = LiveCapture(settings["capture"])
        elif args.frames:
            from marvel.perception.recording import recorded_frames
            recording = recorded_frames(args.frames, 1, False)
        else:
            capture = cv2.VideoCapture(str(args.video))
            if not capture.isOpened():
                raise ValueError("Cannot open calibration video")

        started = time.monotonic()
        index = 0
        print(
            f"Personal EAR calibration started ({args.seconds:.0f}s). "
            "Look naturally at the camera with eyes open. Press Q to finish early.",
            flush=True,
        )
        while True:
            elapsed = time.monotonic() - started
            if use_camera and elapsed >= args.seconds:
                break
            if use_camera:
                frame = capture.read()
                if frame is None:
                    if not args.headless and cv2.waitKey(1) & 0xFF in (27, ord("q")):
                        break
                    continue
                eyes, status, _, _ = process_frame(frame, detector, settings["max_frame_age_s"])
            elif args.frames:
                item = next(recording, None)
                if item is None:
                    break
                t, image, _, _ = item
                frame = Frame(f"cal:{index}", t, image)
                eyes, status, _ = detector.process(frame)
            else:
                ok, image = capture.read()
                if not ok:
                    break
                t = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                frame = Frame(f"cal:{index}", t, image)
                eyes, status, _ = detector.process(frame)
            index += 1

            if status == "valid" and len(eyes) == 2:
                ears = [measure(e) for e in eyes]
                if all(est.valid for est in ears):
                    samples.append(0.5 * (ears[0].value + ears[1].value))

            if not args.headless:
                view = frame.image.copy()
                remaining = max(0.0, args.seconds - elapsed) if use_camera else 0.0
                cv2.putText(
                    view,
                    f"Personal EAR Calibration | samples={len(samples)} | left={remaining:.1f}s | Q=done",
                    (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (130, 227, 145),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("MARVEL Personal EAR Calibration", view)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
    finally:
        if recording is not None:
            recording.close()
        if capture is not None:
            capture.close() if use_camera else capture.release()
        detector.close()
        if not args.headless:
            cv2.destroyAllWindows()

    result = fit_personal_baseline(
        samples, settings, ratio=args.ratio, min_samples=args.min_samples
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print(json.dumps(result["fit"], indent=2))
    print(f"Saved personal EAR calibration to {args.output}")
    print(f"Use it with: .\\run_marvel.cmd --ear-fit {args.output}")


if __name__ == "__main__":
    main()
