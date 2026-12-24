"""Stream recorder PNGs on their original clock, ignoring the prompt column."""
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
from pathlib import Path
import time


def frame_index(manifest, *, synthetic=False):
    """Read the same clock and paths for prediction and independent review."""
    manifest = Path(manifest)
    items = []
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        for index, row in enumerate(csv.DictReader(stream)):
            if row.get("synthetic", "0") not in ("0", "1") or (row.get("synthetic") == "1" and not synthetic):
                raise ValueError("Scripted recordings must be marked synthetic")
            t = float(row["timestamp_s"])
            if not math.isfinite(t) or t < 0 or (items and t <= items[-1][0]):
                raise ValueError("Recording timestamps must increase strictly")
            if int(row["saved_index"]) != index:
                raise ValueError("Recording index missing or out of order")
            path = manifest.parent / row["frame_path"]
            items.append((t, path))
    if not items:
        raise ValueError("Empty recording")
    return items


def image_digest(items):
    """Bind the sequence using a fixed size digest for each encoded image."""
    digest = hashlib.sha256()
    for _, path in items:
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _decode(path):
    import cv2
    import numpy as np

    try:
        raw = path.read_bytes()
    except OSError as error:
        raise ValueError(f"Unreadable recorded frame {path}") from error
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None
    if image is None:
        raise ValueError(f"Unreadable recorded frame {path}")
    return image, hashlib.sha256(raw).digest()


def recorded_frames(manifest, passes=1, paced=False, *, synthetic=False, digest=None):
    """Decode one frame ahead. Only delivered samples advance the digest."""
    started = time.perf_counter()
    items = frame_index(manifest, synthetic=synthetic)
    first = items[0][0]
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="recording") as decoder:
        for cycle in range(passes):
            # A deliberate gap separates repeated clips in endurance tests.
            offset = cycle * (items[-1][0] - first + 1.0)
            pending = decoder.submit(_decode, items[0][1])
            for index, (timestamp, _) in enumerate(items):
                t = timestamp + offset
                if paced:
                    time.sleep(max(0, started + (t - first) - time.perf_counter()))
                image, fingerprint = pending.result()
                if index + 1 < len(items):
                    pending = decoder.submit(_decode, items[index + 1][1])
                if digest is not None:
                    digest.update(fingerprint)
                yield t, image, cycle, index
