"""Stream recorder PNGs on their original clock, ignoring the prompt column."""
import csv
import math
from pathlib import Path
import time


def recorded_frames(manifest, passes=1, paced=False, *, synthetic=False):
    import cv2

    manifest = Path(manifest)
    first = previous = started = None
    offset = 0.0
    for cycle in range(passes):
        with manifest.open(newline="", encoding="utf-8-sig") as stream:
            for index, row in enumerate(csv.DictReader(stream)):
                if row.get("synthetic") == "1" and not synthetic:
                    raise ValueError("Scripted recordings must be marked synthetic")
                t = float(row["timestamp_s"]) + offset
                if (not math.isfinite(t) or t < 0 or
                        (previous is not None and t <= previous)):
                    raise ValueError("Recording timestamps must increase strictly")
                if int(row["saved_index"]) != index:
                    raise ValueError("Recording index missing or out of order")
                path = manifest.parent / row["frame_path"]
                if first is None:
                    first, started = t, time.perf_counter()
                if paced:
                    time.sleep(max(0, started + (t - first) - time.perf_counter()))
                image = cv2.imread(str(path))
                if image is None:
                    raise ValueError(f"Unreadable recorded frame {path}")
                yield t, image, cycle, index
                previous = t
        if previous is None:
            raise ValueError("Empty recording")
        # A deliberate gap separates repeated clips in endurance tests.
        offset = previous + 1.0 - first
