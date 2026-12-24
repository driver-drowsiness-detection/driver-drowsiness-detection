"""Blind interval annotation for original camera recordings."""
from bisect import bisect_left
import json
import math
from pathlib import Path

from marvel.cognition.cnn_inference import sha256
from marvel.perception.recording import frame_index, image_digest

LABELS = ("negative", "closure_event", "unscorable")


def validate_intervals(intervals, times, close_s, max_gap_s, *, partial=False):
    """Boundaries are original sample times. An interior end belongs to the next interval."""
    if (len(times) < 2 or any(not math.isfinite(t) for t in times)
            or any(b <= a for a, b in zip(times, times[1:]))
            or not math.isfinite(close_s) or close_s <= 0
            or not math.isfinite(max_gap_s) or max_gap_s <= 0):
        raise ValueError("Invalid clock or timing policy")
    start, previous = 0, None
    for part in intervals:
        end = bisect_left(times, part["end"])
        label = part["label"]
        if (part["start"] != times[start] or end <= start or end >= len(times)
                or times[end] != part["end"] or label not in LABELS):
            raise ValueError("Select a later frame on the original recording clock")
        if label == "closure_event":
            if previous == label:
                raise ValueError("A continuous closure must be one event. Undo and extend it")
            if times[end] - times[start] < close_s:
                raise ValueError(f"An event needs {close_s:g} seconds. Short blinks are negative")
        if label != "unscorable" and any(times[i+1] - times[i] > max_gap_s for i in range(start, end)):
            raise ValueError(f"Mark the gap larger than {max_gap_s:g} seconds as unscorable")
        start, previous = end, label
    if not partial and start != len(times) - 1:
        raise ValueError("Review through the last frame before export")
    return start


class EventReview:
    def __init__(self, manifest, output, reviewer, split, policy):
        self.manifest = Path(manifest).resolve()
        self.output = Path(output)
        self.draft = self.output.with_suffix(self.output.suffix + ".progress")
        if self.output.exists():
            raise FileExistsError("Completed review exists. Use a new destination")
        if not reviewer.strip() or split not in ("calibration", "validation", "test"):
            raise ValueError("Reviewer ID and participant partition required")
        meta = json.loads(self.manifest.with_name("recording.json").read_text(encoding="utf-8"))
        self.items = frame_index(self.manifest)
        if (meta["status"] not in ("completed", "stopped_by_user")
                or len(self.items) != meta["saved_frames"] or meta.get("predictions_used") is not False
                or not meta["subject_id"].strip() or not meta["session_id"].strip()):
            raise ValueError("Use an intact recorder session without predictions")
        if any(self.manifest.parent not in path.resolve().parents for _, path in self.items):
            raise ValueError("Review images must stay inside the recording directory")
        self.times = [t for t, _ in self.items]
        self.close, self.gap = policy["close-seconds"], policy["max-gap-seconds"]
        self.identity = dict(schema=1, kind="human_intervals", synthetic=False,
            reviewer_id=reviewer, split=split, subject_id=meta["subject_id"], session_id=meta["session_id"],
            source_sha256=sha256(self.manifest), images_sha256=image_digest(self.items),
            metadata_sha256=sha256(self.manifest.with_name("recording.json")),
            predictions_shown=False, frame_count=len(self.items), close_s=self.close, max_gap_s=self.gap)
        self.intervals = []
        if self.draft.exists():
            saved = json.loads(self.draft.read_text(encoding="utf-8"))
            self.intervals = saved.pop("intervals")
            if saved != self.identity:
                raise ValueError("Review source, reviewer, split or policy changed")
        self.cursor = validate_intervals(self.intervals, self.times, self.close, self.gap, partial=True)

    def _save(self, parts):
        cursor = validate_intervals(parts, self.times, self.close, self.gap, partial=True)
        self.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.draft.with_suffix(".progress.tmp")
        temporary.write_text(json.dumps(dict(self.identity, intervals=parts), indent=2), encoding="utf-8")
        temporary.replace(self.draft)
        self.intervals, self.cursor = parts, cursor

    def mark(self, index, label):
        if not self.cursor < index < len(self.items):
            raise ValueError("Advance to the next boundary before marking a span")
        part = dict(start=self.times[self.cursor], end=self.times[index], label=label)
        self._save(self.intervals + [part])

    def undo(self):
        if self.intervals:
            self._save(self.intervals[:-1])

    def export(self):
        validate_intervals(self.intervals, self.times, self.close, self.gap)
        if (sha256(self.manifest) != self.identity["source_sha256"]
                or sha256(self.manifest.with_name("recording.json")) != self.identity["metadata_sha256"]
                or image_digest(self.items) != self.identity["images_sha256"]):
            raise ValueError("Recording changed during review")
        with self.output.open("x", encoding="utf-8") as handle:
            json.dump(dict(self.identity, intervals=self.intervals, exported=True), handle, indent=2, allow_nan=False)
        return self.output
