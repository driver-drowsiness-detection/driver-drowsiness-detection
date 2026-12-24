"""Supporting elapsed-time tracker for prolonged mouth opening (MAR).

This module records supporting telemetry only. It never triggers the primary
eye-closure alarm and does not claim a validated clinical yawn diagnosis.
"""
from collections import deque
import math


class MouthTracker:
    """Track sustained high-MAR episodes on a single observation clock."""

    def __init__(self, *, mar_threshold=0.60, min_duration_s=1.2, recover_s=0.4,
                 max_gap_s=0.25, window_s=120.0):
        values = (mar_threshold, min_duration_s, recover_s, max_gap_s, window_s)
        if any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError("MouthTracker thresholds and durations must be finite and positive")
        self.mar_threshold = float(mar_threshold)
        self.min_duration_s = float(min_duration_s)
        self.recover_s = float(recover_s)
        self.max_gap_s = float(max_gap_s)
        self.window_s = float(window_s)
        self.last = None
        self.track = None
        self.open_since = None
        self.closed_since = None
        self.active = False
        self.episodes = deque()

    def update(self, t, mar, track):
        if not math.isfinite(t):
            raise ValueError("Timestamp must be finite")
        if self.last is not None and t <= self.last:
            raise ValueError("MouthTracker time must strictly increase")
        if mar is not None and (not math.isfinite(mar) or mar < 0):
            raise ValueError("MAR must be finite and nonnegative")

        if track is not None and self.track is not None and track != self.track:
            self.open_since = self.closed_since = None
            self.active = False
            self.episodes.clear()
        if track is not None:
            self.track = track
        if self.last is not None and t - self.last > self.max_gap_s:
            self.open_since = self.closed_since = None
        self.last = t

        event = None
        if mar is None:
            self.open_since = self.closed_since = None
        elif mar >= self.mar_threshold:
            self.closed_since = None
            if self.open_since is None:
                self.open_since = t
            duration = t - self.open_since
            if duration >= self.min_duration_s and not self.active:
                self.active = True
                self.episodes.append(t)
                event = {
                    "kind": "PROLONGED_MOUTH_OPENING",
                    "t": t,
                    "duration_s": duration,
                    "mar": float(mar),
                    "is_yawn_diagnosis": False,
                }
        else:
            self.open_since = None
            if self.closed_since is None:
                self.closed_since = t
            if self.active and t - self.closed_since >= self.recover_s:
                self.active = False

        cutoff = t - self.window_s
        while self.episodes and self.episodes[0] < cutoff:
            self.episodes.popleft()

        return {
            "active": self.active,
            "duration_s": 0.0 if self.open_since is None else t - self.open_since,
            "recent_count": len(self.episodes),
            "window_s": self.window_s,
            "event": event,
        }
