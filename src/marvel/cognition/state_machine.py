"""Operational closure-burden state machine with hysteresis.

Immediate prolonged-closure alarms always take precedence over rolling windows.
The state labels represent measured closure-burden proxies rather than clinical
fatigue diagnoses.
"""
import math


EXPERIMENTAL_FATIGUE_POLICY = {
    "low": 0.10,
    "mild": 0.20,
    "high": 0.35,
    "hold_s": 2.0,
    "recover_s": 3.0,
    "max_gap_s": 0.25,
}

PROPOSAL_TIER_LABELS = {
    "LOW_CLOSURE_BURDEN": "Alert (proxy)",
    "ELEVATED_CLOSURE_BURDEN": "Mild Fatigue (proxy)",
    "HIGH_CLOSURE_BURDEN": "Drowsy (proxy)",
    "PROLONGED_CLOSURE": "Microsleep Alert (proxy)",
    "INSUFFICIENT_WINDOW": "Warming Up",
    "UNKNOWN": "Unknown",
    "UNDECIDED": "Disabled",
}


class FatigueState:
    """Optional operational burden tiers with hysteresis and gap resets."""

    def __init__(self, policy=None):
        self.policy = dict(policy) if policy is not None else None
        if self.policy is not None:
            required = ("low", "mild", "high", "hold_s", "recover_s", "max_gap_s")
            if any(key not in self.policy for key in required):
                raise ValueError("Fatigue policy missing required keys")
            if any(
                not isinstance(self.policy[k], (int, float))
                or isinstance(self.policy[k], bool)
                or not math.isfinite(self.policy[k])
                for k in required
            ):
                raise ValueError("Fatigue policy values must be finite numbers")
            if not 0.0 <= self.policy["low"] < self.policy["mild"] < self.policy["high"] <= 1.0:
                raise ValueError("Expected 0 <= low < mild < high <= 1")
            if min(self.policy["hold_s"], self.policy["recover_s"], self.policy["max_gap_s"]) <= 0:
                raise ValueError("Tier durations must be positive")
        self.state = "UNKNOWN"
        self.candidate = None
        self.since = None
        self.track = None
        self.last = None

    def update(self, t, fraction, alarm, valid, track):
        if self.policy is None:
            return "UNDECIDED"
        if not math.isfinite(t):
            raise ValueError("Timestamp must be finite")
        if self.last is not None and t <= self.last:
            raise ValueError("Time must strictly increase")
        p = self.policy
        if (track is not None and self.track is not None and track != self.track) or (
                self.last is not None and t - self.last > p["max_gap_s"]):
            self.state, self.candidate, self.since = "UNKNOWN", None, None
        if track is not None:
            self.track = track
        self.last = t

        if not valid:
            self.candidate = self.since = None
            return "UNKNOWN"
        if alarm:
            self.state, self.candidate, self.since = "PROLONGED_CLOSURE", None, None
            return self.state
        if fraction is None:
            self.candidate = self.since = None
            return "INSUFFICIENT_WINDOW"
        if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
            raise ValueError("Closure fraction outside [0, 1]")

        if fraction >= p["high"]:
            desired = "HIGH_CLOSURE_BURDEN"
        elif fraction >= p["mild"]:
            desired = "ELEVATED_CLOSURE_BURDEN"
        elif fraction <= p["low"]:
            desired = "LOW_CLOSURE_BURDEN"
        else:
            desired = self.state if self.state in (
                "LOW_CLOSURE_BURDEN",
                "ELEVATED_CLOSURE_BURDEN",
                "HIGH_CLOSURE_BURDEN",
            ) else "LOW_CLOSURE_BURDEN"

        if desired == self.state:
            self.candidate = self.since = None
        else:
            if desired != self.candidate:
                self.candidate, self.since = desired, t
            required = p["recover_s"] if desired == "LOW_CLOSURE_BURDEN" else p["hold_s"]
            if t - self.since >= required:
                self.state, self.candidate, self.since = desired, None, None
        return self.state
