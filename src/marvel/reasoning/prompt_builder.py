"""Structured telemetry prompt building and strict warning validation."""
import math
import re

FALLBACK = "Your eyes stayed closed; please stop in a safe place and take a break."
UNAVAILABLE_FALLBACK = (
    "Driver monitoring is unavailable; please check the camera when safely stopped."
)

WARNINGS_BY_SCENARIO = {
    "first_closure": (
        "Please pull over when safe and take a break.",
        "When it is safe, please stop and take a break.",
    ),
    "extended_closure": (
        "Prolonged eye closure detected; please pull over when safe and rest.",
        "Your eyes stayed closed for several seconds; please stop somewhere safe and take a break.",
    ),
    "repeated_closure": (
        "Repeated eye closures detected; please pull over at the next safe place and rest.",
        "Your eyes have closed multiple times; please stop somewhere safe and take a break.",
    ),
    "closure_with_mouth_opening": (
        "Prolonged eye closure and frequent mouth opening detected; please pull over when safe and rest.",
        "Eye closure and repeated mouth opening observed; please stop in a safe place and take a break.",
    ),
    "monitoring_unavailable": (
        "Driver monitoring is unavailable; please check the camera when safely stopped.",
    ),
}

WARNINGS = tuple(
    sentence
    for key in (
        "first_closure",
        "extended_closure",
        "repeated_closure",
        "closure_with_mouth_opening",
    )
    for sentence in WARNINGS_BY_SCENARIO[key]
)

ALL_APPROVED_WARNINGS = WARNINGS + WARNINGS_BY_SCENARIO["monitoring_unavailable"]

SUPPORTED_KINDS = ("PROLONGED_CLOSURE", "MONITORING_UNAVAILABLE")

_FORBIDDEN_PATTERNS = (
    r"\bdo\s+not\b",
    r"\bdon['’]t\b",
    r"\bnever\b",
    r"\bunsafe\b",
    r"\bnot\s+safe\b",
    r"\bno\s+need\b",
    r"\bcontinue\s+driving\b",
    r"\bkeep\s+driving\b",
    r"\bspeed\s+up\b",
    r"\bclose\s+your\s+eyes\b",
    r"\basleep\b",
    r"\bmicrosleep\b",
    r"\bunconscious\b",
    r"\bdiagnos",
    r"\bignore\b",
    r"\brepeat\s+this\b",
    r"\bwarning\s*:",
)
_FORBIDDEN_RE = re.compile("|".join(_FORBIDDEN_PATTERNS), re.IGNORECASE)
_ALLOWED_CHARS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ,;'\-.!?]*$")


def validate_event(event):
    """Validate event identity and optional measured telemetry fields."""
    if not isinstance(event, dict):
        raise ValueError("Event must be a dictionary")
    kind = event.get("kind")
    if kind not in SUPPORTED_KINDS:
        raise ValueError("Voice requires a supported monitoring event kind")
    if not isinstance(event.get("event_id"), str) or not event["event_id"].strip():
        raise ValueError("Voice event requires a nonempty event_id")
    episode_id = event.get("episode_id")
    if kind == "PROLONGED_CLOSURE":
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("Voice requires a confirmed closure event with identifiers and duration")
        closure_s = event.get("closure_s")
        if (not isinstance(closure_s, (int, float)) or isinstance(closure_s, bool)
                or not math.isfinite(closure_s) or closure_s <= 0):
            raise ValueError("Voice requires a confirmed closure event with identifiers and duration")
    else:
        if episode_id is not None and (not isinstance(episode_id, str) or not episode_id.strip()):
            raise ValueError("episode_id must be a nonempty string or None")
        closure_s = event.get("closure_s", 0.0)
        if (not isinstance(closure_s, (int, float)) or isinstance(closure_s, bool)
                or not math.isfinite(closure_s) or closure_s < 0):
            raise ValueError("closure_s must be finite and nonnegative")

    episode_count = event.get("episode_count")
    if episode_count is not None and (
            not isinstance(episode_count, int) or isinstance(episode_count, bool) or episode_count < 1):
        raise ValueError("episode_count must be a positive integer")

    closure_fraction = event.get("closure_fraction")
    if closure_fraction is not None and (
            not isinstance(closure_fraction, (int, float)) or isinstance(closure_fraction, bool)
            or not math.isfinite(closure_fraction) or not 0.0 <= closure_fraction <= 1.0):
        raise ValueError("closure_fraction must be in [0, 1]")

    yawn_count = event.get("yawn_count")
    if yawn_count is not None and (
            not isinstance(yawn_count, int) or isinstance(yawn_count, bool) or yawn_count < 0):
        raise ValueError("yawn_count must be a nonnegative integer")

    mar = event.get("mar")
    if mar is not None and (
            not isinstance(mar, (int, float)) or isinstance(mar, bool)
            or not math.isfinite(mar) or mar < 0):
        raise ValueError("mar must be finite and nonnegative")


def classify_scenario(event):
    """Map validated telemetry to a deterministic operational scenario."""
    validate_event(event)
    if event["kind"] == "MONITORING_UNAVAILABLE":
        return "monitoring_unavailable"
    episode_count = event.get("episode_count") or 1
    yawn_count = event.get("yawn_count") or 0
    mar = event.get("mar")
    closure_s = float(event["closure_s"])
    tier = event.get("tier")
    closure_fraction = event.get("closure_fraction")
    if episode_count >= 2:
        return "repeated_closure"
    if yawn_count >= 1 or (mar is not None and mar >= 0.65):
        return "closure_with_mouth_opening"
    if (closure_s >= 2.5 or tier == "HIGH_CLOSURE_BURDEN"
            or (closure_fraction is not None and closure_fraction >= 0.35)):
        return "extended_closure"
    return "first_closure"


def fallback_for_event(event):
    """Return the fixed fallback appropriate for the event kind and scenario."""
    if isinstance(event, dict) and event.get("kind") == "MONITORING_UNAVAILABLE":
        return UNAVAILABLE_FALLBACK
    return FALLBACK


def telemetry_summary(event):
    """Extract only allowed measured telemetry fields (never raw frames or paths)."""
    validate_event(event)
    summary = {
        "kind": event["kind"],
        "scenario": classify_scenario(event),
        "closure_s": round(float(event.get("closure_s", 0.0)), 2),
        "episode_count": int(event.get("episode_count") or 1),
    }
    if event.get("mode"):
        summary["mode"] = str(event["mode"])
    if event.get("tier"):
        summary["tier"] = str(event["tier"])
    if event.get("closure_fraction") is not None:
        summary["closure_fraction"] = round(float(event["closure_fraction"]), 3)
    if event.get("yawn_count") is not None:
        summary["mouth_openings"] = int(event["yawn_count"])
    if event.get("mar") is not None:
        summary["mar"] = round(float(event["mar"]), 2)
    return summary


def build_messages(event):
    """Build a compact few-shot prompt tailored for small local instruction models."""
    validate_event(event)
    info = telemetry_summary(event)
    scenario = info["scenario"]
    options = WARNINGS_BY_SCENARIO[scenario]

    if event["kind"] == "MONITORING_UNAVAILABLE":
        return [
            {
                "role": "system",
                "content": (
                    "You are an in-cabin driver monitoring voice assistant. "
                    "Reply with ONLY one short spoken safety sentence. "
                    "Do not repeat the telemetry or add labels."
                ),
            },
            {
                "role": "user",
                "content": "Event: camera monitoring unavailable.",
            },
            {
                "role": "assistant",
                "content": WARNINGS_BY_SCENARIO["monitoring_unavailable"][0],
            },
            {
                "role": "user",
                "content": "Event: monitoring unavailable for the driver camera.",
            },
        ]

    context_parts = [f"closure={info['closure_s']:.2f}s", f"alerts={info['episode_count']}"]
    if info.get("tier") and info["tier"] not in ("UNDECIDED", "UNKNOWN", "INSUFFICIENT_WINDOW"):
        context_parts.append(f"tier={info['tier']}")
    if "closure_fraction" in info:
        context_parts.append(f"recent_closure={int(round(info['closure_fraction'] * 100))}%")
    if info.get("mouth_openings"):
        context_parts.append(f"mouth_openings={info['mouth_openings']}")
    elif "mar" in info and info["mar"] >= 0.65:
        context_parts.append(f"mar={info['mar']:.2f}")
    telemetry_line = ", ".join(context_parts)

    return [
        {
            "role": "system",
            "content": (
                "You are an in-cabin driver safety voice assistant. "
                "Output ONLY the exact warning sentence from the Warning field. "
                "Do not shorten, diagnose, or echo telemetry."
            ),
        },
        {
            "role": "user",
            "content": "Telemetry: closure=1.50s, alerts=1\nWarning: " + WARNINGS_BY_SCENARIO["first_closure"][1],
        },
        {
            "role": "assistant",
            "content": WARNINGS_BY_SCENARIO["first_closure"][1],
        },
        {
            "role": "user",
            "content": f"Telemetry: {telemetry_line}\nWarning: {options[0]}",
        },
    ]


def _normalize(text):
    return " ".join(text.strip().strip('"').strip("'").split())


def _is_single_sentence(text):
    stripped = text.rstrip(".!?")
    return not any(mark in stripped for mark in (".", "!", "?", "\n", "\r"))


def checked_wording(text, kind="PROLONGED_CLOSURE", *, allow_validated_freeform=False):
    """Validate LLM output before speech synthesis.

    By default only approved complete sentences may reach the speech adapter.
    When ``allow_validated_freeform=True``, a single concise sentence that passes
    strict safety and actionability checks is also accepted.
    """
    fallback = UNAVAILABLE_FALLBACK if kind == "MONITORING_UNAVAILABLE" else FALLBACK
    if not isinstance(text, str) or not text.strip():
        return fallback, "fixed_fallback"

    cleaned = _normalize(text)
    normalized = cleaned.rstrip(".!?").casefold()
    approved = (
        WARNINGS_BY_SCENARIO["monitoring_unavailable"]
        if kind == "MONITORING_UNAVAILABLE"
        else WARNINGS
    )
    for warning in approved:
        if normalized == warning.rstrip(".!?").casefold():
            return warning, "local_llm"

    if not allow_validated_freeform:
        return fallback, "fixed_fallback"

    words = cleaned.split()
    if (not 6 <= len(words) <= 26 or len(cleaned) > 180
            or not _ALLOWED_CHARS_RE.fullmatch(cleaned)
            or not _is_single_sentence(cleaned)
            or _FORBIDDEN_RE.search(cleaned)):
        return fallback, "fixed_fallback"

    lower = cleaned.casefold()
    if kind == "MONITORING_UNAVAILABLE":
        has_context = any(k in lower for k in ("camera", "monitoring", "sensor"))
        has_safe = bool(re.search(r"\b(?:safe|safely)\b", lower))
        if has_context and has_safe:
            return cleaned if cleaned[-1] in ".!?" else cleaned + ".", "local_llm"
        return fallback, "fixed_fallback"

    has_safe = bool(re.search(r"\b(?:safe|safely)\b", lower))
    has_action = bool(re.search(r"\b(?:stop|pull over|take a break|rest)\b", lower))
    if has_safe and has_action:
        return cleaned if cleaned[-1] in ".!?" else cleaned + ".", "local_llm"
    return fallback, "fixed_fallback"
