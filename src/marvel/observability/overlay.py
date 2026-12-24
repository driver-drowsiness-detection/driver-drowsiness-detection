import math

import cv2
import numpy as np
from marvel.cognition.state_machine import PROPOSAL_TIER_LABELS
from marvel.perception.crops import eye_box


def draw_monitor(frame, eyes, record, bundle_id, fps, voice_status=None):
    """Keep the face clear and the selected alert source distinct from comparisons."""
    image = frame.image.copy()
    if record["face_status"] in ("valid", "invalid_eye"):
        for eye in eyes:
            if eye.geometry_ok:
                for x, y in eye.points:
                    cv2.circle(image, (round(x), round(y)), 1, (200, 255, 115), -1)
    width = max(600, image.shape[1])
    tier = record.get("tier")
    show_tier = bool(tier and tier != "UNDECIDED")
    extra_lines = int(show_tier) + int(bool(voice_status))
    panel = np.full((104 + 23 * (len(record["modes"]) + extra_lines), width, 3), (35, 26, 21), np.uint8)

    def line(y, text, color=(235, 228, 218), scale=.51):
        cv2.putText(panel, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    decision = record["decision"]
    mode = record["alert_mode"]
    color = (92, 112, 255) if decision["alarm_active"] else (130, 227, 145)
    if decision["observation"] == "UNKNOWN":
        color = (64, 193, 255)
    line(24, f"{mode.upper()}   {decision['state']}   |   closure {decision['closure_s']:.2f} s"
         f"   |   {record['face_status']}", color, .59)
    mar = "?" if record["mar"] is None else f"{record['mar']:.2f}"
    rolling = record["rolling"]
    frac = f"  |  closure_frac {rolling['closure_fraction']:.0%}" if rolling.get("ready") and rolling.get("closure_fraction") is not None else ""
    mouth_n = (record.get("mouth") or {}).get("recent_count", 0)
    mouth_txt = f"  |  mouth_open {mouth_n}" if mouth_n else ""
    line(48, f"MAR {mar}{mouth_txt}   |   cov {rolling['coverage']:.0%}{frac}   |   {fps:.1f} fps")
    cursor = 73
    for name, result in record["modes"].items():
        scores = {e["side"]: f"{e['value']:.3f}" for e in result["estimates"] if e["valid"]}
        line(cursor, f"{name.upper():8}  L {scores.get('left', '?')}   R {scores.get('right', '?')}"
             f"     {result['decision']['observation']}")
        cursor += 23
    if show_tier:
        label = PROPOSAL_TIER_LABELS.get(tier, tier)
        line(cursor, f"TIER     {tier}  ({label})", (255, 215, 130), .49)
        cursor += 23
    if voice_status:
        clipped = voice_status if len(voice_status) <= 68 else voice_status[:65] + "..."
        line(cursor, f"VOICE    {clipped}", (175, 232, 255), .46)
    line(len(panel) - 12, f"MARVEL   {bundle_id or 'custom'}   |   experimental   |   Q quit", (195, 176, 146), .46)
    canvas = np.zeros((len(image) + len(panel), width, 3), np.uint8)
    x = (width - image.shape[1]) // 2
    canvas[:len(image), x:x+image.shape[1]] = image
    canvas[len(image):] = panel
    return canvas


def draw_preview(frame, eyes, status, fps, age, metrics=None):
    canvas = frame.image.copy()
    lines = [
        f"frame={frame.sample_id}  processed FPS={fps:.1f}",
        f"status={status}  read age={age:.3f}s  q=quit",
    ]
    for eye in eyes:
        color = (0, 200, 0) if eye.crop_ok else (0, 0, 255)
        box = eye_box(eye.points)
        if box is not None:
            x0, y0, x1, y1 = box
            cv2.rectangle(canvas, (x0, y0), (x1 - 1, y1 - 1), color, 1)
        for x, y in eye.points:
            if math.isfinite(x) and math.isfinite(y):
                if 0 <= x < canvas.shape[1] and 0 <= y < canvas.shape[0]:
                    cv2.circle(canvas, (round(x), round(y)), 2, color, -1)
        state = "VALID" if eye.crop_ok else "INVALID"
        lines.append(f"{eye.side}: {state} {' '.join(eye.reasons)}")
        scores = (metrics or {}).get(eye.side, {})
        if scores:
            lines.append(f"  mean={scores['brightness']:.1f} sharpness={scores['sharpness']:.1f}")
    if not eyes and status != "camera_only":
        lines.append("left: INVALID   right: INVALID")

    for index, text in enumerate(lines):
        position = (10, 25 + 25 * index)
        cv2.putText(canvas, text, position, cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 0), 3)
        cv2.putText(canvas, text, position, cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1)
    return canvas


def eye_panels(eyes):
    """Pure panel builder so clearing stale crops is covered by tests."""
    panels = {}
    lookup = {eye.side: eye for eye in eyes}
    for side in ("left", "right"):
        panel = np.zeros((160, 320, 3), dtype=np.uint8)
        eye = lookup.get(side)
        if eye is not None and eye.crop_ok and eye.crop is not None:
            height, width = eye.crop.shape[:2]
            scale = min(320 / width, 160 / height)
            small = cv2.resize(eye.crop, (max(1, int(width * scale)),
                                         max(1, int(height * scale))))
            h, w = small.shape[:2]
            y, x = (160 - h) // 2, (320 - w) // 2
            panel[y:y+h, x:x+w] = small
        else:
            cv2.putText(panel, "UNAVAILABLE", (20, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        panels[side] = panel
    return panels


def show_eyes(eyes):
    for side, panel in eye_panels(eyes).items():
        cv2.imshow(f"Subject {side} eye", panel)
