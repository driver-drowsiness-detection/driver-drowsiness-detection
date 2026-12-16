"""Score one completed media run against an exhaustive interval annotation."""
import argparse
from bisect import bisect_right
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from marvel.cognition.cnn_inference import sha256


def evaluate(rows, intervals, max_gap, mode):
    if not intervals or len(rows) < 2 or not math.isfinite(max_gap) or max_gap <= 0:
        raise ValueError("Need intervals, two or more frames and a positive maximum gap")
    start = rows[0]["t"]
    starts = []
    for interval in intervals:
        a, b = interval["start"], interval["end"]
        if (interval["label"] not in ("negative", "closure_event", "unscorable")
                or not math.isfinite(a) or not math.isfinite(b) or b <= a or a != start):
            raise ValueError("Intervals must partition the full clip, without gaps or overlaps")
        starts.append(a)
        start = b
    if start != rows[-1]["t"]:
        raise ValueError("Intervals must end at the last media timestamp")
    truth = sum(x["label"] == "closure_event" for x in intervals)
    matched, delays, processing = set(), [], []
    false = duplicates = ignored = 0
    valid_s = negative_s = observed_negative_s = 0.0
    previous = None
    for row in rows:
        t = row["t"]
        decision = row["modes"][mode]["decision"]
        if not math.isfinite(t) or (previous and t <= previous[0]):
            raise ValueError("Observation times must increase")
        index = bisect_right(starts, t) - 1
        if previous:
            pt, prior = previous
            usable = (t - pt <= max_gap and prior["track"] is not None
                      and prior["track"] == decision["track"]
                      and "UNKNOWN" not in (prior["observation"], decision["observation"]))
            if usable:
                valid_s += t - pt
            # A sample interval may straddle an annotation boundary.
            for i in range(bisect_right(starts, pt) - 1, index + 1):
                segment = intervals[i]
                if segment["label"] == "negative":
                    dt = min(t, segment["end"]) - max(pt, segment["start"])
                    negative_s += dt
                    if usable:
                        observed_negative_s += dt
        previous = t, decision
        for event in decision["events"]:
            if event["kind"] != "PROLONGED_CLOSURE":
                continue
            if event["t"] != t or event["mode"] != mode:
                raise ValueError("Mismatched event time or mode")
            interval = intervals[index]
            if interval["label"] == "negative":
                false += 1
            elif interval["label"] == "unscorable":
                ignored += 1
            elif index in matched:
                duplicates += 1
            else:
                matched.add(index)
                delays.append(t - interval["start"])
                processing.append(row.get("processing_ms"))
    return dict(truth_events=truth, detected=len(matched), missed=truth - len(matched),
                recall=len(matched) / truth if truth else None, duplicates=duplicates,
                unscorable_alerts=ignored, false_alerts=false, negative_seconds=negative_s,
                observed_negative_seconds=observed_negative_s,
                false_per_observed_negative_hour=false * 3600 / observed_negative_s if observed_negative_s else None,
                observation_coverage=valid_s / (rows[-1]["t"] - rows[0]["t"]),
                onset_to_alert_s=delays, alert_frame_processing_ms=processing)


def policy_digest(header):
    """Exclude device paths and sound routing. Preserve all settings used for predictions."""
    config = header.get("perception_config", {})
    model = {key: value for key, value in (header.get("cnn") or {}).items() if key != "path"}
    fields = {key: header.get(key) for key in ("bundle_id", "landmark_sha256", "comparison_config",
              "ear_fit_sha256", "experimental_policy", "pose_calibration")}
    fields.update(quality=config.get("quality"), roi=config.get("driver_roi"), model=model)
    return hashlib.sha256(json.dumps(fields, sort_keys=True, allow_nan=False).encode()).hexdigest()


def score(log, annotations):
    with log.open(encoding="utf-8") as stream:
        header = json.loads(next(stream, "{}"))
        if header.get("type") != "run" or not header.get("run_id"):
            raise ValueError("Missing run header")
        rows = []
        end = None
        for line in stream:
            item = json.loads(line)
            if end or item["run_id"] != header["run_id"] or item["type"] == "run":
                raise ValueError("Mixed runs")
            if item["type"] == "observation":
                if (item.get("frame_index", len(rows)) != len(rows)
                        or item.get("synthetic", header["synthetic"]) is not header["synthetic"]
                        or (rows and item["modes"].keys() != rows[0]["modes"].keys())):
                    raise ValueError("Inconsistent samples or comparison modes")
                rows.append(item)
            elif item["type"] == "run_end":
                end = item
    if (header["source_kind"] not in ("frames", "video") or header.get("passes", 1) != 1
            or not end or end["frames"] != len(rows) or not rows or not rows[0]["modes"]
            or end.get("media_exhausted", True) is not True):
        raise ValueError("One completed recording or video run required")
    digest = header.get("recording_sha256" if header["source_kind"] == "frames" else "video_sha256")
    if (not digest or annotations["source_sha256"] != digest or type(header["synthetic"]) is not bool
            or header["synthetic"] is not annotations["synthetic"]):
        raise ValueError("Annotation source or synthetic flag mismatch")
    images = end.get("images_sha256")
    if header["source_kind"] == "frames" and (images != annotations.get("images_sha256")
            or ("media_exhausted" in end and not images)):
        raise ValueError("Recording image digest mismatch. Review the exact replay images")
    gap = header["experimental_policy"]["max_gap_s"]
    close = header["experimental_policy"]["close_s"]
    if annotations["kind"] == "human_intervals":
        if (not images or header["synthetic"] or annotations.get("frame_count") != len(rows)
                or annotations.get("exported") is not True
                or any(not str(annotations.get(key) or "").strip()
                       for key in ("subject_id", "session_id", "reviewer_id"))
                or annotations.get("close_s") != close or annotations.get("max_gap_s") != gap
                or annotations.get("split") not in ("calibration", "validation", "test")
                or annotations.get("predictions_shown") is not False):
            raise ValueError("Review and replay evidence or timing policy mismatch")
        from marvel.event_review import validate_intervals
        validate_intervals(annotations["intervals"], [row["t"] for row in rows], close, gap)
    return dict(synthetic=header["synthetic"], source_sha256=digest,
                policy_sha256=policy_digest(header), span_s=rows[-1]["t"] - rows[0]["t"],
                images_sha256=images, bundle_id=header.get("bundle_id"),
                split=annotations.get("split"), media_exhausted=end.get("media_exhausted"),
                annotation_kind=annotations["kind"], log_sha256=sha256(log),
                close_s=close,
                modes={name: evaluate(rows, annotations["intervals"], gap, name)
                       for name in rows[0]["modes"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    result = score(args.log, json.loads(args.labels.read_text(encoding="utf-8")))
    with args.report.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
