"""Pool scored recorder sessions within one participant partition and detector profile."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from evaluate_events import score
from profile_runtime import describe


def pool(clips):
    # A 10 second clip and a 5 minute clip must contribute their actual durations.
    span = sum(clip["span_s"] for clip in clips)
    modes = {}
    for name in ("ear", "cnn", "fusion"):
        results = [clip["modes"][name] for clip in clips]
        counts = {key: sum(r[key] for r in results) for key in
                  ("truth_events", "detected", "missed", "duplicates", "unscorable_alerts",
                   "false_alerts", "negative_seconds", "observed_negative_seconds")}
        events = counts["truth_events"]
        negative = counts["observed_negative_seconds"]
        valid = sum(clip["span_s"] * r["observation_coverage"] for clip, r in zip(clips, results))
        modes[name] = dict(**counts, recall=counts["detected"] / events if events else None,
            false_per_observed_negative_hour=counts["false_alerts"] * 3600 / negative if negative else None,
            observation_coverage=valid / span,
            onset_to_alert_s=describe([t for r in results for t in r["onset_to_alert_s"]]))
    return dict(sessions=len(clips), span_s=span, modes=modes)


def study(pairs, split):
    groups = defaultdict(list)
    seen_sessions, seen_media = set(), set()
    clips = []
    for log, labels in pairs:
        annotation = json.loads(labels.read_text(encoding="utf-8"))
        if (annotation.get("kind") != "human_intervals" or annotation.get("synthetic") is not False
                or annotation.get("split") != split):
            raise ValueError("Use human interval exports from one declared partition")
        result = score(log, annotation)
        if set(result["modes"]) != {"ear", "cnn", "fusion"} or not result["bundle_id"]:
            raise ValueError("A versioned comparison of all three modes is required")
        if clips and result["policy_sha256"] != clips[0]["policy_sha256"]:
            raise ValueError("Different model or prediction policy")
        if annotation["session_id"] in seen_sessions or result["images_sha256"] in seen_media:
            raise ValueError("Repeated session or image sequence")
        seen_sessions.add(annotation["session_id"])
        seen_media.add(result["images_sha256"])
        clips.append(result)
        groups[annotation["subject_id"]].append(result)
    if not clips:
        raise ValueError("At least one reviewed session is required")
    return dict(bundle_id=clips[0]["bundle_id"], policy_sha256=clips[0]["policy_sha256"],
                split=split, participants=len(groups), pooled=pool(clips),
                by_participant=[pool(group) for group in groups.values()],
                log_sha256=[c["log_sha256"] for c in clips])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pair", type=Path, nargs=2, action="append", required=True, metavar=("LOG", "LABELS"))
    parser.add_argument("--split", choices=("calibration", "validation", "test"), required=True)
    args = parser.parse_args()
    result = study(args.pair, args.split)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result["pooled"], indent=2))
