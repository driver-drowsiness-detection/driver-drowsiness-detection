"""Compare two complete replays across machines, playback speeds or alert sources."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from evaluate_events import policy_digest


def read_replay(path):
    decisions = []
    with path.open(encoding="utf-8") as stream:
        header = json.loads(next(stream, "{}"))
        kind = header.get("source_kind")
        if header.get("type") != "run" or kind not in ("frames", "video") or not header.get("run_id"):
            raise ValueError("A recorded media run is required")
        end = None
        previous = None
        for line in stream:
            item = json.loads(line)
            if end or item["run_id"] != header["run_id"] or item["type"] == "run":
                raise ValueError("Mixed runs")
            if item["type"] == "run_end":
                end = item
            if item["type"] != "observation":
                continue
            t = item["t"]
            if (item["frame_index"] != len(decisions) or not math.isfinite(t)
                    or previous is not None and t <= previous or item["synthetic"] is not header["synthetic"]):
                raise ValueError("Inconsistent sample identity or clock")
            previous = t
            values = {}
            for mode, branch in item["modes"].items():
                d = branch["decision"]
                if any(e["mode"] != mode or e["t"] != t for e in d["events"]):
                    raise ValueError("Event outside its decision")
                values[mode] = (d["observation"], d["state"], d["alarm_active"],
                                tuple(e["kind"] for e in d["events"]))
            if set(values) != {"ear", "cnn", "fusion"}:
                raise ValueError("Replays must include all three modes")
            decisions.append((t, values))
    if not end or not decisions or end["frames"] != len(decisions) or end.get("media_exhausted") is not True:
        raise ValueError("Replay did not reach the end of the media")
    identity = {k: header[k] for k in ("source_kind", "bundle_id", "synthetic", "passes")}
    identity["policy"] = policy_digest(header)
    if kind == "frames":
        identity.update(recording=header["recording_sha256"], images=end["images_sha256"])
        if not identity["recording"] or not identity["images"]:
            raise ValueError("Missing frame identity")
    else:
        identity.update(video=header["video_sha256"])
        if not identity["video"]:
            raise ValueError("Missing video identity")
    return identity, decisions


def compare(reference, candidate):
    config, first = read_replay(reference)
    other, second = read_replay(candidate)
    if config != other or len(first) != len(second):
        raise ValueError("Inputs, models, policy or frame counts differ")
    differences = Counter()
    earliest = None
    for i, ((t, modes), (u, results)) in enumerate(zip(first, second)):
        if not math.isclose(t, u, abs_tol=1e-6, rel_tol=0):
            raise ValueError(f"Source clock mismatch at frame {i}")
        for mode in modes:
            if modes[mode] != results[mode]:
                differences[mode] += 1
                if earliest is None:
                    earliest = dict(frame=i, t=t, mode=mode, expected=modes[mode], actual=results[mode])
    return dict(bundle=config["bundle_id"], frames=len(first), synthetic=config["synthetic"],
                passes=config["passes"], decisions_match=not differences,
                different_frames_by_mode=dict(differences), first_difference=earliest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = compare(args.reference, args.candidate)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2))
    if not result["decisions_match"]:
        raise SystemExit(1)
