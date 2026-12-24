"""Summarize measured runtime JSONL; no inferred accuracy or sensor latency."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics


def describe(values):
    if not values:
        return None
    values = sorted(values)
    return dict(n=len(values), median=statistics.median(values),
                p95=values[max(0, math.ceil(.95 * len(values)) - 1)], maximum=max(values))


def summarize(path):
    counts, events, valid = Counter(), Counter(), Counter()
    audio = Counter()
    voice_statuses = Counter()
    voice_sources = Counter()
    voice_generation_s = []
    voice_warnings = []
    tiers = {}
    mouth_openings = 0
    latency, age, frames, end, header = [], [], 0, None, None
    observations, previous, modes = 0, None, None
    processing, lag, timing = [], [], []
    start = None
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if end or (header and (row["type"] == "run" or row.get("run_id") != header.get("run_id"))):
                raise ValueError("Mixed runs or records after completion")
            if row["type"] == "run":
                header = row
            elif not header:
                raise ValueError("Missing run header")
            elif row["type"] == "run_end":
                end = row
            elif row["type"] == "actuation":
                audio[row["status"]] += 1
            elif row["type"] == "voice":
                status = row.get("status")
                if status:
                    voice_statuses[status] += 1
                if status == "generated":
                    src = row.get("source")
                    if src:
                        voice_sources[src] += 1
                    gen_s = row.get("generation_s")
                    if isinstance(gen_s, (int, float)) and math.isfinite(gen_s):
                        voice_generation_s.append(float(gen_s))
                    voice_warnings.append(
                        dict(
                            event_id=row.get("event_id"),
                            source=src,
                            scenario=row.get("scenario"),
                            text=row.get("text"),
                            generation_s=gen_s,
                        )
                    )
            elif row["type"] == "observation":
                observations += 1
                if "t" in row:
                    if not math.isfinite(row["t"]) or (previous is not None and row["t"] <= previous):
                        raise ValueError("Nonincreasing observation clock")
                    previous = row["t"]
                current = set(row.get("modes", {}))
                if modes is not None and modes != current:
                    raise ValueError("Comparison modes changed during the run")
                modes = current
                counts[row["face_status"]] += 1
                mouth = row.get("mouth") or {}
                if mouth.get("event"):
                    mouth_openings += 1
                if "cognition_ms" in row or "frame_index" in row:
                    if row.get("frame_index", frames) != frames:
                        raise ValueError("Missing or repeated frame index")
                    frames += 1
                    if "cognition_ms" in row:
                        latency.append(row["cognition_ms"])
                    if "processing_ms" in row:
                        processing.append(row["processing_ms"])
                    if start is None:
                        start = row.get("t")
                    if header.get("paced") and "elapsed_s" in row:
                        lag.append(row["elapsed_s"] - (row["t"] - start))
                    if "t" in row:
                        timing.append(row["t"])
                if row.get("decision_age_s") is not None:
                    age.append(row["decision_age_s"])
                for mode, result in row.get("modes", {}).items():
                    valid[mode] += int(result["decision"]["observation"] != "UNKNOWN")
                    tier = result.get("tier")
                    if tier and tier != "UNDECIDED":
                        tiers.setdefault(mode, Counter())[tier] += 1
                    for event in result["decision"]["events"]:
                        events[mode + ":" + event["kind"]] += 1
    if header is None or end is None or not frames or end.get("frames", frames) != frames:
        raise ValueError("A completed runtime log with run and run_end is required")
    elapsed = end.get("loop_seconds")
    voice_summary = (
        dict(
            statuses=dict(voice_statuses),
            sources=dict(voice_sources),
            generation_s=describe(voice_generation_s),
            warnings=voice_warnings,
        )
        if voice_statuses
        else None
    )
    return dict(schema=1, source=str(path), synthetic=header["synthetic"],
                source_kind=header["source_kind"], frames=frames, loop_seconds=elapsed,
                observations=observations, heartbeats=observations-frames,
                bundle_id=header.get("bundle_id"), alert_mode=header.get("alert_mode"),
                audio_enabled=header.get("audio_enabled", False), audio_calls=dict(audio),
                voice_mode=header.get("voice_mode"), voice_backend=header.get("voice_backend"),
                voice_summary=voice_summary,
                tiers_by_mode={m: dict(c) for m, c in tiers.items()} if tiers else None,
                prolonged_mouth_openings=mouth_openings,
                media_exhausted=end.get("media_exhausted"),
                processed_frames_per_second=frames / elapsed if elapsed and elapsed > 0 else None,
                onnx_sha256=(header.get("cnn") or {}).get("sha256"),
                sample_span_s=timing[-1] - timing[0] if timing else None,
                perception_through_decision_ms=describe(processing),
                paced_decision_lag_s=describe(lag), last_paced_lag_s=lag[-1] if lag else None,
                cognition_ms=describe(latency), estimated_read_completion_to_decision_s=describe(age),
                observations_by_status=dict(counts), valid_observations_by_mode=dict(valid),
                events=dict(events), active_episodes=end.get("active_episodes"),
                accuracy_evaluated=False, memory_measured=False, temperature_measured=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = summarize(args.log)
    with args.output.open("x", encoding="utf-8") as target:
        json.dump(result, target, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
