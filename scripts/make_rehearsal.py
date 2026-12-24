"""Construct a scripted blink and closure from two reviewed images for QA."""
import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from marvel.cognition.cnn_inference import sha256
from marvel.perception.recording import frame_index, image_digest
from marvel.training.dataset import read_manifest


def build(manifest, folder):
    groups = defaultdict(list)
    rows = read_manifest(manifest)
    if len({r["session_id"] for r in rows}) != 1 or any(
            r["split"] != "calibration" or r["label_source"] != "human" for r in rows):
        raise ValueError("Use one human reviewed calibration session")
    for row in rows:
        groups[row["sample_id"]].append(row)
    # Pick by time and labels alone. Never use model outputs to construct the test.
    examples = defaultdict(list)
    for pair in groups.values():
        if ({r["eye_side"] for r in pair} == {"left", "right"}
                and len({r["label"] for r in pair}) == 1 and pair[0]["label"]):
            examples[pair[0]["label"]].append((float(pair[0]["timestamp_s"]), pair[0]["frame_path"]))
    if not examples["0"] or not examples["1"]:
        raise ValueError("Need bilateral open and closed examples")
    closed = sorted(examples["1"])[len(examples["1"]) // 2]
    opened = min(examples["0"], key=lambda item: abs(item[0] - closed[0]))
    folder.mkdir(parents=True, exist_ok=False)
    manifest_path = folder / "frames.csv"
    with manifest_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["saved_index", "timestamp_s", "frame_path", "synthetic"])
        for i in range(61):
            image = closed if 10 <= i < 12 or 25 <= i < 50 else opened
            writer.writerow([i, i / 10, os.path.relpath(image[1], folder), "1"])
    labels = dict(kind="scripted_still_frames", synthetic=True, source_sha256=sha256(manifest_path),
                  images_sha256=image_digest(frame_index(manifest_path, synthetic=True)),
                  intervals=[dict(start=0, end=2.5, label="negative"),
                             dict(start=2.5, end=5, label="closure_event"),
                             dict(start=5, end=6, label="negative")])
    (folder / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviewed", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    build(args.reviewed, args.folder)
