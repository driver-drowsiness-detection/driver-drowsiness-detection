"""Bilateral classification on CEW stills or reviewed recorder frames."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from monitor import ROOT, verified_profile
from marvel.cognition.camera_pipeline import CameraCognition
from marvel.cognition.cnn_inference import OpenCVCNN, sha256
from marvel.contracts import Frame
from marvel.perception.config import load_config
from marvel.perception.detection import Detector
from marvel.training.dataset import read_manifest


def ratio(n, d):
    return n / d if d else None


def summarize(pairs):
    c = Counter(pairs)
    tp, tn = c["CLOSED", "CLOSED"], c["OPEN", "OPEN"]
    fp, fn = c["OPEN", "CLOSED"], c["CLOSED", "OPEN"]
    unknown_closed, unknown_open = c["CLOSED", "UNKNOWN"], c["OPEN", "UNKNOWN"]
    return dict(total=len(pairs), tp=tp, tn=tn, fp=fp, fn=fn,
                unknown_open=unknown_open, unknown_closed=unknown_closed,
                coverage=ratio(tp + tn + fp + fn, len(pairs)),
                precision=ratio(tp, tp + fp), recall_when_known=ratio(tp, tp + fn),
                f1_when_known=ratio(2 * tp, 2 * tp + fp + fn),
                recall_including_unknown=ratio(tp, tp + fn + unknown_closed))


def compare(samples):
    results, common = defaultdict(list), defaultdict(list)
    for label, modes in samples:
        states = {name: mode["decision"]["observation"] for name, mode in modes.items()}
        if set(states) != {"ear", "cnn", "fusion"}:
            raise ValueError("All three modes required")
        for name, state in states.items():
            results[name].append((label, state))
            if "UNKNOWN" not in states.values():
                common[name].append((label, state))
    if not results:
        raise ValueError("No labelled pairs")
    return {name: dict(all_faces=summarize(pairs), jointly_decided=summarize(common[name]))
            for name, pairs in results.items()}


def validation_weights(samples, settings):
    """Change only the CNN weight. Count every abstention against its true class."""
    from marvel.contracts import Estimate, bilateral
    from marvel.cognition.ear_classifier import probability
    from marvel.cognition.fusion import combine, score_state

    results = defaultdict(list)
    for label, modes in samples:
        ears = [probability(Estimate(**e), settings["ear_calibration"]) for e in modes["ear"]["estimates"]]
        cnns = [Estimate(**e) for e in modes["cnn"]["estimates"]]
        if (len(ears) != 2 or len(cnns) != 2 or {e.side for e in ears} != {"left", "right"}
                or [e.side for e in ears] != [e.side for e in cnns]):
            raise ValueError("Two aligned eyes required, including invalid estimates")
        for alpha in (0, .25, .5, .75, 1):
            states = [score_state(combine(e, c, alpha=alpha), settings["fusion_threshold"])
                      if e.valid and c.valid else "UNKNOWN" for e, c in zip(ears, cnns)]
            results[alpha].append((label, bilateral(*states)))
    grid = []
    for alpha, pairs in results.items():
        counts = summarize(pairs)
        closed = counts["tp"] + counts["fn"] + counts["unknown_closed"]
        opened = counts["total"] - closed
        if not closed or not opened:
            raise ValueError("Both source classes required")
        balanced = .5 * (counts["tp"] / closed + counts["tn"] / opened)
        grid.append(dict(alpha=alpha, balanced_correct=balanced, **counts))
    if not grid:
        raise ValueError("No validation pairs")
    return dict(grid=grid, threshold=settings["fusion_threshold"], deployed_alpha=settings["alpha"],
                objective="highest mean of correct fractions across both classes, unknown counts as incorrect",
                candidate=max(grid, key=lambda row: row["balanced_correct"])["alpha"],
                runtime_settings_adopted=False, event_accuracy_evaluated=False)


def cew_samples(folder, bundle, split=None):
    import cv2
    from inspect_cew_release import inspect_release

    config = load_config("configs/runtime.yaml", ROOT)
    cnn = OpenCVCNN(ROOT / bundle["onnx"], bundle["checkpoint_sha256"])
    comparison = json.loads((ROOT / bundle["comparison"]).read_text())
    policy = {key.replace("-seconds", "-s").replace("-", "_"): value
              for key, value in bundle["policy"].items()}
    pipeline = CameraCognition(policy=policy, run_id="cew", model=cnn,
                               cnn_threshold=bundle["cnn_threshold"], comparison=comparison)
    rows, _ = inspect_release(folder)
    if split:
        from prepare_rgb import cew_split
        rows = [row for row in rows if cew_split(row) == split]
    detector = Detector(config["landmarker"], config["driver_roi"], config["quality"])
    try:
        for i, row in enumerate(rows):
            detector.invalidate()
            image = cv2.imread(row["image_path"])
            if image is None:
                raise ValueError("CEW image unreadable")
            frame = Frame(str(i), float(i), image)
            eyes, status, metrics = detector.process(frame)
            result = pipeline.update(frame.sample_id, frame.t, eyes, status, metrics, image.shape)
            yield row["source_face_class"].upper(), result["modes"]
    finally:
        detector.close()


def reviewed_samples(manifest, log, recording):
    # Match on path, time and side. Never fill blanks with recorder prompts.
    groups = defaultdict(dict)
    for row in read_manifest(manifest):
        if row["label_source"] != "human" or row.get("annotation_status") != "reviewed":
            raise ValueError("Reviewed human labels required")
        if row["eye_side"] not in ("left", "right"):
            raise ValueError("Reviewed left and right labels required")
        key = (row["frame_path"], float(row["timestamp_s"]))
        if row["eye_side"] in groups[key]:
            raise ValueError("Repeated frame label")
        groups[key][row["eye_side"]] = row["label"]
    labels = {}
    with recording.open(encoding="utf-8-sig", newline="") as stream:
        for item in csv.DictReader(stream):
            key = (str((recording.parent / item["frame_path"]).resolve()), float(item["timestamp_s"]))
            if key in groups:
                pair = groups.pop(key)
                if len(pair) == 2 and pair["left"] == pair["right"] and pair["left"]:
                    labels[int(item["saved_index"])] = (key[1], "CLOSED" if pair["left"] == "1" else "OPEN")
    if groups:
        raise ValueError("Labels from another recording")
    with log.open(encoding="utf-8") as stream:
        header = json.loads(next(stream))
        if header["synthetic"] or header["recording_sha256"] != sha256(recording):
            raise ValueError("Expected a matching single recording")
        end = None
        for line in stream:
            row = json.loads(line)
            if row["run_id"] != header["run_id"] or end:
                raise ValueError("Mixed runs")
            if row["type"] == "run_end":
                end = row
            if row["type"] == "observation" and row["frame_index"] in labels:
                t, label = labels.pop(row["frame_index"])
                if row["t"] != t:
                    raise ValueError("Mismatched frame time")
                yield label, row["modes"]
        if labels or not end or end.get("media_exhausted") is False:
            raise ValueError("Incomplete reviewed replay")
        if "images_sha256" in end:
            from marvel.perception.recording import frame_index, image_digest
            if end["images_sha256"] != image_digest(frame_index(recording)):
                raise ValueError("Recording images differ from the replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cew", type=Path)
    source.add_argument("--reviewed", type=Path, nargs=3, metavar=("PREPARED", "LOG", "FRAMES"))
    parser.add_argument("--split", choices=("validation", "test"), help="CEW source groups")
    parser.add_argument("--weights", action="store_true", help="Compare fusion weights on CEW validation only")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.weights and (not args.cew or args.split != "validation"):
        parser.error("A weight comparison requires CEW validation only")
    if args.cew:
        bundle = verified_profile("configs/runtime.yaml")
        if bundle.get("channels") == 3 and not args.split:
            parser.error("RGB training used CEW. Choose --split validation or --split test")
        samples = cew_samples(args.cew, bundle, args.split)
        meta = dict(source="CEW face classes, unresolved identity overlap",
                    split=args.split or "all", bundle=bundle["id"])
    else:
        if args.split:
            parser.error("--split only applies to CEW")
        samples = reviewed_samples(*args.reviewed)
        meta = dict(source="reviewed matching bilateral labels", log_sha256=sha256(args.reviewed[1]),
                    manifest_sha256=sha256(args.reviewed[0]))
    if args.weights:
        samples = list(samples)
        settings = json.loads((ROOT / bundle["comparison"]).read_text(encoding="utf-8"))
        meta["weights"] = validation_weights(samples, settings)
    result = dict(**meta, modes=compare(samples))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
