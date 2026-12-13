"""Prepare research only RGB pair caches from CEW and RT BENE. No camera data."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
import tarfile

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from marvel.training.transforms import resize_rgb
from download_rt_bene_pilot import FILES, EXTRA_RGB_FILES
from download_landmarker import MODEL_SHA256

SUBJECTS = {"train": (1, 2, 3, 4, 7, 12), "validation": (15, 16), "test": (0, 5)}


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def cew_split(row):
    # CEW does not supply a reliable cross-class person ID. Keep source groups intact.
    label = row["source_face_class"]
    group = row["source_identity_hint"] if label == "open" else row["source_image_group"]
    if not group or label not in ("open", "closed"):
        raise ValueError("CEW needs source identity or image group and face class")
    key = f"marvel-rgb-1/{label}/{group}".encode()
    bucket = int(hashlib.sha256(key).hexdigest(), 16) % 100
    return "train" if bucket < 70 else "validation" if bucket < 85 else "test"


def cew_pairs(folder, excluded):
    summary = json.loads((folder / "summary.json").read_text())
    if summary["perception_probe"]["landmark_model_sha256"] != MODEL_SHA256:
        raise ValueError("Use the versioned runtime landmarker")
    groups = defaultdict(list)
    with (folder / "eye_review_queue.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            groups[row["sha256"]].append(row)
    if len(groups) != 2423:
        raise ValueError("Expected the complete normalized CEW release")
    for key, pair in groups.items():
        a, b = sorted(pair, key=lambda r: r["eye_side"])
        if (a["eye_side"], b["eye_side"]) != ("left", "right") or any(
                a[k] != b[k] for k in ("source_face_class", "source_identity_hint", "source_image_group")):
            raise ValueError("CEW pair mismatch")
        if digest(Path(a["image_path"])) != key:
            raise ValueError("CEW source file changed")
        split = cew_split(a)
        if any(row["crop_ok"] != "1" for row in pair):
            excluded[split + "_cew_invalid_pair"] += 1
            continue
        eyes = [cv2.imread(str(folder / row["crop_path"])) for row in (a, b)]
        yield split, "cew", int(a["source_face_class"] == "closed"), eyes


def rt_pairs(root, split, subject, excluded):
    prefix = f"s{subject:03d}"
    annotations = root / f"{prefix}_blink_labels.csv"
    archive = root / f"{prefix}_noglasses_eyes.tar"
    checksums = FILES | EXTRA_RGB_FILES
    for path in (annotations, archive):
        if digest(path, "md5") != checksums[path.name]:
            raise ValueError(f"RT BENE checksum mismatch for {path.name}")
    with annotations.open(newline="") as stream:
        rows = list(csv.reader(stream))
    if len({name for name, _ in rows}) != len(rows):
        raise ValueError("Duplicate RT BENE annotation")
    # Limit correlated open frames only for training. Keep the natural evaluation prevalence.
    opens = [name for name, label in rows if label == "0.0"]
    keep = set(random.Random(73 + subject).sample(opens, min(1500, len(opens))))
    with tarfile.open(archive) as tar:
        files = {m.name.removeprefix("./"): m for m in tar if m.isfile()}
        for name, label in rows:
            if label == "0.5":
                excluded[prefix + "_disagreement"] += 1
                continue
            if label not in ("0.0", "1.0") or not name.startswith("left_"):
                raise ValueError("Invalid RT BENE label or side")
            if split == "train" and label == "0.0" and name not in keep:
                excluded[prefix + "_subsampled_open"] += 1
                continue
            eyes = []
            for side in ("left", "right"):
                image = side + name[4:]
                member = files[f"{prefix}_noglasses/natural/{side}/{image}"]
                raw = tar.extractfile(member).read()
                eyes.append(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR))
            yield split, prefix, int(float(label)), eyes


def prepare(cew, rt, target):
    target.mkdir(parents=True, exist_ok=False)
    seen, counts, exclusions, hashes = {}, {}, Counter(), {}
    subjects = [s for group in SUBJECTS.values() for s in group]
    if len(set(subjects)) != len(subjects):
        raise ValueError("RT BENE subject leakage")

    def save(split, source, rows):
        if not rows:
            raise ValueError(f"No pairs for {source}")
        x, y = zip(*rows)
        labels = np.array(y, np.uint8)
        name = f"{split}_{source}"
        path = target / (name + ".npz")
        np.savez(path, rgb=np.stack(x), labels=labels)
        counts[name] = dict(pairs=len(y), closed=int(labels.sum()))
        hashes[path.name] = digest(path)
        print(name, counts[name], flush=True)

    def encode(split, eyes):
        if len(eyes) != 2 or any(eye is None for eye in eyes):
            raise ValueError("Two decodable eyes required")
        x = np.stack([resize_rgb(eye) for eye in eyes])
        for eye in x:
            key = hashlib.sha256(eye.tobytes()).digest()
            if seen.setdefault(key, split) != split:
                raise ValueError("Matching eye pixels across partitions")
        return x

    groups = defaultdict(list)
    for split, _, label, eyes in cew_pairs(cew, exclusions):
        groups[split].append((encode(split, eyes), label))
    for split in SUBJECTS:
        save(split, "cew", groups.pop(split))
        for subject in SUBJECTS[split]:
            rows = [(encode(split, eyes), label)
                    for _, _, label, eyes in rt_pairs(rt, split, subject, exclusions)]
            save(split, f"s{subject:03d}", rows)
            del rows
    meta = dict(schema=1, counts=counts, excluded=exclusions, subjects=SUBJECTS, sha256=hashes,
                cew_queue_sha256=digest(cew / "eye_review_queue.csv"),
                label_unit="face or pair, inherited by both eyes", camera_training=False)
    (target / "manifest.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cew", type=Path, help="Output of inspect_cew_release.py with --task")
    parser.add_argument("target", type=Path)
    parser.add_argument("--rt", type=Path, default=Path("data/raw/rt_bene"))
    args = parser.parse_args()
    prepare(args.cew, args.rt, args.target)
