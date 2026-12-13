"""Compare frozen models. The reviewed webcam never selects weights or cutoffs."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compare_faces import summarize
from prepare_rgb import digest, SUBJECTS
from train_rgb import transform
from marvel.cognition.cnn_inference import CNN, _sigmoid
from marvel.training.dataset import read_manifest
from marvel.training.transforms import RGB_PREPROCESS


def diagnostics(labels, scores):
    """Pairwise ranking via sorted negatives. Equal scores contribute half a win."""
    y, p = np.asarray(labels), np.asarray(scores)
    if y.shape != p.shape or set(y.tolist()) != {0, 1} or not np.isfinite(p).all():
        raise ValueError("Two classes with matching finite scores required")
    negative, positive = np.sort(p[y == 0]), np.sort(p[y == 1])
    left = np.searchsorted(negative, positive, side="left")
    right = np.searchsorted(negative, positive, side="right")
    # Counterfactual only. Never return a camera cutoff to the launcher.
    limit = positive[len(positive) - int(np.ceil(.90 * len(positive)))]
    return dict(open=len(negative), closed=len(positive),
                open_median=float(np.median(negative)), closed_median=float(np.median(positive)),
                auc=float((left + right).mean() / (2 * len(negative))),
                fp_at_half=int((negative >= .5).sum()), tp_at_half=int((positive >= .5).sum()),
                min_fp_to_reach_90pct_recall=int((negative >= limit).sum()))


def pairs(labels, scores):
    if len(labels) != len(scores) or len(labels) % 2 or not np.array_equal(labels[::2], labels[1::2]):
        raise ValueError("Aligned bilateral labels required")
    both = np.asarray(scores).reshape(-1, 2) >= .5
    predictions = np.where(both.all(axis=1), "CLOSED", np.where(both.any(axis=1), "UNKNOWN", "OPEN"))
    return summarize(list(zip(np.where(np.asarray(labels)[::2], "CLOSED", "OPEN"), predictions)))


def camera(manifest, models):
    rows = read_manifest(manifest)
    if any(r["label_source"] != "human" or r.get("annotation_status") != "reviewed" for r in rows):
        raise ValueError("Require reviewed human labels")
    groups = {}
    for row in rows:
        groups.setdefault(row["sample_id"], {})[row["eye_side"]] = row
    crops, labels = [], []
    for group in groups.values():
        if set(group) != {"left", "right"}:
            continue
        a, b = group["left"], group["right"]
        if a["label"] != b["label"] or not a["label"]:
            continue
        for row in (a, b):
            crops.append(cv2.imread(row["crop_path"]))
            labels.append(int(row["label"]))
    result = {}
    for name, model in models.items():
        scores = [_sigmoid(model.logit(crop)) for crop in crops]
        result[name] = dict(eyes=diagnostics(labels, scores), bilateral=pairs(labels, scores))
        # Hold the eye content fixed and simulate lower exposure before preprocessing.
        darker = [_sigmoid(model.logit((crop * .7).astype(np.uint8))) for crop in crops]
        result[name]["darkening_30pct"] = dict(
            decisions_changed=int(np.sum((np.array(scores) >= .5) != (np.array(darker) >= .5))),
            mean_abs_score_change=float(np.abs(np.subtract(scores, darker)).mean()))
        if model.preprocess == RGB_PREPROCESS:
            # Remove hue while keeping the same crop, network, normalization and cutoff.
            gray = [cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) for crop in crops]
            mono = [_sigmoid(model.logit(cv2.cvtColor(x, cv2.COLOR_GRAY2BGR))) for x in gray]
            result[name]["color_removed"] = dict(eyes=diagnostics(labels, mono),
                                                 bilateral=pairs(labels, mono))
    return result


@torch.inference_mode()
def public(folder, models, split):
    meta = json.loads((folder / "manifest.json").read_text())
    result = {}
    for s in SUBJECTS[split]:
        name = f"s{s:03d}"
        path = folder / f"{split}_{name}.npz"
        if digest(path) != meta["sha256"][path.name]:
            raise ValueError("Unexpected cache digest")
        with np.load(path, allow_pickle=False) as cache:
            images, labels = cache["rgb"], cache["labels"].repeat(2)
        result[name] = {}
        for key, model in models.items():
            scores = []
            for chunk in torch.from_numpy(images).flatten(0, 1).split(256):
                x = chunk.to(model.device).permute(0, 3, 1, 2)
                batch = transform(x, model.preprocess == RGB_PREPROCESS)
                scores.extend(model.model(batch).sigmoid().cpu().tolist())
            result[name][key] = dict(bilateral=pairs(labels, scores),
                                     inherited_eye_labels=diagnostics(labels, scores))
        print(name, "complete", flush=True)
        del images
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("reviewed", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoints", type=Path, default=Path("models/checkpoints"),
                        help="Directory containing mrl_phase1.pt, rgb_control.pt and rgb_v1.pt")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    models, provenance = {}, {}
    for name in ("mrl_phase1", "rgb_control", "rgb_v1"):
        path = args.checkpoints / f"{name}.pt"
        saved = torch.load(path, weights_only=True, map_location="cpu")
        if name != "mrl_phase1" and saved["public_cache_sha256"] != digest(args.cache / "manifest.json"):
            raise ValueError("Checkpoint trained with a different public split")
        models[name] = CNN(path, device=args.device)
        provenance[name] = dict(epoch=saved["epoch"], sha256=digest(path))
    report = dict(checkpoints=provenance, camera_sha256=digest(args.reviewed),
                  reviewed_camera=camera(args.reviewed, models),
                  rt_test=public(args.cache, models, "test"))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
