"""Bind an exported, parity checked network to the Phase 1 demo settings."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from marvel.cognition.cnn_inference import sha256, OpenCVCNN
from download_landmarker import MODEL_SHA256


def build(onnx, parity, comparison):
    import numpy as np

    report = json.loads(parity.read_text())
    if (report.get("passed") is not True or report["onnx_sha256"] != sha256(onnx)
            or report["sample_count"] < 1 or report["split"] != "validation"):
        raise ValueError("Matching successful validation parity report required")
    model = OpenCVCNN(onnx, report["checkpoint_sha256"])
    channels = model.preprocess["channels"]
    ramp = (np.arange(2048 * channels, dtype=np.float32) % 251) / 250
    model.net.setInput(ramp.reshape(1, channels, 32, 64))
    reference = float(model.net.forward().reshape(-1)[0])

    def relative(path):
        return path.resolve().relative_to(ROOT).as_posix()

    paths = [onnx, Path(str(onnx) + ".json"), comparison]
    return dict(id="phase1." + sha256(onnx)[:8], landmark_sha256=MODEL_SHA256, channels=channels,
                onnx=relative(onnx), checkpoint_sha256=report["checkpoint_sha256"],
                ramp_logit=reference, comparison=relative(comparison),
                files={relative(path): sha256(path) for path in paths},
                cnn_threshold=0.5,
                policy={"ear-threshold": 0.24647, "close-seconds": 1.5,
                        "recover-seconds": 0.5, "max-gap-seconds": 0.25,
                        "unavailable-seconds": 2, "window-seconds": 60, "min-coverage": 0.8})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("parity", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    profile = build(args.onnx, args.parity, ROOT / "configs/phase1-comparison.json")
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(profile, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
