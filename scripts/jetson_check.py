"""Board probes compatible with Python 3.6. Does not install packages."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import platform
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def inventory():
    info = dict(machine=platform.machine(), python=platform.python_version(),
                executable=sys.executable, aplay=shutil.which("aplay"),
                espeak_ng=shutil.which("espeak-ng"), piper=shutil.which("piper"),
                llama_server=shutil.which("llama-server"))
    for name in ("numpy", "cv2", "mediapipe", "yaml", "PIL"):
        info[name] = importlib.util.find_spec(name) is not None
    for path in ("/proc/device-tree/model", "/etc/nv_tegra_release"):
        if Path(path).is_file():
            info[path] = Path(path).read_text().strip("\0\n")
    if info["cv2"]:
        import cv2
        info.update(opencv=cv2.__version__, opencv_path=cv2.__file__,
                    gstreamer=bool(re.search(r"GStreamer:\s+YES", cv2.getBuildInformation())))
    return info


def probe(profile_path=None):
    import cv2
    import numpy as np

    profile_file = Path(profile_path) if profile_path else ROOT / "configs/phase1.json"
    if not profile_file.is_absolute():
        profile_file = ROOT / profile_file
    profile = json.loads(profile_file.read_text())
    path = ROOT / profile["onnx"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != profile["files"][profile["onnx"]]:
        raise ValueError("Unexpected ONNX digest")
    net = cv2.dnn.readNetFromONNX(str(path))
    # Exercise spatial features with a deterministic ramp. No private crops needed.
    channels = profile.get("channels", 1)
    ramp = (np.arange(2048 * channels, dtype=np.float32) % 251) / 250
    net.setInput(ramp.reshape(1, channels, 32, 64))
    value = float(net.forward().reshape(-1)[0])
    expected = profile["ramp_logit"]
    if not math.isclose(value, expected, rel_tol=1e-4, abs_tol=1e-4):
        raise ValueError("Unexpected logit {} vs {}".format(value, expected))
    return dict(onnx_sha256=digest, ramp_logit=value, expected=expected, synthetic=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=("inventory", "cnn", "tone"))
    parser.add_argument("--profile", type=Path, help="Optional profile JSON (defaults to configs/phase1.json)")
    args = parser.parse_args()
    if args.check == "tone":
        from marvel.actuation.audio import system_player
        system_player()()
        print("Playback call returned. Confirm the physical output separately.")
    else:
        print(json.dumps(probe(args.profile) if args.check == "cnn" else inventory(), indent=2))


if __name__ == "__main__":
    main()
