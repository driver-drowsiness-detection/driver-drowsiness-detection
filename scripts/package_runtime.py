"""Build a local transfer kit with an explicit allowlist and no recordings."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from monitor import ROOT, verified_profile


def write_kit(destination):
    profile = verified_profile("configs/runtime.yaml")
    names = {
        "run_marvel.cmd", "setup_marvel.cmd", "configs/runtime.yaml",
        "configs/phase1.json", "configs/jetson-camera.yaml", "models/face_landmarker.task",
        "environments/windows-runtime.txt", "environments/windows-perception-lock.txt",
        "scripts/monitor.py", "scripts/run_cognition.py", "scripts/download_landmarker.py",
        "scripts/profile_runtime.py", "scripts/evaluate_events.py", "scripts/timeline.py",
        "check_marvel.cmd", "scripts/check_marvel.py", "scripts/session_report.py", "scripts/compare_replays.py",
        "scripts/record_camera_session.py", "scripts/review_events.py", "scripts/evaluate_study.py",
        "docs/learn/fusion-validation.md", "docs/evidence/cew_validation_weights.json",
        "docs/learn/event-review.md", "docs/learn/session-report.md", "docs/ACCEPTANCE.md",
        "scripts/jetson_camera_probe.py", "scripts/jetson_check.py",
        "docs/RUN_MARVEL.md", "docs/JETSON_SWITCH.md",
        "docs/learn/phase1.md", "docs/PHASE1_DECISIONS.md",
        "docs/learn/rgb-generalization.md", "docs/RGB_GENERALIZATION.md",
        "docs/evidence/rgb_transfer.json", "docs/assets/rgb_camera_timeline.svg",
        "docs/evidence/phase1.json", "docs/assets/phase1_timeline.svg"
    }
    names.update(profile["files"])
    for path in (ROOT / "src/marvel").rglob("*.py"):
        if "training" not in path.parts or path.name in ("__init__.py", "transforms.py"):
            names.add(path.relative_to(ROOT).as_posix())
    for name in names:
        path = ROOT / name
        if not path.is_file() or path.resolve().relative_to(ROOT).as_posix() != name:
            raise ValueError(f"Missing or unexpected path {name}")
    destination.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(destination, "x", compression=ZIP_DEFLATED) as archive:
        hashes = []
        for name in sorted(names):
            data = (ROOT / name).read_bytes()
            archive.writestr(name, data)
            hashes.append(f"{hashlib.sha256(data).hexdigest()}  {name}")
        archive.writestr("SHA256SUMS", "\n".join(hashes) + "\n")
    with ZipFile(destination) as archive:
        if archive.testzip():
            raise ValueError("Invalid transfer archive")
    print(destination, len(names), "files plus checksums")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    write_kit(parser.parse_args().destination)
