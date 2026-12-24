"""Run the versioned Phase 1 comparison. Default to the laptop webcam."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from marvel import runtime
from marvel.cognition.cnn_inference import sha256
from marvel.perception.config import load_config


def verified_profile(config, ear_only=False, profile_path=None):
    profile = Path(profile_path) if profile_path else ROOT / "configs/phase1.json"
    if not profile.is_absolute():
        profile = ROOT / profile
    bundle = json.loads(profile.read_text(encoding="utf-8"))
    settings = load_config(config, ROOT)
    expected = {Path(settings["landmarker"]): bundle["landmark_sha256"]}
    if not ear_only:
        assets = {bundle["onnx"], bundle["onnx"] + ".json", bundle["comparison"]}
        if set(bundle["files"]) != assets:
            raise ValueError("Incomplete Phase 1 asset manifest")
        expected.update({ROOT / path: digest for path, digest in bundle["files"].items()})
    for path, digest in expected.items():
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f"Missing or changed Phase 1 asset {path}. See docs/RUN_MARVEL.md")
    return bundle


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    media = parser.add_mutually_exclusive_group()
    for name in ("frames", "image", "video"):
        media.add_argument("--" + name, type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/runtime.yaml")
    parser.add_argument("--profile", type=Path, help="Optional profile JSON (defaults to configs/phase1.json)")
    parser.add_argument("--mode", choices=("ear", "cnn", "fusion"), default="ear")
    parser.add_argument("--ear-only", action="store_true", help="Skip both CNN and fusion")
    parser.add_argument("--ear-fit", type=Path, help="Apply a reviewed camera calibration report")
    parser.add_argument("--voice", choices=("fixed", "llm"))
    parser.add_argument("--voice-backend", choices=("local_hf", "local_chat", "mock"), default="local_hf")
    parser.add_argument("--voice-endpoint", help="Local HTTP endpoint for local_chat backend")
    parser.add_argument("--voice-model-name", help="Model name for local_chat backend")
    parser.add_argument("--speak-unavailable", action="store_true")
    parser.add_argument("--fatigue-tiers", action="store_true",
                        help="Enable experimental operational closure-burden tiers")
    parser.add_argument("--clahe", action="store_true",
                        help="Experimental LAB luminance CLAHE preprocessing")
    parser.add_argument("--gpio-pin", type=int, help="Optional Jetson BOARD GPIO buzzer pin")
    parser.add_argument("--gpio-dry-run", action="store_true")
    parser.add_argument("--silent", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report", action="store_true", help="Write a local HTML page and summary JSON")
    parser.add_argument("--open-report", action="store_true", help="Also open the HTML report on exit")
    parser.add_argument("--labels", type=Path, help="Score reviewed intervals after a complete media replay")
    parser.add_argument("--paced", action="store_true")
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args(argv)
    if args.labels and (not (args.frames or args.video) or args.passes != 1 or args.seconds is not None):
        parser.error("Scoring requires a single full recording or video replay")
    if args.labels and not args.labels.is_file():
        parser.error("Interval labels file missing")
    if args.ear_only and args.mode != "ear":
        parser.error("EAR only requires ear mode")
    if args.voice and args.silent:
        parser.error("Voice requires audible mode (omit --silent)")
    bundle = (
        verified_profile(args.config, args.ear_only, args.profile)
        if args.profile
        else verified_profile(args.config, args.ear_only)
    )
    tag = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    output = args.output or ROOT / "reports/local" / f"monitor_{tag}.jsonl"
    if output.exists():
        raise FileExistsError(output)
    options = ["--config", str(args.config), "--output", str(output), "--alert-mode", args.mode,
               "--passes", str(args.passes)]
    for key, value in bundle["policy"].items():
        options.extend(["--" + key, str(value)])
    if args.ear_fit:
        options.extend(["--ear-fit", str(args.ear_fit)])
    if not args.ear_only:
        options.extend(["--cnn-onnx", str(ROOT / bundle["onnx"]),
                        "--cnn-threshold", str(bundle["cnn_threshold"]),
                        "--comparison-config", str(ROOT / bundle["comparison"])])
    for name in ("frames", "image", "video"):
        if getattr(args, name):
            options.extend(["--" + name, str(getattr(args, name))])
            break
    else:
        options.append("--camera")
    if not args.headless:
        options.append("--display")
    if not args.silent:
        options.append("--audio")
    if args.paced:
        options.append("--paced")
    if args.synthetic:
        options.append("--synthetic-source")
    if args.fatigue_tiers:
        options.append("--fatigue-tiers")
    if args.clahe:
        options.append("--clahe")
    if args.gpio_pin is not None:
        options.extend(["--gpio-pin", str(args.gpio_pin)])
        if args.gpio_dry_run:
            options.append("--gpio-dry-run")
    if args.voice:
        options.extend(["--voice", args.voice, "--voice-backend", args.voice_backend])
        if args.voice_backend == "local_hf":
            options.extend(["--voice-model", str(ROOT / "models/llm/SmolLM2-360M-Instruct")])
        if args.voice_endpoint:
            options.extend(["--voice-endpoint", args.voice_endpoint])
        if args.voice_model_name:
            options.extend(["--voice-model-name", args.voice_model_name])
        if args.speak_unavailable:
            options.append("--speak-unavailable")
    if args.seconds is not None:
        options.extend(["--max-seconds", str(args.seconds)])
    print(f"MARVEL {bundle['id']} | experimental | alerts from {args.mode} | log {output}", flush=True)
    runtime.main(options, bundle_id=bundle["id"] + (".local" if args.ear_fit else ""))
    if args.report or args.open_report or args.labels:
        from session_report import report
        page = report(output, args.labels)
        if args.open_report:
            import webbrowser
            webbrowser.open(page.resolve().as_uri())


if __name__ == "__main__":
    main()
