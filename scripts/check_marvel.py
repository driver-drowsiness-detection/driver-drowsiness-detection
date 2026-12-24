"""Offline kit verification using real model probes and scripted eye evidence."""
import argparse
import json
from pathlib import Path
import tempfile
import uuid

from monitor import ROOT, verified_profile
from jetson_check import probe
from session_report import report
from marvel.cognition.cnn_inference import sha256
from marvel.cognition.comparison import Comparison
from marvel.contracts import Estimate, Frame
from marvel.observability.logger import JsonLogger
from marvel.perception.config import load_config
from marvel.perception.detection import Detector


def verify_files(root):
    manifest = root / "SHA256SUMS"
    if not manifest.exists():
        return None  # Source checkout
    names = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = (root / name).resolve()
        if (root not in path.parents or not path.is_file() or name in names or sha256(path) != expected):
            raise ValueError(f"Kit file missing, duplicated or changed: {name}")
        names.add(name)
    if not {"configs/phase1.json", "scripts/monitor.py", "models/face_landmarker.task"} <= names:
        raise ValueError("Incomplete kit manifest")
    return len(names)


def model_checks(profile_path=None, ear_only=False):
    import numpy as np

    result = {} if ear_only else probe(profile_path)
    settings = load_config("configs/runtime.yaml", ROOT)
    detector = Detector(settings["landmarker"], settings["driver_roi"], settings["quality"])
    try:
        eyes, status, _ = detector.process(Frame("blank", 0.0, np.zeros((240, 320, 3), np.uint8)))
        if eyes or status != "no_face":
            raise ValueError("Blank image must report no face")
        result["blank_image"] = status
    finally:
        detector.close()
    return result


def voice_check(backend="local_hf", model_dir=None, endpoint=None, model_name=None):
    from marvel.actuation.speech import render_speech
    from marvel.reasoning.local_model import create_generator

    generator = create_generator(
        backend,
        folder=model_dir or (ROOT / "models/llm/SmolLM2-360M-Instruct"),
        endpoint=endpoint,
        model_name=model_name,
    )
    event = dict(
        kind="PROLONGED_CLOSURE",
        event_id="check:voice:1",
        episode_id="check:ep:1",
        closure_s=1.8,
        episode_count=1,
        mode="ear",
    )
    generated = generator.generate(event)
    with tempfile.TemporaryDirectory() as folder:
        audio = render_speech(generated["text"], Path(folder) / "check.wav")
    return {
        "backend": backend,
        "source": generated["source"],
        "text": generated["text"],
        "generation_s": generated["generation_s"],
        "tts_backend": audio["tts_backend"],
        "audio_seconds": audio["audio_seconds"],
    }


def scripted(log, bundle, comparison):
    policy = {k.replace("-seconds", "-s").replace("-", "_"): v for k, v in bundle["policy"].items()}
    run = uuid.uuid4().hex
    controller = Comparison(**policy, run_id=run, cnn_threshold=bundle["cnn_threshold"], **comparison)
    events = {mode: [] for mode in controller.triggers}
    with JsonLogger(log) as writer:
        writer.write(dict(type="run", source_kind="scripted_estimates", synthetic=True, run_id=run,
                          bundle_id=bundle["id"], alert_mode="ear", experimental_policy=policy))
        for i in range(101):
            # All times and scores here are invented software test inputs.
            t = i / 10
            missing = 70 <= i < 95
            track = None if missing else "demo"
            closed = 10 <= i < 12 or 30 <= i < 55
            wink = 16 <= i < 23
            sample = f"script:{i}"
            branches = {"ear": [], "cnn": []}
            if not missing:
                for side in ("left", "right"):
                    shut = closed or (wink and side == "left")
                    for method, value in (("ear", .12 if shut else .34), ("cnn", .98 if shut else .02)):
                        branches[method].append(Estimate(sample, t, track, side, method, value, True))
            result = controller.update(sample_id=sample, t=t, track=track, **branches)
            expected = "UNKNOWN" if missing or wink else "CLOSED" if closed else "OPEN"
            for mode, entry in result["modes"].items():
                if entry["decision"]["observation"] != expected:
                    raise ValueError(f"Unexpected {mode} observation at {t}")
                events[mode].extend((e["kind"], e["t"]) for e in entry["decision"]["events"])
            writer.write(dict(type="observation", run_id=run, synthetic=True, frame_index=i,
                              face_status="scripted", **result))
        expected_events = [("PROLONGED_CLOSURE", 4.5), ("RECOVERED", 6.0), ("MONITORING_UNAVAILABLE", 9.0)]
        if any(found != expected_events for found in events.values()):
            raise ValueError(f"Phase 1 timing check failed: {events}")
        writer.write(dict(type="run_end", run_id=run, frames=101,
                          active_episodes={m: tr.episode_id for m, tr in controller.triggers.items()}))
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, help="Optional profile JSON (defaults to configs/phase1.json)")
    parser.add_argument("--ear-only", action="store_true", help="Skip ONNX model probe when weights are absent")
    parser.add_argument("--check-voice", action="store_true", help="Also verify LLM text generation and TTS WAV render")
    parser.add_argument("--voice-backend", choices=("local_hf", "local_chat", "mock"), default="local_hf")
    parser.add_argument("--voice-endpoint")
    parser.add_argument("--voice-model-name")
    parser.add_argument("--open", action="store_true", help="Open the local report in a browser")
    args = parser.parse_args()
    count = verify_files(ROOT)
    bundle = (
        verified_profile("configs/runtime.yaml", args.ear_only, args.profile)
        if args.profile
        else verified_profile("configs/runtime.yaml", args.ear_only)
    )
    checks = dict(
        verified_kit_files=count,
        models=model_checks(args.profile, ear_only=args.ear_only),
    )
    if args.check_voice:
        checks["voice"] = voice_check(
            backend=args.voice_backend,
            endpoint=args.voice_endpoint,
            model_name=args.voice_model_name,
        )
    comparison = json.loads((ROOT / bundle["comparison"]).read_text(encoding="utf-8"))
    log = ROOT / "reports/local" / f"check_{uuid.uuid4().hex[:10]}.jsonl"
    checks["scripted_events"] = scripted(log, bundle, comparison)
    output = report(log, checks=checks)
    print(json.dumps(checks, indent=2))
    if args.open:
        import webbrowser
        webbrowser.open(output.as_uri())


if __name__ == "__main__":
    main()
