import json
from pathlib import Path
import runpy

import cv2
import numpy as np
import pytest

from marvel.actuation import audio
from marvel.cognition.ear_classifier import load_fit
from marvel.cognition.cnn_inference import sha256
from marvel.perception.recording import recorded_frames

ROOT = Path(__file__).resolve().parents[1]
evaluate = runpy.run_path(str(ROOT / "scripts/evaluate_events.py"))["evaluate"]


def test_recording_uses_capture_time_and_restarts_with_gap(tmp_path, monkeypatch):
    path = tmp_path / "frames.csv"
    path.write_text("saved_index,timestamp_s,frame_path,prompt\n0,0,a.png,open\n1,0.13,a.png,closed\n")
    assert cv2.imwrite(str(tmp_path / "a.png"), np.ones((10, 10, 3), dtype=np.uint8))
    waits = []
    monkeypatch.setattr("marvel.perception.recording.time.sleep", waits.append)
    unpaced = [r[0] for r in recorded_frames(path, 2)]
    paced = [r[0] for r in recorded_frames(path, 2, paced=True)]
    assert paced == unpaced == pytest.approx([0, .13, 1.13, 1.26])
    assert len(waits) == 4


@pytest.mark.parametrize("last", ["1,0,a.png,0", "2,1,a.png,0", "1,nan,a.png,0",
                                  "1,1,missing.png,0", "1,1,a.png,1"])
def test_bad_recording_rejected(tmp_path, last):
    path = tmp_path / "frames.csv"
    path.write_text("saved_index,timestamp_s,frame_path,synthetic\n0,0,a.png,0\n" + last)
    assert cv2.imwrite(str(tmp_path / "a.png"), np.ones((10, 10, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        list(recorded_frames(path))


def observation(t, *, alert=False, known=True):
    events = [dict(kind="PROLONGED_CLOSURE", t=t, mode="ear")] if alert else []
    decision = dict(events=events, track="a", observation="OPEN" if known else "UNKNOWN")
    return dict(t=t, modes={"ear": {"decision": decision}})


def test_event_boundaries_duplicates_gaps_and_unscorable():
    intervals = [dict(start=0, end=1, label="negative"),
                 dict(start=1, end=2, label="closure_event"),
                 dict(start=2, end=3, label="unscorable"),
                 dict(start=3, end=4, label="closure_event")]
    rows = [observation(i / 4, alert=i in (1, 4, 6, 8), known=i != 2) for i in range(17)]
    result = evaluate(rows, intervals, .25, "ear")
    assert result["detected"] == result["missed"] == result["unscorable_alerts"] == 1
    assert result["false_alerts"] == result["duplicates"] == 1
    assert result["observed_negative_seconds"] == .5
    assert result["onset_to_alert_s"] == [0]
    assert result["observation_coverage"] == .875
    with pytest.raises(ValueError):
        evaluate(rows, intervals[1:], .25, "ear")
    with pytest.raises(ValueError):
        evaluate(rows, intervals[:-1], .25, "ear")


def test_unobserved_seconds_do_not_dilute_false_alert_rate():
    result = evaluate([observation(0), observation(4)], [dict(start=0, end=4, label="negative")], .25, "ear")
    assert result["false_per_observed_negative_hour"] is None
    assert result["recall"] is None
    assert result["observation_coverage"] == 0


def test_linux_tone_uses_bounded_pcm(monkeypatch):
    calls = []
    monkeypatch.setattr(audio.sys, "platform", "linux")
    monkeypatch.setattr(audio.shutil, "which", lambda name: "/usr/bin/aplay")
    monkeypatch.setattr(audio.subprocess, "run", lambda argv, **kw: calls.append((argv, kw)))
    audio.system_player()()
    argv, options = calls[0]
    assert argv[0] == "aplay" and "16000" in argv
    assert options["check"] and options["timeout"] == 3
    assert len(options["input"]) == 12800
    monkeypatch.setattr(audio.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="aplay"):
        audio.system_player()


def test_local_fit_binds_camera_geometry_and_model(tmp_path):
    asset = tmp_path / "test.task"
    asset.write_bytes(b"mock")
    settings = dict(landmarker=asset, driver_roi=[0, 0, 1, 1], quality={})
    prep = dict(geometry="six_original_pixel_points", model_sha256=sha256(asset),
                driver_roi=settings["driver_roi"], quality={})
    report = dict(schema=1, test_evaluated=False, validation_labels_used_for_fit=False,
                  calibration_usable=4, preparation=prep, fit=dict(at_direction_boundary=False),
                  ear_calibration=dict(slope=-20, intercept=5))
    path = tmp_path / "fit.json"
    path.write_text(json.dumps(report))
    assert load_fit(path, settings)[1] == .25
    with pytest.raises(ValueError):
        load_fit(path, dict(settings, driver_roi=[0, 0, .6, .6]))
    asset.write_bytes(b"changed")
    with pytest.raises(ValueError):
        load_fit(path, settings)


def test_monitor_profile_and_explicit_ear_only(tmp_path, monkeypatch):
    monitor = runpy.run_path(str(ROOT / "scripts/monitor.py"))
    commands = []
    monkeypatch.setattr(monitor["runtime"], "main", lambda argv, **kw: commands.append((argv, kw)))
    monkeypatch.setitem(monitor["main"].__globals__, "verified_profile",
                        lambda *args: dict(id="demo", policy={"ear-threshold": .21}))
    monitor["main"](["--ear-only", "--silent", "--headless", "--output", str(tmp_path / "out.jsonl")])
    flags = commands[0][0]
    assert "--camera" in flags and "--cnn-onnx" not in flags and "--audio" not in flags
    assert commands[0][1] == dict(bundle_id="demo")
    with pytest.raises(SystemExit):
        monitor["main"](["--ear-only", "--mode", "fusion"])


def test_corrupt_asset_refused_before_capture(tmp_path, monkeypatch):
    monitor = runpy.run_path(str(ROOT / "scripts/monitor.py"))
    config = tmp_path / "configs"
    config.mkdir()
    (config / "phase1.json").write_text(json.dumps(dict(landmark_sha256="invalid", files={})))
    (tmp_path / "model").write_bytes(b"wrong")
    fn = monitor["verified_profile"]
    monkeypatch.setitem(fn.__globals__, "ROOT", tmp_path)
    monkeypatch.setitem(fn.__globals__, "load_config", lambda *a: dict(landmarker=tmp_path / "model"))
    with pytest.raises(ValueError, match="asset"):
        fn("runtime.yaml", ear_only=True)


def test_timeline_and_event_report_handle_unknown_without_classifying_it(tmp_path):
    timeline = runpy.run_path(str(ROOT / "scripts/timeline.py"))["render"]
    score = runpy.run_path(str(ROOT / "scripts/evaluate_events.py"))["score"]
    digest = "1" * 64
    rows = [dict(type="run", alert_mode="ear", synthetic=True, source_kind="frames",
                 recording_sha256=digest, experimental_policy=dict(close_s=1.5, max_gap_s=.25)),
            dict(type="observation", **observation(0)),
            dict(type="observation", **observation(.2, known=False)),
            dict(type="run_end", frames=2)]
    log = tmp_path / "private_name.jsonl"
    log.write_text("\n".join(json.dumps(dict(run_id="test", **r)) for r in rows))
    chart = timeline(log)
    assert "50.0% known" in chart and "private_name" not in chart
    annotations = dict(source_sha256=digest, synthetic=True, kind="test",
                       intervals=[dict(start=0, end=.2, label="negative")])
    assert score(log, annotations)["modes"]["ear"]["observation_coverage"] == 0
    with pytest.raises(ValueError, match="mismatch"):
        score(log, dict(annotations, synthetic=False))
    with pytest.raises(ValueError, match="mismatch"):
        score(log, dict(annotations, source_sha256="wrong"))


def test_face_comparison_keeps_abstentions_and_joint_denominator(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    compare = runpy.run_path(str(ROOT / "scripts/compare_faces.py"))["compare"]
    closed = {"decision": {"observation": "CLOSED"}}
    unknown = {"decision": {"observation": "UNKNOWN"}}
    results = compare([("CLOSED", dict(ear=closed, cnn=unknown, fusion=closed)),
                       ("CLOSED", dict(ear=closed, cnn=closed, fusion=closed))])
    assert results["cnn"]["all_faces"]["recall_including_unknown"] == .5
    assert results["cnn"]["all_faces"]["recall_when_known"] == 1
    assert results["ear"]["jointly_decided"]["total"] == 1
