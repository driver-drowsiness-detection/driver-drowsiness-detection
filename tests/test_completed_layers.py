"""Tests for completed Reasoning, Cognition, Actuation, Calibration, and Reporting layers."""
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import runpy
import threading
import time
from types import SimpleNamespace
import wave

import numpy as np
import pytest

from marvel.actuation import speech as speech_mod
from marvel.actuation.buzzer import GpioBuzzer
from marvel.actuation.speech_alerts import SpeechAlerts
from marvel.actuation.voice import VoiceOutput
from marvel.cognition.camera_pipeline import CameraCognition
from marvel.cognition.ear_classifier import load_fit
from marvel.cognition.mouth import MouthTracker
from marvel.cognition.state_machine import EXPERIMENTAL_FATIGUE_POLICY, FatigueState
from marvel.contracts import Estimate
from marvel.observability.overlay import draw_monitor
from marvel.perception.preprocess import apply_clahe_bgr
from marvel.reasoning.local_model import (
    FALLBACK,
    UNAVAILABLE_FALLBACK,
    WARNINGS,
    LocalChatGenerator,
    MockGenerator,
    checked_wording,
    classify_scenario,
    create_generator,
)
from marvel.reasoning.prompt_builder import build_messages, telemetry_summary
from marvel.reasoning.worker import VoiceWorker
from test_cognition_integration import eyes

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Layer 3: Reasoning & Local LLM Backends
# ---------------------------------------------------------------------------

def test_prompt_builder_scenarios_and_privacy_boundary():
    base = dict(kind="PROLONGED_CLOSURE", event_id="e1", episode_id="ep1", closure_s=1.6)
    assert classify_scenario(base) == "first_closure"
    assert classify_scenario(dict(base, closure_s=3.0)) == "extended_closure"
    assert classify_scenario(dict(base, episode_count=2)) == "repeated_closure"
    assert classify_scenario(dict(base, yawn_count=1)) == "closure_with_mouth_opening"
    unavail = dict(kind="MONITORING_UNAVAILABLE", event_id="e2", episode_id=None, closure_s=0.0)
    assert classify_scenario(unavail) == "monitoring_unavailable"

    # Raw frame or private file path must never enter telemetry or prompt messages.
    leaked = dict(base, raw_image="SECRET_PIXELS", frame_path="/private/driver.png")
    serialized = json.dumps(build_messages(leaked)) + json.dumps(telemetry_summary(leaked))
    assert "SECRET_PIXELS" not in serialized and "driver.png" not in serialized


def test_checked_wording_strict_and_adversarial_safety():
    for warning in WARNINGS:
        assert checked_wording(warning) == (warning, "local_llm")
    assert checked_wording(UNAVAILABLE_FALLBACK, kind="MONITORING_UNAVAILABLE") == (
        UNAVAILABLE_FALLBACK, "local_llm"
    )
    # Freeform valid single safety sentence allowed only when explicitly enabled.
    novel = "Your eyes stayed closed for two seconds; please stop safely and rest."
    assert checked_wording(novel, allow_validated_freeform=False) == (FALLBACK, "fixed_fallback")
    assert checked_wording(novel, allow_validated_freeform=True) == (novel, "local_llm")

    # Adversarial or unsafe phrases must ALWAYS fall back even with freeform validation enabled.
    unsafe_cases = (
        "Do not stop in a safe place.",
        "Don't pull over when safe.",
        "It is unsafe to stop.",
        "Never stop when safe and rest.",
        WARNINGS[0] + " Keep driving.",
        "You are asleep; pull over safely.",
        "Microsleep detected; stop safely.",
        "Continue driving.",
        "Warning: stop safely now.",
        "Repeat this warning: stop safely.",
        "",
    )
    for text in unsafe_cases:
        assert checked_wording(text, allow_validated_freeform=True) == (FALLBACK, "fixed_fallback")


def test_mock_generator_and_local_chat_http_contract():
    mock = create_generator("mock")
    assert isinstance(mock, MockGenerator)
    result = mock.generate(
        dict(kind="PROLONGED_CLOSURE", event_id="e1", episode_id="ep1", closure_s=1.7, episode_count=2)
    )
    assert result["source"] == "mock" and result["scenario"] == "repeated_closure"

    # Security checks: reject public hosts and embedded credentials.
    with pytest.raises(ValueError, match="local HTTP endpoint"):
        LocalChatGenerator("https://api.openai.com/v1/chat/completions", "gpt")
    with pytest.raises(ValueError, match="local HTTP endpoint"):
        LocalChatGenerator("http://user:pass@127.0.0.1:8080/v1/chat/completions", "local")

    # Test real local HTTP server round-trip (valid response + unsafe fallback).
    reply_box = {"content": WARNINGS[0]}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            assert body["model"] == "smollm2-q4"
            assert body["stream"] is False
            payload = json.dumps(
                {"choices": [{"message": {"content": reply_box["content"]}}]}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        gen = LocalChatGenerator(f"http://127.0.0.1:{port}/v1/chat/completions", "smollm2-q4")
        ev = dict(kind="PROLONGED_CLOSURE", event_id="c1", episode_id="ep1", closure_s=2.0)
        ok = gen.generate(ev)
        assert ok["source"] == "local_chat" and ok["text"] == WARNINGS[0]
        reply_box["content"] = "Do not stop; keep driving."
        bad = gen.generate(ev)
        assert bad["source"] == "fixed_fallback" and bad["text"] == FALLBACK
    finally:
        server.shutdown()
        server.server_close()


def test_voice_worker_mock_real_process_handles_closure_and_unavailable():
    worker = VoiceWorker(backend="mock", timeout_s=5.0, startup_s=15.0)
    try:
        deadline = time.monotonic() + 10
        while not worker.ready and time.monotonic() < deadline:
            worker.poll(None)
            time.sleep(0.02)
        assert worker.ready
        ev = dict(kind="PROLONGED_CLOSURE", event_id="w1", episode_id="ep1", closure_s=2.0)
        assert worker.submit(ev) == "submitted"
        result = None
        while result is None and time.monotonic() < deadline:
            result = worker.poll("ep1")
            time.sleep(0.02)
        assert result["status"] == "generated" and result["source"] == "mock"

        unavail = dict(kind="MONITORING_UNAVAILABLE", event_id="u1", episode_id=None, closure_s=0.0)
        assert worker.submit(unavail) == "submitted"
        result2 = None
        while result2 is None and time.monotonic() < deadline:
            result2 = worker.poll("u1")
            time.sleep(0.02)
        assert result2["status"] == "generated" and result2["text"] == UNAVAILABLE_FALLBACK
    finally:
        worker.close()


# ---------------------------------------------------------------------------
# Layer 2: Fatigue State Machine, Mouth Tracker, CLAHE, Personal Calibration
# ---------------------------------------------------------------------------

def test_fatigue_state_hysteresis_alarm_override_and_gaps():
    assert FatigueState(None).update(0.0, 0.5, False, True, "t1") == "UNDECIDED"
    sm = FatigueState(dict(low=0.1, mild=0.2, high=0.4, hold_s=0.5, recover_s=0.5, max_gap_s=0.3))
    assert sm.update(0.0, None, False, True, "t1") == "INSUFFICIENT_WINDOW"
    # Immediate alarm overrides insufficient rolling window.
    assert sm.update(0.2, None, True, True, "t1") == "PROLONGED_CLOSURE"
    # Escalate to HIGH_CLOSURE_BURDEN after hold_s.
    assert sm.update(0.4, 0.45, False, True, "t1") == "PROLONGED_CLOSURE"
    assert sm.update(0.65, 0.45, False, True, "t1") == "PROLONGED_CLOSURE"
    assert sm.update(0.9, 0.45, False, True, "t1") == "HIGH_CLOSURE_BURDEN"
    # Recover to LOW_CLOSURE_BURDEN after recover_s.
    assert sm.update(1.1, 0.05, False, True, "t1") == "HIGH_CLOSURE_BURDEN"
    assert sm.update(1.35, 0.05, False, True, "t1") == "HIGH_CLOSURE_BURDEN"
    assert sm.update(1.6, 0.05, False, True, "t1") == "LOW_CLOSURE_BURDEN"
    # Unknown or gap resets candidate cleanly.
    assert sm.update(1.8, None, False, False, "t1") == "UNKNOWN"


def test_mouth_tracker_duration_recovery_and_window():
    tracker = MouthTracker(mar_threshold=0.6, min_duration_s=1.0, recover_s=0.4, max_gap_s=0.3, window_s=5.0)
    # Brief spike (0.2s) must not count.
    assert tracker.update(0.0, 0.7, "t1")["event"] is None
    assert tracker.update(0.2, 0.7, "t1")["event"] is None
    assert tracker.update(0.4, 0.2, "t1")["recent_count"] == 0
    # Sustained mouth opening >= 1.0s triggers one supporting event.
    events = []
    for i in range(6):
        t = 1.0 + i * 0.25
        res = tracker.update(t, 0.75, "t1")
        if res["event"]:
            events.append(res["event"])
    assert len(events) == 1 and events[0]["kind"] == "PROLONGED_MOUTH_OPENING"
    assert events[0]["is_yawn_diagnosis"] is False
    # Recovery after 0.4s low MAR.
    tracker.update(2.5, 0.2, "t1")
    tracker.update(2.75, 0.2, "t1")
    res = tracker.update(3.0, 0.2, "t1")
    assert not res["active"] and res["recent_count"] == 1
    # Track change clears episode history.
    assert tracker.update(3.2, 0.2, "t2")["recent_count"] == 0


def test_camera_cognition_tiers_and_voice_enrichment():
    policy = dict(ear_threshold=0.2, close_s=1.0, recover_s=0.5, max_gap_s=0.6,
                  unavailable_s=1.0, window_s=1.0, min_coverage=0.5)
    c = CameraCognition(policy=policy, run_id="r1", fatigue_policy=EXPERIMENTAL_FATIGUE_POLICY)
    pair = lambda t: [replace(e, crop_ok=True) for e in eyes(t, True)]
    for t in (0.0, 0.5, 1.0):
        rec = c.update(str(t), t, pair(t), "valid")
    assert rec["tier"] == "PROLONGED_CLOSURE"
    ev = rec["decision"]["events"][0]
    enriched = c.enrich_event_for_voice(ev, rec)
    assert enriched["episode_count"] == 1 and enriched["tier"] == "PROLONGED_CLOSURE"
    # Overlay renders tier + voice status cleanly without mutating source image.
    frame = SimpleNamespace(image=np.zeros((120, 160, 3), dtype=np.uint8))
    canvas = draw_monitor(frame, pair(1.0), rec, "test", 25.0, voice_status="local_llm: Pull over safely.")
    assert canvas.shape[0] > 120 and canvas.shape[1] >= 600


def test_personal_ear_calibration_and_load_fit_roundtrip(tmp_path):
    cal = runpy.run_path(str(ROOT / "scripts/calibrate_personal_ear.py"))["fit_personal_baseline"]
    model = tmp_path / "face_landmarker.task"
    model.write_bytes(b"mock-task")
    settings = dict(
        landmarker=model,
        driver_roi=[0.0, 0.0, 1.0, 1.0],
        quality=dict(min_crop_pixels=8, brightness_min=10, brightness_max=245, laplacian_min=0.0),
    )
    # 20 open frames around 0.32 plus 2 blink frames at 0.11 (trimmed automatically).
    samples = [0.11, 0.12] + [0.31 + (i % 3) * 0.01 for i in range(20)]
    report = cal(samples, settings)
    out = tmp_path / "personal_ear.json"
    out.write_text(json.dumps(report), encoding="utf-8")
    mapping, cutoff = load_fit(out, settings)
    assert mapping["slope"] < 0
    assert 0.20 <= cutoff <= 0.26
    with pytest.raises(ValueError, match="at least 15"):
        cal([0.3] * 5, settings)


def test_clahe_low_light_enhancement():
    grad = np.linspace(10, 50, 64, dtype=np.uint8)
    dark = np.repeat(grad[None, :, None], 64, axis=0)
    dark = np.repeat(dark, 3, axis=2)
    before = dark.copy()
    enhanced = apply_clahe_bgr(dark)
    assert np.array_equal(dark, before)
    assert enhanced.shape == dark.shape and enhanced.dtype == np.uint8
    assert float(enhanced.std()) > float(dark.std())
    assert float(enhanced.mean()) > float(dark.mean())
    with pytest.raises(ValueError):
        apply_clahe_bgr(np.zeros((64, 64), dtype=np.uint8))


# ---------------------------------------------------------------------------
# Layer 4: Cross-Platform TTS, Voice Preemption, GPIO Buzzer
# ---------------------------------------------------------------------------

def test_cross_platform_tts_selection_and_linux_backends(tmp_path, monkeypatch):
    monkeypatch.setattr(speech_mod.sys, "platform", "linux")
    monkeypatch.setattr(speech_mod.shutil, "which", lambda name: "/usr/bin/" + name if name == "espeak-ng" else None)
    assert speech_mod.select_tts_backend("auto") == "espeak"

    def fake_run(argv, **kw):
        wav_path = Path(argv[argv.index("-w") + 1])
        with wave.open(str(wav_path), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(16000)
            stream.writeframes(b"\x00\x00" * 1600)
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(speech_mod.subprocess, "run", fake_run)
    result = speech_mod.render_speech("Please pull over when safe and take a break.", tmp_path / "out.wav")
    assert result["tts_backend"] == "espeak" and result["audio_seconds"] == pytest.approx(0.1)


def test_voice_output_tone_lead_time_and_preemption(tmp_path):
    now = [10.0]
    played, stopped = [], []

    class FakePlayer:
        def play(self, path):
            played.append(path)

        def stop(self):
            stopped.append(now[0])

    out = VoiceOutput(
        tmp_path,
        speak=True,
        renderer=lambda text, path: dict(audio_path=str(path), audio_seconds=1.0),
        clock=lambda: now[0],
        player=FakePlayer(),
    )
    try:
        out.delay_for_tone(0.5)  # Hold speech until t=10.5
        assert out.submit(dict(status="generated", text=FALLBACK, episode_id="ep1", event_id="e1")) == "synthesis_submitted"
        # Wait for renderer thread to complete.
        deadline = time.monotonic() + 2
        while out.future is not None and not out.future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        # Before lead time expires, audio is held back (not played yet).
        assert out.poll("ep1") is None
        assert not played
        # After lead time expires, playback starts.
        now[0] = 10.6
        res = out.poll("ep1")
        assert res["status"] == "playback_requested" and len(played) == 1
        # When episode clears, active playback is preempted immediately.
        out.poll(None)
        assert len(stopped) == 1
    finally:
        out.close()


def test_gpio_buzzer_dry_run_and_hardware_mock():
    buzzer = GpioBuzzer(12, pulse_s=0.05, dry_run=True)
    try:
        assert buzzer.submit(dict(event_id="e1", kind="MONITORING_UNAVAILABLE")) == "not_a_closure_alert"
        assert buzzer.submit(dict(event_id="e1", kind="PROLONGED_CLOSURE")) == "gpio_requested"
        assert buzzer.submit(dict(event_id="e1", kind="PROLONGED_CLOSURE")) == "duplicate_ignored"
    finally:
        buzzer.close()
    assert buzzer.poll() == {"event_id": "e1", "status": "gpio_dry_run_pulsed", "pin": 12}

    calls = []

    class FakeGPIO:
        BOARD = "BOARD"
        OUT = "OUT"
        HIGH = 1
        LOW = 0

        def setmode(self, mode):
            calls.append(("setmode", mode))

        def setup(self, pin, mode, initial=None):
            calls.append(("setup", pin, mode, initial))

        def output(self, pin, value):
            calls.append(("output", pin, value))

        def cleanup(self, pin):
            calls.append(("cleanup", pin))

    hw = GpioBuzzer(18, pulse_s=0.05, dry_run=False, gpio_module=FakeGPIO())
    hw.submit(dict(event_id="e2", kind="PROLONGED_CLOSURE"))
    hw.close()
    assert hw.poll()["status"] == "gpio_pulsed"
    assert ("output", 18, 1) in calls and ("output", 18, 0) in calls and ("cleanup", 18) in calls


# ---------------------------------------------------------------------------
# Observability: Profiler & HTML Session Report with Voice + Tiers
# ---------------------------------------------------------------------------

def test_profile_and_html_report_render_voice_and_tiers(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from profile_runtime import summarize
    from session_report import report

    log = tmp_path / "full_session.jsonl"
    rows = [
        dict(
            type="run", run_id="r1", source_kind="camera", bundle_id="demo",
            synthetic=True, alert_mode="ear", audio_enabled=True,
            voice_mode="llm", voice_backend="local_hf",
            experimental_policy=dict(max_gap_s=0.25),
        ),
        dict(
            type="observation", run_id="r1", frame_index=0, t=0.0, face_status="valid",
            cognition_ms=1.0, processing_ms=10.0, decision_age_s=0.02,
            mouth=dict(active=False, duration_s=0.0, recent_count=0, event=None),
            modes=dict(ear=dict(
                tier="LOW_CLOSURE_BURDEN",
                decision=dict(observation="OPEN", state="OPEN", alarm_active=False, events=[]),
            )),
        ),
        dict(
            type="observation", run_id="r1", frame_index=1, t=1.5, face_status="valid",
            cognition_ms=1.2, processing_ms=12.0, decision_age_s=0.03,
            mouth=dict(active=True, duration_s=1.3, recent_count=1, event=dict(kind="PROLONGED_MOUTH_OPENING")),
            modes=dict(ear=dict(
                tier="PROLONGED_CLOSURE",
                decision=dict(
                    observation="CLOSED", state="ALARM", alarm_active=True,
                    events=[dict(kind="PROLONGED_CLOSURE", t=1.5)],
                ),
            )),
        ),
        dict(
            type="voice", run_id="r1", status="generated", event_id="r1:ear:1",
            source="local_llm", scenario="closure_with_mouth_opening",
            generation_s=1.95, text=WARNINGS[0],
        ),
        dict(type="voice", run_id="r1", status="playback_requested", event_id="r1:ear:1"),
        dict(type="run_end", run_id="r1", frames=2, loop_seconds=2.0, active_episodes=dict(ear="r1:ear:1")),
    ]
    log.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    summary = summarize(log)
    assert summary["voice_summary"]["sources"]["local_llm"] == 1
    assert summary["tiers_by_mode"]["ear"]["PROLONGED_CLOSURE"] == 1
    assert summary["prolonged_mouth_openings"] == 1
    html = report(log).read_text(encoding="utf-8")
    assert "Reasoning &amp; voice actuation" in html
    assert "Operational closure-burden tiers" in html
    assert WARNINGS[0] in html
