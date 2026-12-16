"""Use generated local recordings. No webcam or real participant needed."""
import hashlib
import json
from pathlib import Path
import runpy

import cv2
import numpy as np
import pytest

from marvel.event_review import EventReview, validate_intervals
from marvel.perception.recording import recorded_frames

ROOT = Path(__file__).resolve().parents[1]
score = runpy.run_path(str(ROOT / "scripts/evaluate_events.py"))["score"]
POLICY = {"close-seconds": 1.5, "max-gap-seconds": .25}


def recording(tmp_path):
    manifest = tmp_path / "frames.csv"
    rows = ["saved_index,timestamp_s,frame_path,prompt"]
    for i in range(11):
        assert cv2.imwrite(str(tmp_path / f"{i}.png"), np.full((10, 10, 3), i, np.uint8))
        rows.append(f"{i},{i/4},{i}.png,do not display")
    manifest.write_text("\n".join(rows))
    meta = dict(saved_frames=11, subject_id="test_subject", session_id="example",
                status="completed", predictions_used=False)
    (tmp_path / "recording.json").write_text(json.dumps(meta))
    return manifest


def review(path, reviewer="r", split="calibration"):
    return EventReview(path, path.with_name("labels.json"), reviewer, split, POLICY)


def test_prefetch_keeps_order_and_hashes_only_consumed_images(tmp_path):
    path = recording(tmp_path)
    digest = hashlib.sha256()
    replay = recorded_frames(path, digest=digest)
    t, image, cycle, index = next(replay)
    assert (t, int(image[0, 0, 0]), cycle, index) == (0, 0, 0, 0)
    replay.close()
    expected = hashlib.sha256((tmp_path / "0.png").read_bytes()).digest()
    assert digest.hexdigest() == hashlib.sha256(expected).hexdigest()
    assert [int(row[1][0, 0, 0]) for row in recorded_frames(path, 2)] == list(range(11))*2


def test_prefetch_propagates_failure_at_bad_frame(tmp_path):
    path = recording(tmp_path)
    (tmp_path / "1.png").write_bytes(b"invalid")
    replay = recorded_frames(path)
    assert next(replay)[3] == 0
    with pytest.raises(ValueError, match="Unreadable"):
        next(replay)


def make_log(manifest, path):
    digest = hashlib.sha256()
    rows = [dict(type="run", source_kind="frames", alert_mode="ear", bundle_id="demo",
                 experimental_policy=dict(close_s=1.5, max_gap_s=.25),
                 recording_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())]
    for t, _, _, i in recorded_frames(manifest, digest=digest):
        closed = 1 <= i < 9
        alert = [dict(kind="PROLONGED_CLOSURE", t=t, mode="ear")] if i == 7 else []
        decision = dict(events=alert, track="a", observation="CLOSED" if closed else "OPEN")
        rows.append(dict(type="observation", frame_index=i, t=t, face_status="valid",
                         modes={"ear": {"decision": decision}}, processing_ms=1))
    rows.append(dict(type="run_end", media_exhausted=True, frames=11, images_sha256=digest.hexdigest()))
    result = [dict(run_id="test", synthetic=False, **row) for row in rows]
    write_log(path, result)
    return result


def write_log(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows))


def test_resume_undo_export_and_score(tmp_path):
    path = recording(tmp_path)
    session = review(path)
    assert not session.intervals
    with pytest.raises(ValueError, match="last frame"):
        session.export()
    session.mark(1, "negative")
    with pytest.raises(ValueError, match="Short blinks"):
        session.mark(3, "closure_event")
    assert session.cursor == 1
    session.mark(9, "closure_event")
    with pytest.raises(ValueError, match="changed"):
        review(path, "other")
    with pytest.raises(ValueError, match="changed"):
        review(path, split="test")
    session = review(path)
    assert session.cursor == 9
    session.undo()
    assert session.cursor == 1
    session.mark(9, "closure_event")
    session.mark(10, "negative")
    log = tmp_path / "run.jsonl"
    make_log(path, log)
    with pytest.raises(ValueError, match="policy"):
        score(log, json.loads(session.draft.read_text()))
    labels = json.loads(session.export().read_text())
    assert "do not display" not in json.dumps(labels)
    assert labels["predictions_shown"] is False
    with pytest.raises(FileExistsError):
        review(path)
    result = score(log, labels)["modes"]["ear"]
    assert result["onset_to_alert_s"] == [1.5]
    assert result["false_alerts"] == result["missed"] == 0
    assert result["observed_negative_seconds"] == .5
    with pytest.raises(ValueError, match="policy"):
        score(log, dict(labels, close_s=2))


def test_changed_images_block_resume_export_and_scoring(tmp_path):
    manifest = recording(tmp_path)
    session = review(manifest)
    session.mark(10, "negative")
    labels = dict(session.identity, intervals=session.intervals)
    assert cv2.imwrite(str(tmp_path / "3.png"), np.zeros((12, 12, 3), np.uint8))
    with pytest.raises(ValueError, match="changed"):
        review(manifest)
    with pytest.raises(ValueError, match="changed"):
        session.export()
    log = tmp_path / "run.jsonl"
    make_log(manifest, log)
    with pytest.raises(ValueError, match="digest mismatch"):
        score(log, labels)


def test_unscorable_gap_and_boundaries():
    times = [0, .25, 1, 1.25]
    parts = [dict(start=0, end=.25, label="negative"), dict(start=.25, end=1, label="unscorable"),
             dict(start=1, end=1.25, label="negative")]
    assert validate_intervals(parts, times, 1.5, .25) == 3
    with pytest.raises(ValueError, match="gap"):
        validate_intervals([dict(start=0, end=1.25, label="negative")], times, 1.5, .25)
    with pytest.raises(ValueError, match="original"):
        validate_intervals([dict(start=0, end=.18, label="negative")], times, 1.5, .25)
    with pytest.raises(ValueError, match="one event"):
        validate_intervals([dict(start=0, end=1, label="closure_event"),
                            dict(start=1, end=2, label="closure_event")], [0, 1, 2], 1, 1)


@pytest.mark.parametrize("issue", ["stopped", "repeat", "index", "mixed", "flag", "mode", "empty"])
def test_wrong_or_partial_run_cannot_score(tmp_path, issue):
    manifest = recording(tmp_path)
    session = review(manifest)
    session.mark(10, "negative")
    labels = json.loads(session.export().read_text())
    log = tmp_path / "run.jsonl"
    rows = make_log(manifest, log)
    if issue == "stopped":
        rows[-1]["media_exhausted"] = False
    elif issue == "repeat":
        rows[0]["passes"] = 2
    elif issue == "index":
        rows[3]["frame_index"] = 0
    elif issue == "mixed":
        rows[2]["run_id"] = "another"
    elif issue == "flag":
        labels["synthetic"] = 0
    elif issue == "mode":
        rows[2]["modes"] = {}
    else:
        rows.clear()
    write_log(log, rows)
    with pytest.raises(ValueError):
        score(log, labels)


def test_scripted_manifest_never_enters_human_review(tmp_path):
    manifest = recording(tmp_path)
    rows = manifest.read_text().splitlines()
    manifest.write_text("\n".join([rows[0] + ",synthetic"] + [r + ",1" for r in rows[1:]]))
    with pytest.raises(ValueError, match="synthetic"):
        review(manifest)


def test_reviewed_report_keeps_private_fields_out_of_page(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from session_report import report
    manifest = recording(tmp_path)
    session = review(manifest)
    session.mark(10, "negative")
    log = tmp_path / "personal_name.jsonl"
    make_log(manifest, log)
    page = report(log, session.export()).read_text(encoding="utf-8")
    assert "calibration" in page and "False / hour" in page
    assert all(word not in page for word in ["test_subject", "personal_name", str(tmp_path), "<script"])
    with pytest.raises(FileExistsError):
        report(log)


def test_study_rejects_repeats_mixed_splits_and_changed_models(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from evaluate_study import study
    pairs = []
    for index in range(2):
        folder = tmp_path / str(index)
        folder.mkdir()
        path = recording(folder)
        assert cv2.imwrite(str(folder / "0.png"), np.full((10, 10, 3), 50+index, np.uint8))
        meta = folder / "recording.json"
        meta.write_text(json.dumps(dict(json.loads(meta.read_text()), session_id=f"session{index}")))
        session = review(path)
        if index:
            session.mark(1, "negative")
            session.mark(9, "closure_event")
        session.mark(10, "negative")
        log = folder / "run.jsonl"
        rows = make_log(path, log)
        for item in rows[1:-1]:
            for name in ("cnn", "fusion"):
                branch = json.loads(json.dumps(item["modes"]["ear"]))
                for event in branch["decision"]["events"]:
                    event["mode"] = name
                item["modes"][name] = branch
        write_log(log, rows)
        pairs.append((log, session.export()))
    result = study(pairs, "calibration")
    assert result["participants"] == 1 and result["pooled"]["sessions"] == 2
    assert "test_subject" not in json.dumps(result)
    r = result["pooled"]["modes"]["fusion"]
    assert r["detected"] == r["false_alerts"] == 1
    assert r["observed_negative_seconds"] == 3
    assert r["false_per_observed_negative_hour"] == 1200
    assert r["onset_to_alert_s"]["p95"] == 1.5
    with pytest.raises(ValueError, match="Repeated"):
        study(pairs + pairs, "calibration")
    with pytest.raises(ValueError, match="partition"):
        study(pairs, "test")
    rows[0]["landmark_sha256"] = "changed"
    write_log(log, rows)
    with pytest.raises(ValueError, match="policy"):
        study(pairs, "calibration")
