"""Verify the portable offline check and the replay comparison contract."""
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))


def test_controlled_demo_uses_current_profile_and_distinguishes_unknown(tmp_path):
    from check_marvel import scripted
    from session_report import report
    log = tmp_path / "probe.jsonl"
    bundle = json.loads((ROOT / "configs/phase1.json").read_text())
    comparison = json.loads((ROOT / bundle["comparison"]).read_text())
    events = scripted(log, bundle, comparison)
    assert set(events) == {"ear", "cnn", "fusion"}
    assert events["cnn"] == [("PROLONGED_CLOSURE", 4.5), ("RECOVERED", 6), ("MONITORING_UNAVAILABLE", 9)]
    with pytest.raises(ValueError, match="probes"):
        report(log)
    html = report(log, checks={"scripted_events": events}).read_text(encoding="utf-8")
    assert "Scripted scores" in html and "Offline system check" in html
    assert "69 / 101" in html and "<svg " in html
    assert "Processing · p95" not in html


def test_kit_hash_verification(tmp_path):
    from check_marvel import verify_files
    assert verify_files(tmp_path) is None
    rows = []
    for name in ("configs/phase1.json", "scripts/monitor.py", "models/face_landmarker.task"):
        path = tmp_path / name
        path.parent.mkdir()
        path.write_bytes(b"kit")
        rows.append(f"{hashlib.sha256(b'kit').hexdigest()}  {name}")
    (tmp_path / "SHA256SUMS").write_text("\n".join(rows))
    assert verify_files(tmp_path) == 3
    path.write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        verify_files(tmp_path)


def fixture(run_id):
    header = dict(type="run", source_kind="frames", bundle_id="demo", synthetic=True, passes=1,
        recording_sha256="csv", landmark_sha256="task", ear_fit_sha256=None, experimental_policy={},
        comparison_config={}, pose_calibration=None, perception_config=dict(driver_roi=[0,0,1,1], quality={}),
        cnn=dict(path=run_id, sha256="net"), alert_mode="ear")
    modes = {name: dict(decision=dict(observation="OPEN", state="OPEN", alarm_active=False, events=[]))
             for name in ("ear", "cnn", "fusion")}
    rows = [header, dict(type="observation", modes=modes, synthetic=True, frame_index=0, t=0,
                         face_status="valid"),
            dict(type="run_end", frames=1, images_sha256="images", media_exhausted=True)]
    return [dict(run_id=run_id, **row) for row in rows]


def write(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows))


def test_compare_all_modes_despite_different_paths_and_alert_source(tmp_path):
    from compare_replays import compare
    a, b = tmp_path / "a", tmp_path / "b"
    write(a, fixture("windows"))
    other = fixture("board")
    other[0].update(alert_mode="fusion", paced=True)
    write(b, other)
    assert compare(a, b)["decisions_match"]
    other[1]["modes"]["ear"]["decision"]["observation"] = "UNKNOWN"
    write(b, other)
    result = compare(a, b)
    assert not result["decisions_match"]
    assert result["different_frames_by_mode"] == {"ear": 1}
    assert result["first_difference"]["frame"] == 0


@pytest.mark.parametrize("field", ["images_sha256", "media_exhausted", "model", "time", "mode"])
def test_unmatched_replays_rejected(tmp_path, field):
    from compare_replays import compare
    a, b = tmp_path / "a", tmp_path / "b"
    write(a, fixture("a"))
    rows = fixture("b")
    if field == "time":
        rows[1]["t"] = .02
    elif field == "mode":
        del rows[1]["modes"]["cnn"]
    elif field == "model":
        rows[0]["cnn"]["sha256"] = "other"
    else:
        rows[2][field] = False
    write(b, rows)
    with pytest.raises(ValueError):
        compare(a, b)


def test_summary_rejects_joined_logs_and_handles_single_frame(tmp_path):
    from session_report import report
    from profile_runtime import summarize
    path = tmp_path / "single.jsonl"
    rows = fixture("test")
    write(path, rows)
    page = report(path).read_text(encoding="utf-8")
    assert "requires at least two samples" in page
    write(path, rows + rows)
    with pytest.raises(ValueError, match="Mixed"):
        summarize(path)
