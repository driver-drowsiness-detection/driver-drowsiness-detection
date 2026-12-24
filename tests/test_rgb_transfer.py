"""RGB input, independent splits, diagnostic interpretation and graph parity."""
import json
from pathlib import Path

import numpy as np
import pytest

from marvel.training.transforms import RGB_PREPROCESS, array_from_bgr

ROOT = Path(__file__).resolve().parents[1]


def test_rgb_input_order_floor_and_offset():
    bgr = np.full((32, 64, 3), 60, dtype=np.uint8)
    bgr[0, 0, 2] += 12
    x = array_from_bgr(bgr, RGB_PREPROCESS)
    assert x.shape == (3, 32, 64)
    assert x.dtype == np.float32
    assert x[0, 0, 0] == pytest.approx(1 - 1 / 2048)
    assert np.count_nonzero(x[1:]) == 0
    np.testing.assert_allclose(x, array_from_bgr(bgr + 40, RGB_PREPROCESS))
    assert array_from_bgr(bgr).shape == (1, 32, 64)
    with pytest.raises(ValueError):
        array_from_bgr(bgr, dict(RGB_PREPROCESS, order="BGR"))


def test_cached_training_matches_camera(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from train_rgb import transform
    from marvel.training.transforms import resize_rgb
    crop = np.random.default_rng(41).integers(0, 256, (18, 37, 3), dtype=np.uint8)
    cached = torch.tensor(resize_rgb(crop)).permute(2, 0, 1)[None]
    expected = transform(cached, True)[0].numpy()
    np.testing.assert_allclose(array_from_bgr(crop, RGB_PREPROCESS), expected, atol=2e-6)


def test_cew_keeps_related_faces_together(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from prepare_rgb import SUBJECTS, cew_split
    row = dict(source_face_class="closed", source_image_group="group1", source_identity_hint="")
    assert cew_split(dict(row, eye_side="left")) == cew_split(dict(row, eye_side="right"))
    opened = dict(row, source_face_class="open", source_identity_hint="person")
    assert cew_split(opened) == cew_split(dict(opened, source_image_group="other"))
    with pytest.raises(ValueError):
        cew_split(dict(row, source_image_group=""))
    all_ids = [s for cohort in SUBJECTS.values() for s in cohort]
    assert len(set(all_ids)) == len(all_ids)


def test_cew_evaluation_requires_split_for_rgb(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import compare_faces
    monkeypatch.setattr(compare_faces, "verified_profile", lambda _: {"channels": 3})
    monkeypatch.setattr("sys.argv", ["compare_faces.py", "--cew", "faces", "report.json"])
    with pytest.raises(SystemExit) as exc:
        compare_faces.main()
    assert exc.value.code == 2
    assert "RGB training used CEW" in capsys.readouterr().err


def test_comparison_rejects_unreviewed_labels(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import compare_faces
    monkeypatch.setattr(compare_faces, "read_manifest", lambda _: [
        {"label_source": "human", "annotation_status": "pending"}
    ])
    with pytest.raises(ValueError, match="Reviewed human"):
        next(compare_faces.reviewed_samples(None, None, None))


def test_weight_study_rejects_test_set(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import compare_faces
    monkeypatch.setattr("sys.argv", ["compare_faces.py", "--cew", "faces", "--weights",
                                    "--split", "test", "report.json"])
    with pytest.raises(SystemExit):
        compare_faces.main()
    assert "CEW validation only" in capsys.readouterr().err


def test_weight_study_counts_abstentions_at_both_endpoints(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from compare_faces import validation_weights

    def sample(label, ear, cnn):
        return label, {method: dict(estimates=[
            dict(sample_id="one", t=0, side=side, method=method, value=value, valid=value is not None,
                 track="track") for side in ("left", "right")])
            for method, value in (("ear", ear), ("cnn", cnn))}
    settings = dict(ear_calibration=dict(slope=-40, intercept=10), fusion_threshold=.5, alpha=.25)
    result = validation_weights([sample("OPEN", .1, 0), sample("CLOSED", .1, 1),
                                 sample("CLOSED", None, 1)], settings)
    rows = result["grid"]
    assert [r["alpha"] for r in rows] == [0, .25, .5, .75, 1]
    assert all(r["unknown_closed"] == 1 for r in rows)
    assert rows[0]["balanced_correct"] == .25
    assert rows[-1]["balanced_correct"] == .75
    assert result["runtime_settings_adopted"] is False


def test_rank_diagnostics_and_pair_abstentions(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from diagnose_transfer import diagnostics, pairs
    y = [0, 0, 1, 1]
    report = diagnostics(y, [.25, .5, .5, .75])
    assert report["auc"] == .875
    assert report["min_fp_to_reach_90pct_recall"] == 1
    assert pairs(y, [.1, .9, .9, .9])["unknown_open"] == 1
    with pytest.raises(ValueError):
        pairs([0, 1], [.1, .9])


def test_rgb_checkpoint_export_and_runtime(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from marvel.cognition.cnn_architecture import RGBEyeCNN
    from marvel.cognition.cnn_inference import CNN, OpenCVCNN, sha256
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import export_onnx

    checkpoint = tmp_path / "eye.pt"
    graph = tmp_path / "eye.onnx"
    torch.save(dict(state_dict=RGBEyeCNN().state_dict(), class_map={"open": 0, "closed": 1},
                    preprocess=RGB_PREPROCESS), checkpoint)
    monkeypatch.setattr("sys.argv", ["export_onnx.py", str(checkpoint), str(graph)])
    export_onnx.main()
    source = CNN(checkpoint)
    converted = OpenCVCNN(graph, sha256(checkpoint))
    crop = np.random.default_rng(9).integers(0, 256, (22, 45, 3), dtype=np.uint8)
    assert converted.logit(crop) == pytest.approx(source.logit(crop), abs=1e-5)
    sidecar = Path(str(graph) + ".json")
    metadata = json.loads(sidecar.read_text())
    metadata["preprocess"]["channels"] = 4
    sidecar.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="identity"):
        OpenCVCNN(graph, sha256(checkpoint))
