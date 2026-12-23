"""Full vocabulary comparison against a separate trunk."""

import json

import numpy as np
import pytest
from lab.radiance.nck13_paired import compare


def record(path, probabilities):
    path.mkdir()
    meta = {
        "format": "radiance-kld-1",
        "model": path.name,
        "n_vocab": 3,
        "top": 2,
        "rows": 1,
        "corpus_fnv1a64": "a",
        "docs": [{"tokens": 2, "score_from": 0, "row0": 0}],
    }
    (path / "kld.json").write_text(json.dumps(meta))
    np.array([0, 1], "<i4").tofile(path / "tokens.i32")
    lp = np.log(probabilities)
    lp.astype("<f2").tofile(path / "logp.f16")
    np.array([-lp[1], 0], "<f4").tofile(path / "rows.f32")
    np.array(
        [(i, lp[i]) for i in np.argsort(-lp)[:2]], [("id", "<i4"), ("lp", "<f4")]
    ).tofile(path / "top.bin")


def test_direction_and_top_restoration(tmp_path):
    p, q = tmp_path / "p", tmp_path / "q"
    record(p, [0.6, 0.3, 0.1])
    record(q, [0.3, 0.6, 0.1])
    assert compare(p, p)["mean"] == 0
    result = compare(p, q)
    assert result["mean"] == pytest.approx(0.3 * np.log(2), abs=2e-5)
    assert result["p99_9"] == result["mean"]
    assert result["top1"] == 0
    assert result["ppl_ratio"] == pytest.approx(0.5)
    np.array([1, 1], "<i4").tofile(q / "tokens.i32")
    with pytest.raises(ValueError, match="token mismatch"):
        compare(p, q)


def test_malformed_tail(tmp_path):
    p = tmp_path / "p"
    record(p, [0.6, 0.3, 0.1])
    np.array([0, 0, np.nan], "<f2").tofile(p / "logp.f16")
    with pytest.raises(ValueError, match="nonfinite"):
        compare(p, p)
    (p / "logp.f16").write_bytes(b"")
    with pytest.raises(ValueError, match="wrong size"):
        compare(p, p)


def test_paired_bootstrap():
    from lab.radiance.nck13_paired import paired_blocks

    docs = [{"row0": 0}, {"row0": 1}]
    control = (np.zeros(4), np.array([True, False, False, True]))
    trial = (np.array([1, 0, 0, 0]), np.array([False, True, False, True]))
    result = paired_blocks(docs, control, trial)
    assert result["resamples"] == 4
    assert result["mean_kl_delta"] == 0.25
    assert result["mean_kl_ci95"] == pytest.approx([0.01875, 0.94375])
    assert result["top1_delta"] == 0
    assert result["baseline_only"] == result["candidate_only"] == 1
    assert result["both"] == result["neither"] == 1
    assert result["documents"] == [[1.0, -1.0], [0.0, 1 / 3]]


def test_large_bootstrap_gate():
    from lab.radiance.nck13_paired import paired_blocks, passes

    docs = [{"row0": i} for i in range(16)]
    equal = (np.zeros(16), np.ones(16, dtype=bool))
    worse_kl = (np.ones(16), equal[1])
    worse_top = (equal[0], np.zeros(16, dtype=bool))
    result = paired_blocks(docs, equal, equal)
    assert result["resamples"] == 50000
    assert passes(result)
    assert not passes(paired_blocks(docs, equal, worse_kl))
    assert not passes(paired_blocks(docs, equal, worse_top))
    assert passes(paired_blocks(docs, worse_top, equal))


def test_short_recording_cannot_qualify(tmp_path):
    p, q = tmp_path / "p", tmp_path / "q"
    record(p, [0.6, 0.3, 0.1])
    record(q, [0.6, 0.3, 0.1])
    with pytest.raises(ValueError, match="at least 12"):
        compare(p, q, p, gate=True)


def test_confidence_and_actual_tokens(tmp_path):
    p, q = tmp_path / "p", tmp_path / "q"
    record(p, [0.6, 0.3, 0.1])
    record(q, [0.3, 0.6, 0.1])
    result = compare(p, q)["disagreements"]
    assert result["reference_hits"] == 0
    assert result["candidate_only_hits"] == result["second_choice"] == 1
    assert result["largest_gap_candidate_hit"]
    assert result["median_probability_gap"] == pytest.approx(0.3)
    assert [c["changed"] for c in result["confidence"]] == [1, 0, 0]
    record(tmp_path / "outside", [0.1, 0.3, 0.6])
    tail = compare(p, tmp_path / "outside")["disagreements"]
    assert tail["max_probability_gap"] == pytest.approx(0.5, abs=0.001)
    assert compare(p, p)["disagreements"]["changed"] == 0


def test_same_model_requires_file_identity(tmp_path):
    from lab.radiance.nck13_paired import same_model

    model = tmp_path / "example.rad"
    model.touch()
    other = tmp_path / "other"
    other.mkdir()
    (other / model.name).touch()
    assert same_model(str(model), model.name, tmp_path)
    assert not same_model(str(model), model.name, None)
    assert not same_model(str(model), model.name, other)
