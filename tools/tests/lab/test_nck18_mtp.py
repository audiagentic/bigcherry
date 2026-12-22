"""Check counter deltas, including mixed steps and no speculation."""

import pytest
from lab.radiance.nck18_mtp import COUNTERS, summarize


def test_mtp_deltas():
    before = dict.fromkeys(COUNTERS, 10)
    after = dict(
        before,
        engine_steps_decode_total=18,
        engine_steps_mixed_total=12,
        engine_step_seconds_decode_total=10.125,
        draft_tokens_total=30,
        draft_accepted_total=25,
    )
    row = summarize(before, after, 0.5, [11, 11])
    assert row["acceptance"] == 0.75
    assert row["tokens_per_step"] == 2
    assert row["decode_ms_step"] == 15.625
    assert row["wall_tps"] == 44
    assert row["cache_tokens"] == 10


def test_mtp_no_drafts():
    before = dict.fromkeys(COUNTERS, 0)
    after = dict(before, engine_steps_decode_total=10)
    assert summarize(before, after, 1, [11])["acceptance"] is None
    with pytest.raises(ValueError):
        summarize(before, before, 1, [11])
    with pytest.raises(ValueError):
        summarize(before, dict(after, draft_accepted_total=2), 1, [11])


def test_hybrid_counters_appear_after_first_proposal():
    before = dict.fromkeys(COUNTERS, 0)
    after = dict(before, engine_steps_decode_total=10, draft_hybrid_lookup_total=3)
    row = summarize(before, after, 1, [11])
    assert row["draft_hybrid_lookup_total"] == 3
    assert row["draft_hybrid_unahead_total"] == 0
    with pytest.raises(ValueError, match="reset"):
        summarize(dict(before, draft_hybrid_lookup_total=4), after, 1, [11])


def test_adaptive_verify_depths():
    from lab.radiance.nck18_mtp import verify_depths

    lines = [
        'radiance:draft_verify_depth_total{model="nano",depth="1"} 9',
        'radiance:draft_verify_depth_total{model="nano",depth="3"} 6',
    ]
    before = dict.fromkeys(COUNTERS, 0)
    after = dict(before, engine_steps_decode_total=10, depths=verify_depths(lines))
    assert summarize(before, after, 1, [11])["mean_verify_depth"] == 1.8
    before["depths"] = {1: 3}
    row = summarize(before, after, 1, [11])
    assert row["verify_depth_counts"] == {1: 6, 3: 6}
    assert row["mean_verify_depth"] == 2
    with pytest.raises(ValueError, match="reset"):
        summarize(before, dict(after, depths={}), 1, [11])
    with pytest.raises(ValueError, match="ambiguous"):
        verify_depths(lines * 2)
    assert summarize(before, dict(after, depths={1: 3}), 1, [11])["mean_verify_depth"] is None
