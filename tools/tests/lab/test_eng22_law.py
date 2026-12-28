import numpy as np
import pytest

from lab.radiance import eng22_compare as compare
from lab.radiance import eng22_law as law


def test_trace_uses_ids_even_for_same_text():
    top = [dict(id=i, logprob=-i, token="?") for i in range(5)]
    choice = dict(token_ids=[0], finish_reason="stop",
                  logprobs=dict(content=[dict(id=0, top_logprobs=top)]))
    assert law.greedy_trace(choice)[0][1][3] == [3, -3]
    choice["token_ids"] = [1]
    with pytest.raises(ValueError, match="differ"):
        law.greedy_trace(choice)


def test_flip_only_after_shared_prefix():
    left = [[1, [[1, -.1]]], [2, [[2, -.2], [3, -.3]]]]
    right = [[1, [[1, -.15]]], [3, [[3, -.12], [2, -.4]]]]
    shared, flip = compare.first_flip(left, right)
    assert shared == pytest.approx([.05])
    assert flip["position"] == 2
    assert flip["gaps"] == pytest.approx([.1, .28])
    right[-1][1].pop()
    assert compare.first_flip(left, right)[1]["gaps"][1] is None
    assert compare.first_flip(left, right[:1])[1]["ids"] == []


def test_rollover_prompts_do_not_count_twice(monkeypatch):
    def fake(url, endpoint, body):
        return {"id": body["seed"]}
    monkeypatch.setattr(law, "post", fake)
    monkeypatch.setattr(law, "greedy_trace", lambda c: [[c["id"], [[c["id"], 0]]]])
    monkeypatch.setattr(law, "measured", lambda url, model, n, run, **kwargs: dict(rows=run()))
    rows = list(law.greedy("url", "model"))
    assert all(len(group["rows"]) == group["load"] for group in rows)
    summary = compare.greedy_summary([rows] * 3)
    assert summary["candidate"]["shared"] == 96
    assert not summary["candidate"]["flips"]
    with pytest.raises(ValueError):
        compare.greedy_summary([rows, rows, rows[:-1]])


def test_samples_keep_early_stop_and_reject_overlap(monkeypatch):
    def fake(url, endpoint, body):
        assert endpoint == "completions" and body["max_tokens"] == 24
        return dict(token_ids=[body["seed"]], finish_reason="stop")
    monkeypatch.setattr(law, "post", fake)
    monkeypatch.setattr(law, "measured", lambda url, model, n, run, **kwargs: dict(rows=run()))
    rows = list(law.sample("url", "model", 1, 0, 2))
    data = compare.samples(rows, 1, 2)
    assert data.shape == (4, 2, 9)
    assert data[3, 1].tolist() == [4008] + [-1] * 8
    with pytest.raises(ValueError):
        compare.samples(rows * 2, 1, 2)
    with pytest.raises(ValueError):
        compare.samples(rows, 0, 2)


def test_permutations_detect_joint_change_with_equal_marginals():
    a = np.repeat([[0]*9, [1]*9], 30, axis=0)
    b = a.copy()
    b[:, 1::2] = 1 - b[:, 1::2]
    d = compare.distances(compare.encode(np.vstack([a, b]), 1), 1000, np.random.default_rng(10))
    assert d[0].tolist() == [0]*8 + [1]*8
    assert d[1:, 8:].max() < 1
    assert compare.entropy(a[:, 1]) == 1
    assert compare.holm(np.array([.03, .001, .04])).tolist() == pytest.approx([.06, .003, .06])


def test_margin_tracks_reference_pair_and_stops_at_flip():
    ref = [[1, [[1, -.1], [2, -.3]]]] * 3
    trace = [[1, [[1, -.2], [3, -.5]]], [2, [[2, -.1], [1, -.4]]], ref[0]]
    gaps, missing, count = compare.margins(ref, trace)
    assert gaps == pytest.approx({1: .5})
    assert (missing, count) == (1, 2)


def test_tail_bins_pool_across_arms_and_separate_pairs():
    pool = np.tile(np.arange(9), (30, 1))
    pool[:11, 2] = 50
    encoded = compare.encode(pool, 20)
    assert np.all(encoded[:, 1] == -1)
    assert np.all(encoded[:, 9:11] == -1)
    assert np.all(encoded[:, 0] >= 0)
    assert np.all(compare.encode(pool, 1) >= 0)


def test_stock_power_uses_count_changes_and_paired_resplits():
    rng = np.random.default_rng(81)
    controls = [rng.integers(0, 2, size=(4, 1000, 16)) for _ in range(2)]
    result = compare.power(controls, [.06] * 64, .03, repeats=40)
    assert result["targets"] == 64
    assert result["single_median"][0] < result["single_median"][2]
    assert result["widespread"][2] == 1


def test_replication_has_disjoint_seeds(monkeypatch):
    def fake(url, endpoint, body):
        assert body["prompt"] == law.OPENINGS[0]
        return dict(token_ids=[1] * 24, finish_reason="length")
    monkeypatch.setattr(law, "post", fake)
    monkeypatch.setattr(law, "measured", lambda url, model, n, run: dict(rows=run()))
    arm, = law.sample("url", "glimmer", 2, 0, 200, replicate=True)
    assert [r["seed"] for r in arm["rows"]] == list(range(28001, 32001))
    with pytest.raises(ValueError):
        list(law.sample("url", "glimmer", 1, 0, 200, replicate=True))


def test_pooled_stock_tv_uses_correct_denominators():
    pool = np.array([[1], [1], [1], [0], [0], [0]])
    d = compare.distances(pool, 1000, np.random.default_rng(10), first_size=2)
    assert d[0, 0] == .75
    # Either both sampled ids equal (six of fifteen choices), or they differ.
    assert compare.permutation_p(d)[0] == pytest.approx(.4, abs=.05)
    assert np.all(np.isin(d, [0, .75]))


def test_flash_rejects_pilot_and_checks_inputs(monkeypatch):
    monkeypatch.setattr(law, "post", lambda *_: dict(token_ids=[9]*24, finish_reason="length"))
    monkeypatch.setattr(law, "measured", lambda url, model, n, run: dict(rows=run()))
    batch, = law.sample("url", "flashnext", 2, 0, 1000, fresh=True)
    assert [r["seed"] for r in batch["rows"]] == list(range(48001, 52001))
    assert compare.samples([batch], 2, 1000, offset=40000).shape == (4, 1000, 9)
    with pytest.raises(ValueError):
        compare.samples([batch], 2, 1000)
    with pytest.raises(ValueError):
        list(law.sample("url", "flashnext", 0, 0, 200, fresh=True))


def test_stock_gate_blocks_candidate(monkeypatch):
    arms = [[dict(model="flashnext", stats=dict(rows_unspec=0))] for _ in range(3)]
    monkeypatch.setattr(compare, "samples", lambda *args, **kw: np.zeros((4, 1000, 9)))
    def drift(pool, draws, rng):
        d = np.zeros((draws + 1, 16))
        d[0] = 1
        return d
    monkeypatch.setattr(compare, "distances", drift)
    result = compare.flash_summary(arms)
    assert result["decision"] == "stock drift"
    assert "focus_tv" not in result
