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
    monkeypatch.setattr(law, "measured", lambda url, model, n, run: dict(rows=run()))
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
    monkeypatch.setattr(law, "measured", lambda url, model, n, run: dict(rows=run()))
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
    d = compare.distances(np.vstack([a, b]), 1000, np.random.default_rng(10))
    assert d[0].tolist() == [0]*8 + [1]*8
    assert d[1:, 8:].max() < 1
    assert compare.entropy(a[:, 1]) == 1
    assert compare.holm(np.array([.03, .001, .04])).tolist() == pytest.approx([.06, .003, .06])
