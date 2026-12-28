from types import SimpleNamespace

import pytest

from lab.radiance import eng22_baseline as bench


def stats(n):
    return dict(model="model", started_at=42, steps_decode=2*n, steps_mixed=n, step_ns_decode=6_000_000*n,
                total_requests=4*n, rows_unspec=0, max_num_seqs=8,
                draft_positions=[dict(reached=8*n, accepted=4*n)])


def test_aggregate_and_conditional_acceptance():
    end = stats(2)
    end["draft_positions"].append(dict(reached=4, accepted=2))
    row = bench.counters(stats(1), end, 4)
    assert row["decode_ms_per_step"] == 3
    assert row["accepted_per_generation_step"] == 2
    assert bench.truncated_yield(row["positions"], 0) == 1
    assert bench.truncated_yield(row["positions"], 2) == 1.75
    with pytest.raises(ValueError):
        bench.truncated_yield(row["positions"], 3)
    with pytest.raises(ValueError):
        bench.truncated_yield([dict(reached=0, accepted=0)], 1)


@pytest.mark.parametrize("changes", [
    dict(started_at=43), dict(total_requests=9), dict(step_ns_decode=1), dict(draft_positions=[]),
    dict(draft_positions=[dict(reached=10, accepted=8)]),
])
def test_reject_unattributable_round(changes):
    with pytest.raises(ValueError):
        bench.counters(stats(1), dict(stats(2), **changes), 4)


def test_round_uses_two_snapshots_and_wall_span(monkeypatch):
    snapshots = iter([stats(1), stats(2)])
    monkeypatch.setattr(bench, "snapshot", lambda url: next(snapshots))

    def stream(url, model, i, prompt, tokens, temperature, timeout, seed):
        assert seed == 7+i
        return SimpleNamespace(stream=i, tokens=8, prompt_tokens=5, t_start=i, t_end=i+1,
                               start_wall_ns=i, first_wall_ns=i, end_wall_ns=i+1, gaps_ms=[],
                               ok=True, text_sha256=str(i), usage_source="server", finish_reason="length")

    monkeypatch.setattr(bench, "one_stream", stream)
    row = bench.measure("test", "model", 4, "pattern", 7, 0.8, 8)
    assert row["tokens_per_s"] == 8
    assert row["clients"] == 4 and row["max_num_seqs"] == 8
    assert [s["text_sha256"] for s in row["streams"]] == list("0123")


def test_screen_requires_gain_beyond_control_spread():
    positions = [dict(reached=10, accepted=5), dict(reached=5, accepted=0)]
    result = bench.screen(positions, {0: [6.5], 1: [8], 2: [10, 11]}, 4, 2)
    assert result[1]["projected_tps"] == 750
    assert result[1]["above_spread"]
    assert not result[0]["above_spread"]
    assert not result[2]["above_spread"]
    with pytest.raises(ValueError):
        bench.screen(positions, {2: [10]}, 4, 2)
    with pytest.raises(ValueError):
        bench.screen(positions, {1: [0], 2: [10, 11]}, 4, 2)
    with pytest.raises(ValueError):
        bench.screen(positions, {1: [10, 11]}, 4, 1)


def test_full_arm_with_sse_and_usage(monkeypatch, tmp_path):
    import io
    import json
    import sys
    import threading

    monkeypatch.setattr(bench, "sleep", lambda seconds: None)
    requests = 0
    lock = threading.Lock()

    def respond(request, timeout):
        nonlocal requests
        if isinstance(request, str):
            assert request == "http://test/stats"
            data = dict(stats(requests), total_requests=requests, running=0, waiting=0, preempted=0)
            return io.BytesIO(json.dumps(data).encode())
        assert request.full_url == "http://test/v1/chat/completions"
        with lock:
            requests += 1
        return io.BytesIO(b'data: {"choices":[{"delta":{"content":"blue"}}]}\n'
                          b'data: {"usage":{"completion_tokens":3,"prompt_tokens":9}}\n'
                          b'data: [DONE]\n')

    out = tmp_path / "arm.jsonl"
    monkeypatch.setattr(bench.urllib.request, "urlopen", respond)
    monkeypatch.setattr(sys, "argv", ["bench", "--url", "http://test", "--model", "model",
                                     "--output", str(out), "--arm", "A1"])
    bench.main()
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [row["clients"] for row in rows] == [4]*8 + [1]*8 + [8]*8
    assert requests == 104
    assert all(s["tokens"] == 3 for row in rows for s in row["streams"])


@pytest.mark.parametrize("running", [0, 1])
def test_snapshot_allows_publication_before_single_read(monkeypatch, running):
    import io
    import json

    calls = []
    monkeypatch.setattr(bench, "sleep", calls.append)

    def respond(url, timeout):
        calls.append(url)
        return io.StringIO(json.dumps(dict(running=running, waiting=0, preempted=0)))

    monkeypatch.setattr(bench.urllib.request, "urlopen", respond)
    if running:
        with pytest.raises(ValueError, match="outstanding requests"):
            bench.snapshot("http://test")
    else:
        assert bench.snapshot("http://test")["running"] == 0
    assert calls == [0.1, "http://test/stats"]


def test_per_round_depths_exclude_prior_requests(monkeypatch):
    from lab.radiance import nck18_mtp

    snapshots = iter([stats(1), stats(2)])
    monkeypatch.setattr(bench, "snapshot", lambda url: next(snapshots))
    base = dict.fromkeys(nck18_mtp.COUNTERS, 0)
    metrics = iter([dict(base, depths={3: 45}),
                    dict(base, depths={1: 3, 3: 46}, engine_steps_decode_total=2,
                         draft_tokens_total=6, draft_accepted_total=3, draft_hybrid_head_total=4)])
    monkeypatch.setattr(nck18_mtp, "metrics", lambda url: next(metrics))
    result = SimpleNamespace(stream=0, tokens=8, prompt_tokens=5, t_start=1, t_end=2,
                             start_wall_ns=1, first_wall_ns=2, end_wall_ns=3, gaps_ms=[],
                             ok=True, text_sha256="a", usage_source="server", finish_reason="length")
    monkeypatch.setattr(bench, "one_stream", lambda *args: result)
    row = bench.measure("test", "model", 4, "pattern", 7, 0.8, 8, draft_metrics=True)
    assert row["draft_metrics"]["verify_depth_counts"] == {1: 3, 3: 1}
    assert row["draft_metrics"]["mean_verify_depth"] == 1.5
    assert row["draft_metrics"]["draft_hybrid_head_total"] == 4


def test_insufficient_slots_abort_before_submitting(monkeypatch):
    monkeypatch.setattr(bench, "snapshot", lambda _: dict(stats(1), max_num_seqs=4))
    with pytest.raises(ValueError, match="4 slots for 8 clients"):
        bench.measure("test", "model", 8, "pattern", 7, 0.8, 8)


def test_private_layout_uses_installed_heat(tmp_path):
    from lab.radiance import arm_yaml
    arm = tmp_path / "arm.yaml"
    arm.write_text('heat: "@bundle/heat/seed"')
    release = tmp_path / "release"
    (release / "heat").mkdir(parents=True)
    with pytest.raises(arm_yaml.ArmError, match="missing release seed"):
        arm_yaml.resolve_bundle_seeds(arm, arm, release)
    seed = release / "heat/seed"
    seed.touch()
    arm_yaml.resolve_bundle_seeds(arm, arm, release)
    assert arm.read_text() == f'heat: "{seed}"'


@pytest.mark.parametrize("layout,model,arm,changes", [
    ("glimmer15-tp3-iq8r-bf16i8", "glimmer", "short2", {"draft-short-from": 2}),
    ("flashnext-4gpu", "flashnext", "load", {
        "draft-verify": "traversal", "draft-depth": "adaptive",
        "draft-depth-load": "on", "num-speculative-tokens": 4,
    }),
])
def test_eng22_render_changes_only_requested_fields(tmp_path, layout, model, arm, changes):
    import os
    from pathlib import Path
    import subprocess

    import yaml

    script = Path(bench.__file__).with_name("eng22-arm.sh")
    layouts = script.parents[3] / "layouts/radiance"

    def render(name):
        out = tmp_path / name
        env = dict(os.environ, RELEASE=str(tmp_path), CONFIGS=str(layouts / "production"), OUT=str(out))
        subprocess.run(["bash", str(script), layout, name, "--render-only"], env=env, check=True)
        return yaml.safe_load((out / "arm.yaml").read_text())

    expected = render("stock")
    expected["models"][model].update(changes)
    assert render(arm) == expected
