"""Card-free tests of the reuse workload and of `workload measure`: a fake server with a real block cache, a fake
bc-serve and no lease."""
from __future__ import annotations

import json
import stat
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from bigcherry.bench import reuse, served_run, workloads
from bigcherry.cli.main import main
from bigcherry.core import host_facts, run_records

BLOCK = 16


def small(**changed) -> dict:
    cfg = {"version": 1, "kind": "reuse", "pressure": False, "seed": 7, "conversations": 3, "passes": 2,
           "shared_tokens": 64, "first_tokens": 80, "turn_tokens": 24, "reply_tokens": 8, "oneshot_every": 2,
           "oneshot_tokens": 48, "hot": 1, "hot_gap": 2, "task_tokens": 40, "tail_tokens": 24,
           "follower_offsets_s": [0.01, 0.05], "burst": 2, "send_interval_s": 0.03,
           "send_jitter_limit_ms": 500.0, "settle_s": 0.01, "request_timeout_s": 30.0}
    return {**cfg, **changed}


class Fake:
    """An OpenAI-compatible server: replies are a function of the prompt, and a prompt's cached tokens are the whole
    blocks it shares with an earlier one."""

    def __init__(self, *, cache=True, host_mib=0, method="", delay=0.0, diverge=False, evictions=0, moved=None,
                 pool=4096, token_bytes=1000):
        self.cache, self.host_mib, self.method, self.delay, self.diverge = cache, host_mib, method, delay, diverge
        self.pool, self.token_bytes = pool, token_bytes
        self.evictions_each, self.moved_each = evictions, moved or {}
        self.blocks, self.prompts, self.lock = set(), [], threading.Lock()
        self.counters = {"evictions": 0, "prefill": 0, "decode_steps": 0}
        self.moved = {"to_host": 0, "restored_tokens": 0, "failures": 0}
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, body, kind="application/json"):
                raw = (body if isinstance(body, str) else json.dumps(body)).encode()
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/v1/models":
                    self.send({"data": [{"id": "fake-model"}]})
                elif self.path == "/metrics":
                    self.send(fake.metrics(), "text/plain")
                elif self.path == "/sessions":
                    held = len(fake.blocks)
                    self.send({"cache_method": fake.method, "moved": dict(fake.moved),
                               "blocks_sum_overlapping": {"device": held, "host": 0},
                               "bytes_sum_overlapping": held * BLOCK * fake.token_bytes})
                else:
                    # the engine's step-time histogram: one decode step of about 21 ms a request so far
                    n = len(fake.prompts)
                    self.send({"kv_tokens_total": 1, "step_time_histogram": {
                        "ratio": 1.01, "min_ns": 1000, "decode": [[1003, n]] if n else [], "mixed": [],
                        "prefill": []}})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/tokenize":
                    base = len(fake.prompts) * 10_000_000
                    self.send({"tokens": [base + i for i in range(len(body["prompt"]) // 4)]})
                else:
                    self.send(fake.complete(body))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def complete(self, body):
        prompt = body["prompt"]
        keys = [hash(tuple(prompt[:end])) for end in range(BLOCK, len(prompt), BLOCK)]
        with self.lock:
            cached = 0
            for key in keys:
                if not self.cache or key not in self.blocks:
                    break
                cached += BLOCK
            self.blocks.update(keys)
            self.prompts.append(prompt)
            self.counters["prefill"] += len(prompt) - cached
            self.counters["decode_steps"] += body["max_tokens"]
            self.counters["evictions"] += self.evictions_each
            for name, each in self.moved_each.items():
                self.moved[name] += each
        time.sleep(self.delay)
        reply = [(sum(prompt) + i) % 50_000 for i in range(body["max_tokens"])]
        if self.diverge:
            reply[3:] = [t + 1 for t in reply[3:]]
        return {"choices": [{"token_ids": reply}], "timings": {"ttft_ms": 0.001 + (len(prompt) - cached) * 0.01},
                "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(reply),
                          "prompt_tokens_details": {"cached_tokens": cached}}}

    def metrics(self):
        labels = f'block_size="{BLOCK}",enable_prefix_caching="{self.cache}",prefix_cache_mib="{self.host_mib}"'
        c = self.counters
        rows = {"radiance:prefix_cache_evictions_total": c["evictions"], "radiance:prefill_tokens_total": c["prefill"],
                "radiance:engine_steps_decode_total": c["decode_steps"],
                "radiance:engine_step_seconds_decode_total": c["decode_steps"] * 0.02,
                "radiance:engine_step_seconds_total": c["decode_steps"] * 0.02 + c["prefill"] * 0.001,
                "radiance:kv_cache_max_tokens": self.pool}
        return "# HELP x\n" + f"vllm:cache_config_info{{{labels}}} 1\n" + "".join(
            f'{name}{{model_name="fake-model"}} {value}\n' for name, value in rows.items())

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def servers():
    made = []

    def make(**kwargs):
        made.append(Fake(**kwargs))
        return made[-1]

    yield make
    for fake in made:
        fake.close()


TEXT = "x" * 40_000


def test_catalog_schedules_are_fixed_and_ordered():
    for name in ("reuse-below-pressure", "reuse-pressure"):
        cfg = workloads.catalog()[name]
        derived = {"conversations": 400, "send_interval_s": 2.0, "prime_interval_s": 1.0} if "pool_multiple" in cfg else None
        turns = reuse.plan(cfg, derived)
        assert turns == reuse.plan(cfg, derived)
        assert turns != reuse.plan({**cfg, "seed": cfg["seed"] + 1}, derived)
        seen = {}
        for turn in turns:
            if turn["parent"]:
                parent = seen[turn["parent"]]
                assert parent["conv"] == turn["conv"]
                assert parent["phase"] == "prime" or parent["offset_s"] < turn["offset_s"]
            seen[turn["id"]] = turn
        kinds = {t["kind"] for t in turns}
        assert kinds == {"first", "return", "hot-return", "oneshot", "fan-leader", "fan-follower", "burst"}
        burst = [t["offset_s"] for t in turns if t["kind"] == "burst"]
        assert len(burst) == cfg["burst"] * cfg["passes"] and len(set(burst)) == cfg["passes"]


def test_a_fixture_holds_complete_prompts_with_the_reference_replies(servers):
    cfg = small()
    fixture = reuse.make_fixture(servers().url, cfg, TEXT)
    turns = {t["id"]: t for t in fixture["turns"]}
    plan = {t["id"]: t for t in reuse.plan(cfg)}
    for turn in turns.values():
        added = sum(count for _, count in plan[turn["id"]]["segments"])
        if turn["parent"]:
            had = turns[turn["parent"]]["prompt"] + turns[turn["parent"]]["reply"]
            assert turn["prompt"][:len(had)] == had and len(turn["prompt"]) == len(had) + added
        else:
            assert len(turn["prompt"]) == added
    firsts = [t["prompt"] for t in turns.values() if t["kind"] == "first"]
    assert reuse.common_prefix(firsts[0], firsts[1]) == cfg["shared_tokens"]
    oneshot = next(t["prompt"] for t in turns.values() if t["kind"] == "oneshot")
    assert reuse.common_prefix(firsts[0], oneshot) == 0


def test_every_arm_is_sent_the_same_prompts_at_times_that_do_not_wait_for_replies(servers):
    cfg = small(reply_tokens=40)   # longer than a cache block, so a reply that differs can cost a whole one
    fixture = reuse.make_fixture(servers().url, cfg, TEXT)
    fast, slow = servers(), servers(delay=0.4, diverge=True)
    hashes, sends = [], []
    for fake in (fast, slow):
        metrics, details, inputs, _ = reuse.run(fake.url, cfg, fixture)
        hashes.append({r["id"]: r["prompt_sha256"] for r in details["requests"]})
        sends.append(details["requests"])
    assert hashes[0] == hashes[1] and sorted(map(tuple, fast.prompts)) == sorted(map(tuple, slow.prompts))
    # replies take 0.4 s, sends are 0.03 s apart: none waited for an earlier reply
    assert all(r["sent_s"] - r["planned_s"] < 0.2 for r in sends[1])
    assert details["replies_exact"] == 0 and metrics["prefill_reply_reuse_lost_tokens"]["median"] > 0


def test_an_unfinished_previous_turn_and_a_late_send_invalidate(servers):
    cfg = small(send_jitter_limit_ms=0.0)
    fixture = reuse.make_fixture(servers().url, cfg, TEXT)
    _, _, _, reasons = reuse.run(servers(delay=0.5).url, cfg, fixture)
    assert "SENT_BEFORE_PREVIOUS_TURN_ENDED" in reasons and "SEND_LATE" in reasons


def test_reply_reuse_lost_and_sharing_bounds():
    head = list(range(40))
    turns = [{"id": "a", "parent": None, "prompt": head + [1] * 24, "reply": [7] * 16},
             {"id": "b", "parent": None, "prompt": head + [2] * 24, "reply": [7] * 16},
             {"id": "c", "parent": None, "prompt": head + [1] * 8 + [3] * 16, "reply": [7] * 16},
             {"id": "d", "parent": "a", "prompt": head + [1] * 24 + [7] * 16 + [4] * 16, "reply": [7] * 16}]

    def row(turn_id, sent, end, ttft_s, cached=0, match=16, parent=None):
        return {"id": turn_id, "phase": "return", "parent": parent, "sent_s": sent, "end_s": end,
                "ttft_ms": ttft_s * 1e3, "cached_tokens": cached, "reply_match_tokens": match, "error": None}

    rows = [row("a", 0.0, 1.0, 0.5, match=5), row("b", 0.1, 1.0, 0.5), row("c", 0.7, 1.0, 0.5, cached=16),
            row("d", 2.0, 3.0, 0.5, cached=64, parent="a")]
    reuse.account({"turns": turns}, rows, BLOCK)
    a, b, c, d = rows
    # the best one other request, in whole blocks, never summed: c shares 48 with a and 32 with b
    assert [r["share_structural_bound_tokens"] for r in rows] == [48, 32, 48, 64]
    # only requests sent earlier and still running count; the first has none
    assert a["share_in_flight_bound_tokens"] == 0 and a["share_in_flight_leader"] is None
    assert b["share_in_flight_bound_tokens"] == 32 and b["share_in_flight_leader"] == "reading"
    assert c["share_in_flight_bound_tokens"] == 48 - 16 and c["share_in_flight_leader"] == "writing"
    assert d["share_in_flight_bound_tokens"] == 0
    # a matched 5 of 16 reply tokens after its 64: the reference tokens past them, in whole blocks, are out of reach
    assert d["reply_reuse_lost_tokens"] == 80 - 64 and d["whole_return"] is True
    # the shared bound stops one token short of the prompt
    twins = [dict(turns[0], id="x"), dict(turns[0], id="y")]
    pair = [row("x", 0.0, 1.0, 0.5), row("y", 0.0, 1.0, 0.5)]
    reuse.account({"turns": twins}, pair, BLOCK)
    assert pair[1]["share_structural_bound_tokens"] == 48


@pytest.mark.parametrize("server, pressure, want", [
    (dict(cache=True), False, []),
    (dict(cache=False), False, []),
    (dict(evictions=1), True, []),
    (dict(), True, ["NO_PRESSURE"]),
    (dict(host_mib=64, method="overlap", moved={"to_host": 1, "restored_tokens": 16}), True, []),
    (dict(host_mib=64, method="copy-all", moved={"to_host": 1}), True, ["HOST_TIER_NOT_EXERCISED"]),
    (dict(moved={"to_host": 1}), False, ["HOST_TIER_ACTIVE_WHEN_OFF"]),
    (dict(moved={"failures": 1}), False, ["TIER_FAILURES"]),
])
def test_an_arm_must_show_it_ran_as_that_arm(servers, server, pressure, want):
    cfg = small(pressure=pressure)
    fixture = reuse.make_fixture(servers().url, cfg, TEXT)
    metrics, details, _, reasons = reuse.run(servers(**server).url, cfg, fixture)
    assert reasons == want
    expected = ("no-cache" if server.get("cache") is False else
                f"gpu+ram {server['method']}" if server.get("host_mib") else "gpu")
    assert details["tier"]["arm"] == expected
    assert (metrics["prefill_cached_tokens"]["median"] > 0) == (server.get("cache") is not False)


def test_a_cache_free_arm_that_reuses_is_invalid():
    facts = {"arm": "no-cache", "failures": 0, "to_host": 0, "restored_tokens": 0, "evictions": 0}
    assert reuse.arm_reasons(facts, [{"cached_tokens": 16}], False) == ["NO_CACHE_ARM_REUSED"]


def test_request_errors_and_changed_work_invalidate(servers):
    cfg = small()
    fixture = reuse.make_fixture(servers().url, cfg, TEXT)
    broken = servers()
    original = broken.complete

    def complete(body):
        answer = original(body)
        if len(broken.prompts) % 3 == 0:
            return {"error": "no"}
        answer["usage"]["prompt_tokens"] += 1
        return answer

    broken.complete = complete
    _, details, _, reasons = reuse.run(broken.url, cfg, fixture)
    assert {"REQUEST_ERRORS", "WORK_DIFFERS_FROM_FIXTURE"} <= set(reasons)
    assert any(r["error"] for r in details["requests"])


def test_every_reuse_metric_reaches_the_record(servers, tmp_path):
    cfg = small(pressure=True)
    fixture = reuse.make_fixture(servers().url, cfg, TEXT)
    extra = {"fixture": tmp_path / "fixture.json"}
    extra["fixture"].write_text(json.dumps(fixture))
    metrics, details = workloads.execute("reuse-pressure", servers().url, tmp_path, cfg, extra=extra)
    assert extra["invalid"] == ["NO_PRESSURE"]
    from .test_mrc06_producers import _manifest    # here: CI also imports this file without its package

    path, _, _ = _manifest(tmp_path)
    details["workload_config"] = cfg
    row = workloads.make_row("reuse-pressure", cfg, metrics, details, workloads.manifest_info(path),
                             run_folder=str(tmp_path / "run"), stamp="2026-11-19T12:00:00+00:00", power={})
    digest = workloads.publish_record(row, work_root=tmp_path, host_snapshot=host_facts.read_owner_start(tmp_path),
                                      extra_inputs=extra["inputs"], invalid=extra["invalid"])
    store = run_records.RunRecordStore(tmp_path)
    record = store.get_record(digest)
    assert {name for group in record["metrics"].values() for name in group} == set(metrics)
    assert record["metric_specs"]["ttft"]["ttft_return_p50_ms"] == {"direction": "lower", "gated": False}
    assert record["metric_specs"]["prefill"]["prefill_cached_tokens"]["direction"] == "higher"
    assert record["metric_specs"]["decode"]["decode_ms_per_step"]["direction"] == "lower"
    assert record["validity"] == {"state": "invalid", "reason_codes": ["NO_PRESSURE"]}
    roles = {entry["role"]: entry["blob"] for entry in record["provenance"]["inputs"]}
    assert store.get_blob(roles["reuse_fixture"]) == extra["fixture"].read_bytes()
    assert set(json.loads(store.get_blob(roles["engine_snapshots"]))) == {"start", "prime", "return"}


def sized(**changed) -> dict:
    cfg = {k: v for k, v in small(**changed).items() if k not in ("conversations", "send_interval_s")}
    return {"pool_multiple": 2.0, "ram_fraction": 0.5, "prime_margin": 1.1, "send_margin": 1.5,
            "decode_share": 0.25, "return_sample": 4, **cfg, "passes": 1, **changed}


def test_a_sized_workload_takes_its_size_and_pace_from_the_reference_server(servers):
    cfg = sized()
    fixture = reuse.make_fixture(servers(pool=1000, token_bytes=2048).url, cfg, TEXT)
    d = fixture["derived"]
    own = cfg["first_tokens"] + cfg["reply_tokens"]
    # twice the pool, the shared head once
    assert d["pool_tokens"] == 1000 and d["conversations"] == -(-(2 * 1000 - cfg["shared_tokens"]) // own)
    assert d["working_set_tokens"] == cfg["shared_tokens"] + d["conversations"] * own
    # the host tier keeps the working set within ram_fraction of VRAM and RAM together
    assert d["host_bytes_per_token"] == 2048
    assert d["host_kv_mib"] == -(-int((d["working_set_tokens"] / 0.5 - 1000) * 2048) // (1 << 20))
    # the fake computes a token in 0.01 ms: intervals follow the measured rate, the margins and the reply time
    assert abs(d["prefill_tps"] - 1e5) / 1e5 < 0.05
    turns = fixture["turns"]
    primes = [t for t in turns if t["phase"] == "prime"]
    assert len(primes) == d["conversations"]
    assert [t["offset_s"] for t in primes[:3]] == [0.0, d["prime_interval_s"], round(2 * d["prime_interval_s"], 3)]
    returns = [t for t in turns if t["kind"] == "return"]
    assert sorted(t["conv"] for t in returns) == reuse.returning(d["conversations"], 4)
    assert returns[0]["offset_s"] == 0.0 and d["send_interval_s"] in {t["offset_s"] for t in turns}
    # the ids and prompts are the ones the schedule gives at any interval
    assert sorted(t["id"] for t in turns) == sorted(t["id"] for t in reuse.plan(cfg, d))
    with pytest.raises(reuse.ReuseError):
        reuse.plan(cfg)


def test_returning_conversations_spread_over_age():
    assert reuse.returning(10, 4) == [0, 3, 6, 9]
    assert reuse.returning(3, 96) == [0, 1, 2] and reuse.returning(5, 0) == [0, 1, 2, 3, 4]


TIERED = dict(method="overlap", moved={"to_host": 1, "restored_tokens": 16})


@pytest.mark.parametrize("server, want", [
    (dict(pool=1000), []),
    (dict(pool=999), ["POOL_DIFFERS"]),
    (dict(pool=1001), ["POOL_DIFFERS"]),
    # a host tier takes its staging out of VRAM: a smaller pool is its cost, a larger one another cap
    (dict(pool=960, host_mib="HOST", **TIERED), []),
    (dict(pool=1001, host_mib="HOST", **TIERED), ["POOL_DIFFERS"]),
    (dict(pool=1000, host_mib=1, **TIERED), ["HOST_SIZE_DIFFERS"]),
])
def test_a_sized_run_must_have_the_pool_and_host_tier_it_was_sized_for(servers, server, want):
    cfg = sized(pressure=False)
    fixture = reuse.make_fixture(servers(pool=1000).url, cfg, TEXT)
    if server.get("host_mib") == "HOST":
        server = {**server, "host_mib": fixture["derived"]["host_kv_mib"]}
    _, details, _, reasons = reuse.run(servers(**server).url, cfg, fixture)
    assert [r for r in reasons if r in ("POOL_DIFFERS", "HOST_SIZE_DIFFERS")] == want
    assert details["derived"] == fixture["derived"]
    assert details["tier"]["pool_tokens"] == server["pool"] and details["tier"]["pool_tokens_fixture"] == 1000


def test_the_structural_bound_is_the_best_other_prompt():
    import random

    rng = random.Random(5)
    for _ in range(20):
        turns = [{"id": f"t{i}", "parent": None, "reply": [],
                  "prompt": [rng.randrange(3) for _ in range(rng.randrange(1, 90))]} for i in range(12)]
        rows = [{"id": t["id"], "phase": "return", "parent": None, "sent_s": 0.0, "end_s": 0.0, "ttft_ms": 1.0,
                 "cached_tokens": 0, "reply_match_tokens": 0, "error": None} for t in turns]
        reuse.account({"turns": turns}, rows, 4)
        for t, row in zip(turns, rows):
            best = max(reuse.common_prefix(t["prompt"], o["prompt"]) for o in turns if o is not t)
            want = min(best, len(t["prompt"]) - 1)
            assert row["share_structural_bound_tokens"] == want - want % 4


def test_a_fixture_from_other_parameters_is_refused(tmp_path):
    path = tmp_path / "f.json"
    path.write_text(json.dumps({"schema": reuse.FIXTURE_SCHEMA, "workload_config": small(seed=1), "turns": []}))
    with pytest.raises(reuse.ReuseError):
        reuse.load_fixture(path, small(seed=2))


FAKE_BC_SERVE = """#!{python}
import json, pathlib, sys, time
args = sys.argv[1:]
run = pathlib.Path(args[args.index("--run-dir") + 1])
log = pathlib.Path({log!r})
log.open("a").write(args[0] + "\\n")
mode = {mode!r}
if args[0] == "serve":
    if mode == "fail-start":
        sys.exit(4)
    run.mkdir(parents=True)
    server = {{"server": {{"port": {port}}}}}
    (run / "manifest.json").write_text(json.dumps({{"spec": {{"processes": {{"engine": server}}}}}}))
    (run / "session.json").write_text(json.dumps({{"port": {port}, "manifest": str(run / "manifest.json")}}))
    while not (run / "stop").exists():
        time.sleep(0.02)
elif args[0] == "status":
    print(json.dumps({{"state": "running" if (run / "session.json").exists() else "starting"}}))
elif args[0] == "stop":
    if run.exists():
        (run / "stop").write_text("")
    sys.exit(0 if run.exists() else 1)
"""


def build(tmp_path: Path, port: int, mode: str = "ok") -> Path:
    root = tmp_path / "build"
    (root / "bin").mkdir(parents=True)
    (root / "bin" / "radiance").write_text("engine")
    script = root / "radiance_home" / "bin" / "bc-serve"
    script.parent.mkdir(parents=True)
    script.write_text(FAKE_BC_SERVE.format(python=sys.executable, log=str(tmp_path / "calls"), mode=mode, port=port))
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    (tmp_path / "arm.yaml").write_text("server: {}\n")
    return root


def arm(tmp_path: Path, root: Path) -> served_run.Arm:
    return served_run.Arm(build=root, config="c", native_config=tmp_path / "arm.yaml", configs=tmp_path,
                          model_root=tmp_path, work_root=tmp_path)


def calls(tmp_path: Path) -> list[str]:
    return [c for c in (tmp_path / "calls").read_text().split() if c != "status"]


def test_the_server_is_stopped_with_bc_serve_stop_also_when_the_work_fails(tmp_path):
    root = build(tmp_path, 1234)
    with pytest.raises(RuntimeError, match="boom"):
        with served_run.served(arm(tmp_path, root), tmp_path / "run", start_timeout_s=20, poll_s=0.02) as (url, m):
            assert url == "http://127.0.0.1:1234" and m == tmp_path / "run/server/manifest.json"
            raise RuntimeError("boom")
    assert calls(tmp_path) == ["serve", "stop"]


def test_a_server_that_exits_while_starting_is_reported_and_still_stopped(tmp_path):
    root = build(tmp_path, 1234, mode="fail-start")
    with pytest.raises(served_run.ServeError, match="exited 4"):
        with served_run.served(arm(tmp_path, root), tmp_path / "run", start_timeout_s=20, poll_s=0.02):
            pytest.fail("never ran")
    assert calls(tmp_path) == ["serve", "stop"]


def test_without_the_lease_the_command_runs_again_under_it_and_never_loops(monkeypatch):
    ran = []
    monkeypatch.delenv(served_run.REEXEC_ENV, raising=False)
    monkeypatch.setattr(served_run.lease, "held_by_this_process", lambda _: False)
    monkeypatch.setattr(served_run.subprocess, "call", lambda cmd, env: ran.append((cmd, env)) or 7)
    assert served_run.run_under_lease("gpu", "30m", "why", True, ["workload", "measure", "x"]) == 7
    command, env = ran[0]
    assert command[:8] == ["agent-lease", "acquire", "gpu", "--ttl", "30m", "--purpose", "why", "--wait"]
    assert command[-5:] == ["-m", "bigcherry", "workload", "measure", "x"] and env[served_run.REEXEC_ENV] == "1"
    monkeypatch.setenv(served_run.REEXEC_ENV, "1")
    with pytest.raises(served_run.ServeError):
        served_run.run_under_lease("gpu", "30m", "why", False, [])
    monkeypatch.setattr(served_run.lease, "held_by_this_process", lambda _: True)
    assert served_run.run_under_lease("gpu", "30m", "why", False, []) is None


def test_measure_is_one_command_and_no_record_publishes_nothing(servers, tmp_path, monkeypatch):
    cfg = small()
    reference = servers()
    fixture = tmp_path / "fixture.json"
    fixture.write_text(json.dumps(reuse.make_fixture(reference.url, cfg, TEXT)))
    fake = servers()
    root = build(tmp_path, fake.server.server_address[1])
    monkeypatch.setattr(workloads, "catalog", lambda: {"reuse-small": cfg})
    monkeypatch.setattr(served_run.lease, "held_by_this_process", lambda _: True)
    monkeypatch.setattr(workloads.host_facts, "power_state", lambda: {})
    command = ["workload", "measure", "reuse-small", "--build", str(root), "--config", "c", "--native-config",
               str(tmp_path / "arm.yaml"), "--model-root", str(tmp_path), "--fixture", str(fixture),
               "--work-root", str(tmp_path / "work"), "--runs-root", str(tmp_path / "runs")]
    assert main(command + ["--no-record"]) == 0
    assert calls(tmp_path) == ["serve", "stop"]
    [run] = (tmp_path / "runs").iterdir()
    row = json.loads((run / "result.json").read_text())
    assert row["metrics"]["prefill_cached_tokens"]["median"] > 0 and not (run / "record.sha256").exists()
    # recorded is the default, and then a server without a verifiable manifest is refused (and still stopped)
    (tmp_path / "calls").unlink()
    assert main(command) == 2
    assert calls(tmp_path) == ["serve", "stop"]
    # a reuse workload without its fixture is refused before a lease or a server
    (tmp_path / "calls").unlink()
    without = [a for a in command if a not in ("--fixture", str(fixture))]
    assert main(without) == 2 and not (tmp_path / "calls").exists()


def test_measure_reads_the_owner_receipt_from_its_own_session(servers, tmp_path, monkeypatch):
    """A reused stored plan's manifest lives in bc-serve's store; the receipt is in the session bc-serve ran."""
    cfg = small()
    fixture = tmp_path / "fixture.json"
    fixture.write_text(json.dumps(reuse.make_fixture(servers().url, cfg, TEXT)))
    root = build(tmp_path, servers().server.server_address[1])
    store = tmp_path / "store"
    store.mkdir()
    (store / "manifest.json").write_text("{}")
    asked = []

    def receipt(folder):
        asked.append(Path(folder))
        raise ValueError("checked")

    monkeypatch.setattr(workloads, "catalog", lambda: {"reuse-small": cfg})
    monkeypatch.setattr(served_run.lease, "held_by_this_process", lambda _: True)
    monkeypatch.setattr(workloads, "live_info", lambda *a: {"manifest": str(store / "manifest.json")})
    monkeypatch.setattr(workloads.host_facts, "read_owner_start", receipt)
    command = ["workload", "measure", "reuse-small", "--build", str(root), "--config", "c", "--native-config",
               str(tmp_path / "arm.yaml"), "--model-root", str(tmp_path), "--fixture", str(fixture),
               "--work-root", str(tmp_path / "work"), "--runs-root", str(tmp_path / "runs")]
    assert main(command) == 2
    [run] = (tmp_path / "runs").iterdir()
    assert asked == [run / served_run.RUN_SUBDIR]


def test_a_record_binds_a_manifest_kept_apart_from_its_owner_session(servers, tmp_path):
    """bc-serve's reused stored plan: the manifest is in its store, the session that started the server elsewhere."""
    cfg = small(pressure=True)
    fixture = reuse.make_fixture(servers().url, cfg, TEXT)
    extra = {"fixture": tmp_path / "fixture.json"}
    extra["fixture"].write_text(json.dumps(fixture))
    metrics, details = workloads.execute("reuse-pressure", servers().url, tmp_path, cfg, extra=extra)
    from .test_mrc06_producers import _manifest

    owner = tmp_path / "run" / "server"
    owner.mkdir(parents=True)
    path, _, _ = _manifest(owner)
    store = tmp_path / "store"
    store.mkdir()
    kept = store / "manifest.json"
    kept.write_bytes(path.read_bytes())
    path.unlink()
    session = json.loads((owner / "session.json").read_text())
    (owner / "session.json").write_text(json.dumps({**session, "manifest": str(kept)}))
    details["workload_config"] = cfg
    row = workloads.make_row("reuse-pressure", cfg, metrics, details, workloads.manifest_info(kept),
                             run_folder=str(tmp_path / "run"), stamp="2026-11-19T12:00:00+00:00", power={})
    start = host_facts.read_owner_start(owner)
    with pytest.raises(workloads.WorkloadError):
        workloads.publish_record(row, work_root=tmp_path, host_snapshot=start, extra_inputs=extra["inputs"])
    digest = workloads.publish_record(row, work_root=tmp_path, host_snapshot=start, extra_inputs=extra["inputs"],
                                      invalid=extra["invalid"], session_dir=owner)
    assert run_records.RunRecordStore(tmp_path).get_record(digest)["validity"]["state"] == "invalid"


def test_step_percentiles_come_from_the_histograms_difference():
    def snap(decode):
        return {"stats": {"step_time_histogram": {"ratio": 1.01, "min_ns": 1000, "decode": decode, "mixed": [],
                                                  "prefill": []}}}
    before = snap([[100, 5]])
    after = snap([[100, 5], [1003, 90], [1010, 9], [1100, 1]])
    got = reuse.step_percentiles(before, after, "decode")
    middle = lambda b: round(1000 * 1.01 ** (b - 0.5) / 1e6, 4)
    assert got == {"steps": 100, "p50_ms": middle(1003), "p95_ms": middle(1010), "p99_ms": middle(1010)}
    assert reuse.step_percentiles(before, after, "mixed") == {"steps": 0}
    assert reuse.step_percentiles({"stats": {}}, after, "decode") is None


def test_phase_facts_give_flush_times_and_the_entries_issued_by_step_kind():
    def snap(flush, issued):
        moved = {"copy_bytes": 0, "restored_tokens": 0}
        if issued is not None:
            moved["issued_entries"] = issued
        return {"stats": {"step_time_histogram": {"ratio": 1.01, "min_ns": 1000, "flush": flush}},
                "sessions": {"moved": moved, "stall": {"flushes": len(flush), "flush_ms": 0}}}
    got = reuse.phase_facts(snap([], {"prefill": 4, "decode": 1}), snap([[800, 2]], {"prefill": 9, "decode": 1}))
    assert got["steps"]["flush"]["steps"] == 2
    assert got["issued_entries"] == {"prefill": 5, "decode": 0}
    assert "issued_entries" not in reuse.phase_facts(snap([], None), snap([], None))


def test_phase_facts_give_publication_times_by_position_only_where_the_engine_reports_them():
    def snap(bands):
        return {"stats": {"step_time_histogram": {"ratio": 1.01, "min_ns": 1000, **bands}}, "sessions": {}}
    got = reuse.phase_facts(snap({"publish_to_8k": []}), snap({"publish_to_8k": [[400, 3]], "publish_to_32k": []}))
    assert got["steps"]["publish_to_8k"]["steps"] == 3
    assert got["steps"]["publish_to_32k"] == {"steps": 0}
    assert "publish_over_128k" not in got["steps"]
    assert not any(k.startswith("publish") for k in reuse.phase_facts(snap({}), snap({}))["steps"])


def test_a_run_reports_step_percentiles_and_phase_costs(servers):
    cfg = small()
    fixture = reuse.make_fixture(servers().url, cfg, TEXT)
    metrics, details, _, _ = reuse.run(servers().url, cfg, fixture)
    assert metrics["decode_step_p50_ms"]["median"] == round(1000 * 1.01 ** 1002.5 / 1e6, 3)
    assert metrics["decode_step_p50_ms"]["samples"] == sum(t["phase"] == "return" for t in fixture["turns"])
    assert "decode_mixed_step_p50_ms" not in metrics
    assert set(details["phases"]) == {"prime", "return"}
    assert details["phases"]["return"]["steps"]["decode"]["steps"] == metrics["decode_step_p50_ms"]["samples"]


def test_tier_overlap_histogram_phase_bins_are_mutually_exclusive_and_slow_tail_is_retained():
    keys = ("decode", "mixed", "prefill", "flush", "decode_copy", "decode_restore",
            "decode_both", "decode_issued")
    def sample(n):
        bins = {k: [] for k in keys}
        if n:
            bins.update({"decode": [[1010, 96], [1080, 2], [1110, 2]],
                         "decode_copy": [[1080, 2]],
                         "decode_restore": [[1110, 1]],
                         "decode_both": [[1110, 1]],
                         "decode_issued": [[1080, 1]]})
        return {"stats": {
            "step_time_histogram": {"ratio": 1.01, "min_ns": 1000, **bins},
            "restore_landed_hist": {"ratio": 1.01, "min_ns": 1000,
                                    "restore_landed": [[1030, n]] if n else []},
            "occupancy": {"host_bytes": 20*n, "host_cap_bytes": 200},
            "linear": {"evictions": {"store_full": 3*n}}},
            "sessions": {"moved": {"copy_bytes": 50*n, "restored_tokens": 5*n,
                                   "host_drops": n, "held_back": 2*n,
                                   "paced": 4*n, "copy_ms_max_window": 6.1*n},
                         "stall": {"flushes": n, "flush_ms": 0.3*n}}}
    before, after = sample(0), sample(1)
    phase = reuse.phase_facts(before, after)
    assert phase["step_bins"]["decode"] == [[1010, 96], [1080, 2], [1110, 2]]
    overlap = phase["decode_overlap"]
    assert overlap["none"]["steps"] == 96
    assert overlap["copy"]["bins"] == [[1080, 2]]
    assert overlap["restore"]["bins"] == [[1110, 1]]
    assert overlap["both"]["bins"] == [[1110, 1]]
    assert phase["step_bins"]["decode_issued"] == [[1080, 1]]
    assert overlap["none"]["over_ms"]["40"] == 0
    assert overlap["copy"]["over_ms"]["40"] == 2
    assert overlap["both"]["over_ms"]["45"] == 1
    assert overlap["copy"]["p99_ms"] > overlap["none"]["p99_ms"]
    assert phase["occupancy"]["host_bytes"] == {"before": 0, "after": 20}
    assert phase["occupancy"]["host_cap_bytes"] == {"before": 200, "after": 200}
    assert phase["host_drops"]["delta"] == 1
    assert phase["held_back"]["delta"] == 2
    assert phase["paced"]["delta"] == 4
    assert phase["store_full"]["delta"] == 3
    assert phase["copy_ms_max"] == 6.1
    assert phase["restore_landed"]["steps"] == 1
    assert phase["restore_landed"]["max_bin_ms"] > 0


def test_tier_overlap_invalid_bin_delta_and_mismatched_geometry_rejected():
    def snap(hist):
        return {"stats": {"step_time_histogram": hist}, "sessions": {}}
    a = {"ratio": 1.01, "min_ns": 1000, "decode": [[12, 5]]}
    b = {**a, "decode": [[12, 4]]}
    with pytest.raises(reuse.ReuseError, match="backwards"):
        reuse.histogram_bins(snap(a), snap(b), "decode")
    with pytest.raises(reuse.ReuseError, match="geometry"):
        reuse.histogram_bins(snap(a), snap({**a, "ratio": 1.02}), "decode")
    with pytest.raises(reuse.ReuseError, match="exceeds"):
        reuse.phase_facts(snap({**a, "decode": [], "decode_copy": [],
            "decode_restore": [], "decode_both": []}),
            snap({**a, "decode": [[12, 1]], "decode_copy": [[12, 2]],
            "decode_restore": [], "decode_both": []}))


def test_old_step_histogram_has_no_misleading_overlap_categories():
    def snap(d):
        return {"stats": {"step_time_histogram": {"ratio": 1.01, "min_ns": 1000,
                                                   "decode": d}}, "sessions": {}}
    facts = reuse.phase_facts(snap([]), snap([[1000, 5]]))
    assert facts["step_bins"]["decode"] == [[1000, 5]]
    assert "decode_overlap" not in facts
    assert "restore_landed" not in facts


# --- long conversations and a stated host tier (RSC30 reuse-pressure-72) ---

def long_cfg(**changed) -> dict:
    base = dict(pressure=True, pool_multiple=1.5, ram_fraction=0.7, prime_margin=1.1, send_margin=1.5, decode_share=0.25,
                return_sample=0, long_conversations=2, long_fraction=0.9, passes=1)
    return small(**{**base, **changed})


def test_long_conversations_spread_past_the_hot_ones_and_too_few_conversations_are_refused():
    cfg = {"long_conversations": 3, "hot": 2}
    picked = reuse.long_conversations(cfg, 11)
    assert picked == sorted(set(picked)) and min(picked) >= cfg["hot"] and max(picked) < 11
    assert reuse.long_conversations({"hot": 1}, 5) == []
    with pytest.raises(reuse.ReuseError):
        reuse.long_conversations({"long_conversations": 4, "hot": 2}, 5)


def test_a_long_conversation_has_its_own_first_prompt_and_always_comes_back():
    cfg = long_cfg(return_sample=2)
    derived = {"conversations": 6, "long_tokens": 300, "send_interval_s": 1.0, "prime_interval_s": 1.0}
    turns = reuse.plan(cfg, derived)
    long_ones = set(reuse.long_conversations(cfg, 6))
    firsts = {t["conv"]: t for t in turns if t["kind"] == "first"}
    for c, turn in firsts.items():
        own = [n for name, n in turn["parts"] if name == f"conv{c}"] if "parts" in turn else None
        if own is not None:
            assert own == [300 if c in long_ones else cfg["first_tokens"]]
    back = {t["conv"] for t in turns if t["kind"] in ("return", "hot-return")}
    assert long_ones <= back


def test_sizing_counts_long_conversations_and_a_stated_host_tier_replaces_the_rule():
    cfg = long_cfg()
    pool = 10000
    n = reuse.conversation_count(cfg, pool, 3000)
    own = cfg["first_tokens"] + cfg["reply_tokens"]
    working = cfg["shared_tokens"] + (n - 2) * own + 2 * (3000 + cfg["reply_tokens"])
    assert working >= cfg["pool_multiple"] * pool and working - own < cfg["pool_multiple"] * pool
    assert reuse.long_tokens(cfg, 1000) == 900 and reuse.long_tokens(small(), 1000) == 0
    turns = [{"phase": "prime", "prompt": [0] * 100}, {"phase": "return", "prompt": [0] * 100}]
    args = dict(pool=pool, conversations=n, prefill_tps=1000.0, reply_s=1.0, bytes_per_token=1000.0, turns=turns, long_first=3000)
    by_rule = reuse.derive(cfg, **args)
    assert by_rule["long_tokens"] == 3000 and by_rule["working_set_tokens"] == working and "host_kv_mib_by_rule" not in by_rule
    stated = reuse.derive({**cfg, "host_kv_mib": 123}, **args)
    assert stated["host_kv_mib"] == 123 and stated["host_kv_mib_by_rule"] == by_rule["host_kv_mib"]


def test_the_longest_session_comes_from_the_models_listing(monkeypatch):
    monkeypatch.setattr(reuse, "get_text", lambda url, path: json.dumps({"data": [{"id": "m", "max_model_len": 4096}]}))
    assert reuse.served_max_tokens("http://x") == 4096
    monkeypatch.setattr(reuse, "get_text", lambda url, path: json.dumps({"data": [{"id": "m"}]}))
    with pytest.raises(reuse.ReuseError):
        reuse.served_max_tokens("http://x")


def test_the_catalog_has_the_full_size_72_slot_workload():
    cfg = workloads.catalog()["reuse-pressure-72"]
    assert cfg["kind"] == "reuse" and cfg["pressure"] and cfg["long_conversations"] == 3 and cfg["host_kv_mib"] == 61440
