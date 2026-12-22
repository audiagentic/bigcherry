"""MRC08: the portable summary of `stream-bench --record --export-dir`, against the in-process fake server (no GPU)."""

from __future__ import annotations

import json
import platform
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bigcherry.bench import stream_bench as sb  # noqa: E402
from bigcherry.bench import workloads  # noqa: E402
from test_stream_bench import _Handler, _reset  # noqa: E402

RUN_ID = "stream-bench-" + "a" * 32
HOST_PATH = "/sentinel-host/builds/manifest.json"
MACHINE = "sentinel-machine-01"
BUILD_ID = "d" * 32


@pytest.fixture
def server():
    _reset()
    fake = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=fake.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{fake.server_address[1]}"
    fake.shutdown()
    fake.server_close()


def _config(**changes):
    config = {"streams": [1], "prompt_tokens_target": 8, "prompt_words": 8, "max_tokens": 4, "reps": 1,
              "temperature": 0.0, "seed": 1, "shared_prefix": False, "max_context_tokens": 4096,
              "kv_cache_dtype": "i8", "url": "http://" + MACHINE + ":8080", "model": HOST_PATH}
    config.update(changes)
    return config


def _report(ok=True):
    stream = {"prompt_tokens": 8, "tokens": 4, "ttft_ms": 1.0, "ok": ok, "error": HOST_PATH, "text": "raw words"}
    return {"ok": ok, "summary": {}, "rounds": [{"streams": 1, "rep": 0, "ok": ok, "per_stream": [stream]}]}


def _export(directory, config=None, report=None, build_id=BUILD_ID, identity=None):
    sb._export_summary(directory, RUN_ID, config or _config(), report or _report(), build_id,
                       "2026-01-01T00:00:00Z", identity)
    return (directory / f"{RUN_ID}.json").read_text()


@pytest.mark.parametrize("dtype", ["i8", "bf16_i8", "i6r", "i4r"])
def test_every_manifest_dtype_is_exported(tmp_path, dtype):
    assert json.loads(_export(tmp_path, _config(kv_cache_dtype=dtype)))["settings"]["kv_cache_dtype"] == dtype


@pytest.mark.parametrize("changes, kwargs", [
    ({"kv_cache_dtype": HOST_PATH}, {}),
    ({"kv_cache_dtype": "I8"}, {}),
    ({"kv_cache_dtype": ""}, {}),
    ({"kv_cache_dtype": "x" * 17}, {}),
    ({"kv_cache_dtype": 8}, {}),
    ({"max_context_tokens": HOST_PATH}, {}),
    ({}, {"build_id": MACHINE}),
    ({}, {"identity": {"binary_hash": HOST_PATH}}),
])
def test_a_malformed_value_is_refused_not_dropped(tmp_path, changes, kwargs):
    with pytest.raises(sb.StreamBenchError, match="not exporting"):
        _export(tmp_path, _config(**changes), **kwargs)
    assert not list(tmp_path.iterdir())


def test_absent_identity_is_null(tmp_path):
    out = json.loads(_export(tmp_path, build_id=None, identity={"source_commit": None}))
    assert out["build_id"] is None and out["identity"] == {"source_commit": None}


def test_no_text_path_url_or_machine_name(tmp_path):
    for ok in (True, False):
        text = _export(tmp_path / str(ok), report=_report(ok))
        for secret in (HOST_PATH, MACHINE, "raw words", "http://"):
            assert secret not in text


def test_repeat_and_concurrent_export_write_one_file_beside_others(tmp_path):
    (tmp_path / "uncommitted.txt").write_text("unrelated")
    with ThreadPoolExecutor(8) as pool:
        texts = set(pool.map(lambda _: _export(tmp_path), range(16)))
    assert len(texts) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"{RUN_ID}.json", "uncommitted.txt"]
    assert (tmp_path / "uncommitted.txt").read_text() == "unrelated"
    with pytest.raises(sb.StreamBenchError, match="already exists"):
        _export(tmp_path, _config(seed=2))


def _target(dtype):
    info = {"manifest": HOST_PATH, "build_path": HOST_PATH, "build_id": BUILD_ID, "host": MACHINE}
    manifest = json.dumps({"spec": {
        "intent": {"service": {"max_context_tokens": 4096}},
        "processes": {"engine": {"execution": {"kv_cache_dtype": dtype}}},
    }}).encode()
    meta = {"binary_hash": "e" * 64, "path": HOST_PATH}
    return info, manifest, {"hostname": MACHINE}, 1, "start", meta, None


def _run_cli(monkeypatch, url, export, targets):
    published = []
    targets = iter(targets)
    monkeypatch.setattr(sb, "_record_target", lambda args: next(targets))
    monkeypatch.setattr(workloads, "publish_record", lambda row, **kwargs: published.append(row) or "digest")
    args = sb.build_parser().parse_args([
        "--url", url, "--streams", "1", "--prompt-tokens", "8", "--max-tokens", "4", "--reps", "1",
        "--no-calibrate", "--record", "--export-dir", str(export)])
    return sb.run_from_namespace(args), published


@pytest.mark.parametrize("dtype", ["i8", "bf16_i8"])
def test_export_dir_from_the_command_line(server, monkeypatch, tmp_path, capsys, dtype):
    rc, published = _run_cli(monkeypatch, server, tmp_path, [_target(dtype)] * 2)
    assert rc == 0, capsys.readouterr().err
    [path] = tmp_path.iterdir()
    text = path.read_text()
    assert json.loads(text)["settings"]["kv_cache_dtype"] == dtype
    assert _Handler.seen_prompts
    for secret in [HOST_PATH, MACHINE, server, *map(str, _Handler.seen_prompts)]:
        assert secret not in text
    if platform.node():
        assert platform.node() not in text
    # the local record keeps the full details
    assert published[0]["details"]["workload_config"]["url"] == server
    assert published[0]["details"]["benchmark"]["rounds"]


def test_export_dir_reports_a_refused_value(server, monkeypatch, tmp_path, capsys):
    rc, published = _run_cli(monkeypatch, server, tmp_path, [_target(HOST_PATH)] * 2)
    assert rc == 2 and "not exporting: kv_cache_dtype" in capsys.readouterr().err
    assert published and not list(tmp_path.iterdir())


def test_a_changed_serving_session_exports_nothing(server, monkeypatch, tmp_path):
    rc, published = _run_cli(monkeypatch, server, tmp_path, [_target("i8"), _target("bf16_i8")])
    assert rc == 2 and not published and not list(tmp_path.iterdir())
