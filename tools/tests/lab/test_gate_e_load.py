"""Card-free checks for the long prompt joining active decodes."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
import threading

import pytest

spec = importlib.util.spec_from_file_location(
    "gate_e_load", Path(__file__).resolve().parents[2] / "lab/radiance/gate_e_load.py")
load = importlib.util.module_from_spec(spec)
spec.loader.exec_module(load)


@pytest.mark.parametrize("slots,width", [(4, 3), (8, 4)])
def test_join_reserves_slot_and_reports_only_overlapping_gaps(slots, width):
    joined = threading.Event()
    ready = set()

    def one(text, tokens, chat=True, started=None):
        if started is None:
            joined.set()
            assert len(ready) == width
            return {"begin": 10, "first": 2}
        ready.add(text)
        started.set()
        assert joined.wait(2)
        return {"events": [1, 9, 11, 12.5, 19], "pause": 8, "elapsed": 20}

    with ThreadPoolExecutor(8) as pool:
        result = load.mixed_load(pool, one, slots)
    assert f"mixed_active={width}/{width}" in result
    assert "mixed_p95_ms=2000.00 mixed_worst_ms=2000.00" in result
    assert "mixed_pause_s=8.00" in result
    assert "mixed_done_s=20.00" in result


def test_empty_and_finished_streams_do_not_claim_overlap():
    def one(text, tokens, chat=True, started=None):
        if started is None:
            return {"begin": 10, "first": 1}
        return {"events": [] if text == load.REAL[0] else [1, 2], "pause": 1, "elapsed": 2}

    with ThreadPoolExecutor(8) as pool:
        result = load.mixed_load(pool, one, 4)
        assert load.mixed_load(pool, one, 1) == "mixed_active=0/0"
    assert "mixed_active=0/3" in result
    assert "mixed_p95_ms=na mixed_worst_ms=na" in result


def test_repeat_only_skips_timed_load(monkeypatch, capsys):
    import io
    import json

    prompts = []

    def reply(request, timeout):
        if isinstance(request, str):
            assert request.endswith("/v1/models")
            return io.BytesIO(b'{"data":[{"id":"test"}]}')
        body = json.loads(request.data)
        assert body["temperature"] == 0
        prompts.append(body["messages"][0]["content"])
        event = {"choices": [{"delta": {"content": "answer"}}],
                 "usage": {"completion_tokens": body["max_tokens"]}}
        return io.BytesIO(b"data: " + json.dumps(event).encode() + b"\n")

    monkeypatch.setattr(load.urllib.request, "urlopen", reply)
    assert load.main(12345, repeat_only=True) == 0
    assert prompts == [load.REAL[7], *load.REAL[:4], *load.REAL[:4]]
    assert capsys.readouterr().out.strip() == "repeat=4/4 window=fixed failed=0"
