"""Exercise Gate E's separate RAM restore qualification without a GPU."""
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools/lab/radiance"), str(ROOT / "tools")]
import cache_restore as restore
import comparison_runs


def test_only_probe_is_capped(tmp_path):
    for base in comparison_runs.PRODUCTION.glob("*.yaml"):
        output = tmp_path / base.name
        restore.capped(base, output, 18000)
        doc = yaml.safe_load(output.read_bytes())
        model, = doc["models"].values()
        assert model["kv-cache-tokens"] == model["max-model-len"] == restore.CAP
        assert doc["x-bigcherry"]["memory"]["host-kv-mib"] == 4096
        assert doc["server"]["port"] == 18000
        assert doc["x-bigcherry"]["power"]["profile"] == "stock"
        assert base.read_bytes() != output.read_bytes()


@pytest.mark.parametrize("failure", ["", "wrong", "vram", "miss", "wait", "fault", "cap", "method"])
def test_identical_return_needs_ram(monkeypatch, failure):
    prompts = []

    def read(url, path):
        if path == "/v1/models":
            return {"data": [{"id": "fixture"}]}
        assert path == "/sessions?fresh=1"
        return {"tiers": {"host": True}, "cache_method": "copy-all" if failure == "method" else "overlap",
                "pool": {"tokens_total": 500000 if failure == "cap" else restore.CAP},
                "reclaim_waits": int(failure == "wait"),
                "moved": {"failures": int(failure == "fault"),
                          "restored_tokens": 7 if failure == "vram" else len(prompts) * 4096}}

    def chat(url, model, prompt, tokens, timeout):
        returning = prompt in prompts
        prompts.append(prompt)
        word = "juniper" if "File 0." in prompt else "falcon"
        reused = 4096 if returning and failure != "miss" else 0
        return {"usage": {"prompt_tokens": 5000, "prompt_tokens_details": {"cached_tokens": reused}},
                "choices": [{"message": {"content": "bad" if failure == "wrong" else word}}]}, 1

    monkeypatch.setattr(restore, "read", read)
    monkeypatch.setattr(restore.needle_probe, "chat", chat)
    if failure:
        with pytest.raises(ValueError):
            restore.probe("url")
    else:
        restore.probe("url")
        assert len(prompts) == 6 and prompts[0] == prompts[-1]


def test_full_switch_checks_real_folder_pressure(tmp_path):
    folder = tmp_path / comparison_runs.served_run.RUN_SUBDIR
    folder.mkdir()
    for limit in ("none", "host-slots", "mailbox"):
        (folder / "session.json").write_text(json.dumps({"cache_save": f"saved kept=80 held=100 limit={limit}"}))
        if limit == "mailbox":
            assert comparison_runs.bounded_save(tmp_path)["kept"] == "80"
        else:
            with pytest.raises(ValueError):
                comparison_runs.bounded_save(tmp_path)


@pytest.mark.parametrize("full", [False, True])
def test_switch_returns_to_newest_three_at_the_same_url(tmp_path, monkeypatch, full):
    import contextlib
    from types import SimpleNamespace

    names = iter(("first", "other", "first"))
    calls = []
    starts = []

    def arm(args, build, layout, folder, cache):
        ram, disk = cache
        assert (disk is None) == full
        starts.append((layout, ram))

    def conversation(url, model, number, notes, word, *, returning, overlap):
        assert overlap == full
        calls.append((model, number, returning, word))
        return 1

    @contextlib.contextmanager
    def serve(*args, **kwargs):
        yield "same-url", None

    monkeypatch.setattr(comparison_runs.served_run, "served", serve)
    monkeypatch.setattr(comparison_runs, "arm", arm)
    monkeypatch.setattr(comparison_runs, "bounded_save", lambda _: {"bytes": 500})
    monkeypatch.setattr(comparison_runs, "served_model", lambda *_: next(names))
    monkeypatch.setattr(restore, "snapshot", lambda *_: {})
    monkeypatch.setattr(restore, "conversation", conversation)
    comparison_runs.switch(SimpleNamespace(full_switch=full), None, "source", tmp_path)
    away = comparison_runs.SETTINGS["switch_to"]
    assert [name for name, _ in starts] == ([away] if full else []) + ["source", away, "source"]
    assert len({ram for _, ram in starts}) == 1
    count = comparison_runs.SETTINGS["fill_conversations"] if full else 3
    first, middle, last = comparison_runs.SWITCH_WORDS
    assert calls == ([("first", i, False, first) for i in range(count)] +
                     [("other", 0, False, middle)] +
                     [("first", i, True, last) for i in range(count - 3, count)])
