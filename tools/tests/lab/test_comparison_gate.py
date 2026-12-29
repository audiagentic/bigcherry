"""Card-free release comparisons, including the held-out 2130.9.0 Gate E run."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lab/radiance"))
import comparison_gate as gate
import comparison_records as data

OLD, NEW = Path("old"), Path("new")
NAME = "flashnext-4gpu"


def test_held_out_gate_e():
    rows = data.records()
    questions = []
    total = 0
    for row in rows:
        if row["build"] != "2130.9.0" or row["check"] != "speed":
            continue
        name = row["layout"]
        prior = gate.series(rows[:rows.index(row)], name, row["key"], row["build"])
        assert len(prior) >= 3
        tests = list(data.groups("speed", gate.S["layout"][name].get("drafting")))
        total += sum(map(len, tests))
        values = [r["values"] for r in prior]
        assert not data.drift(values + [row["values"]], tests)
        questions.extend((name, metric) for metric in data.outside(row["values"], values, tests))
    assert total == 33
    assert questions == [(NAME, "easy1_ms_step")]


def sample(value):
    return {"cold_first_s": value}


def trial(history, now, values):
    calls = []
    answers = iter(values)

    def run(root):
        calls.append(root)
        return sample(next(answers))

    rows = [{"build": str(i), "values": sample(x)} for i, x in enumerate(history)]
    log = gate.judge("long-prompt", False, rows, sample(now), run, OLD, NEW, lambda _: Path("first"))
    return calls, log


def test_inside():
    assert trial([1, 3, 2], 3, [])[0] == []


@pytest.mark.parametrize("last,loss", [(2, True), (3, False)])
def test_pairs(last, loss):
    calls, log = trial([1, 2, 3], 4, [1, 2, 3, last])
    assert calls == [OLD, NEW, NEW, OLD]
    assert bool(log["confirmed"]) == loss
    assert len(log["pairs"]) == 1


def test_window_drafting_and_drift():
    assert data.outside(sample(4), list(map(sample, [8, 2, 1, 3, 2, 1])), [("cold_first_s",)])
    group = [("x_tps", "x_tok_step")]
    history = [{"x_tps": 10, "x_tok_step": 5}]
    assert not data.outside({"x_tps": 9, "x_tok_step": 5}, history, group)
    assert data.outside({"x_tps": 9, "x_tok_step": 4}, history, group)
    calls, log = trial([1, 1, 1, 3, 3], 3, [1, 3, 3, 1])
    assert calls == [Path("first"), NEW, NEW, Path("first")]
    assert log["drift"] == ["cold_first_s"]


def test_layout_equivalence_and_platform(monkeypatch):
    def key(port=100, model="test", heat=b"foo", power="stock"):
        raw = f"""server: {{port: {port}}}
models: {{{model}: {{model: path}}}}
x-bigcherry: {{handoff: {{heat: path}}, description: {model}}} # {model}"""
        layout = data.layout_key(raw, lambda _: heat)
        return data.identity(layout, "model", {"power": power}, "speed")["key"]
    first = key()
    assert first == key(200, "different")
    assert first != key(heat=b"changed")
    assert first != key(power="other")
    monkeypatch.setitem(gate.S, "cache_format", 99)
    assert key() != first
    with pytest.raises(KeyError):
        data.load_version(b"unrecognised workload")
    assert not gate.series([{"passed": False}], NAME, first, "new")


def test_advisory_flag():
    root = gate.live.ROOT
    raw = (root / "production" / f"{NAME}.yaml").read_bytes()
    settings = data.layout_key(raw, lambda h: (root / "heat" / Path(h).name).read_bytes())
    rows = [{"passed": True, "layout": NAME, "settings": settings, "load": 1, "source": "Gate E",
             "build": "1", "check": "speed", "values": {
                 "easy1_ms_step": 10, "real1_ms_step": 10, "easy8_tps": 100, "real8_tps": 100}}]
    line = (f"2 | PASS (decode 2; load {NAME}: easy1_tps=2 easy1_ms_step=11.01 real1_ms_step=11 "
            "easy8_tps=90 real8_tps=89)")
    assert list(data.flags(line, root, rows)) == [
        f"CHECK SPEED: {NAME} easy1_ms_step 10 -> 11.01", f"CHECK SPEED: {NAME} real8_tps 100 -> 89.0"]
    assert "PASS" in line


def test_device_reach(monkeypatch):
    assert gate.choose(NAME, set(), {}, "")[0] == []
    assert "quality" in gate.choose(NAME, set(), {"libr4d": {"gfx1201"}}, "")[0]
    assert gate.choose(NAME, set(), {"libr4d": {"gfx9999"}}, "")[0] == []
    assert gate.choose(NAME, {"bin/radiance"}, {}, "")[0] == gate.SHARED
    monkeypatch.setattr(gate, "read_layout", lambda *_: (_ for _ in ()).throw(ValueError()))
    assert "quality" in gate.choose(NAME, set(), {}, "")[0]


def test_resume_and_sparse_history(tmp_path, monkeypatch):
    args = SimpleNamespace(out=tmp_path, accept={})
    store = tmp_path / "rows"
    calls = []

    def measure(args, root, name, checks, ref):
        calls.append((root, name, checks))
        if len(calls) == 3:
            raise KeyboardInterrupt
        return {"long-prompt": sample(3)}

    monkeypatch.setattr(gate.live, "measure", measure)
    jobs = [(n, {"long-prompt": ({"key": n}, [])}, None) for n in (NAME, "qwen27b-tp3-long-q8")]
    args.old, args.new = OLD, NEW
    ids = {"old": "one", "new": "two"}
    with pytest.raises(KeyboardInterrupt):
        gate.execute(args, jobs, ids, [], store)
    assert not store.exists()
    assert gate.execute(args, jobs, ids, [], store) == 0
    assert [name for _, name, _ in calls] == [NAME] * 2 + ["qwen27b-tp3-long-q8"] * 3
    assert len(data.records(store)) == 4


def test_missing_reference(tmp_path):
    store = tmp_path / "rows"
    args = SimpleNamespace(out=tmp_path, accept={})
    jobs = [(NAME, {"quality": ({"key": NAME}, [])}, None)]
    assert gate.execute(args, jobs, {}, [], store) == 1
    assert not data.records(store)
    args.accept[NAME + "/quality"] = "RUM80"
    assert gate.execute(args, jobs, {}, [], store) == 0
    assert "accepted RUM80" in (tmp_path / "comparison.md").read_text()


def test_gate_e_stage_and_retry(tmp_path):
    model, = gate.live.config(NAME)["models"].values()
    weights = tmp_path / model["model"]
    weights.parent.mkdir(parents=True)
    weights.write_text("original")
    row = next(r for r in data.records() if r["layout"] == NAME and r["check"] == "speed")
    line = "1.2.3 | PASS (sample; load " + NAME + ": " + " ".join(
        f"{k}={x}" for k, x in row["values"].items())
    staged = list(data.stage(line, gate.live.ROOT, tmp_path, {}))
    assert len(staged) == 1
    failed = list(data.stage(line.replace("PASS", "FAIL"), gate.live.ROOT, tmp_path, {}))
    assert not failed[0]["passed"]
    data.save(tmp_path / "comparison-test.jsonl", data.combined(failed, staged))
    rows = list(data.import_rows(data.pending(tmp_path), {data.model_stamp(weights): "sha"}))
    assert rows[0]["passed"] and "stamp" not in rows[0]
    weights.write_text("updated")
    assert not list(data.import_rows(staged, {data.model_stamp(weights): "sha"}))


def test_isolated_confirmation_and_failure(tmp_path, monkeypatch):
    calls = []

    def measure(args, root, name, checks, ref):
        calls.append((root, checks))
        return {"long-prompt": sample(4 if root == NEW else 1), "long-context": {"context_ms_step": 1}}

    monkeypatch.setattr(gate.live, "measure", measure)
    args = SimpleNamespace(out=tmp_path, old=OLD, new=NEW, accept={})
    jobs = [(NAME, {c: ({"key": c}, [{"values": values, "build": str(i)} for i in range(3)])
                    for c, values in [("long-prompt", sample(2)), ("long-context", {"context_ms_step": 1})]}, None)]
    store = tmp_path / "rows"
    assert gate.execute(args, jobs, {"old": "a", "new": "b"}, [], store) == 1
    assert calls[0] == (NEW, ["long-prompt", "long-context"])
    assert calls[1:] == [(build, ["long-prompt"]) for build in (OLD, NEW, NEW, OLD)]
    assert all(not r["passed"] for r in data.records(store))


def test_offline_plan(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gate.layout_check, "check", lambda *_: ([], []))
    monkeypatch.setattr(data, "platform", dict)
    for binary in ("bin/radiance", "radiance_home/bin/bc-serve"):
        path = tmp_path / binary
        path.parent.mkdir(parents=True)
        path.touch()
    for name in gate.S["layout"]:
        model, = gate.live.config(name)["models"].values()
        path = tmp_path / model["model"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    argv = [value for key in ("--old", "--new", "--out", "--model-root", "--work-root")
            for value in (key, str(tmp_path))]
    assert gate.main([*argv, "--dry-run", "--all"]) == 0
    text = capsys.readouterr().out
    assert "Estimated" in text and text.count("--all") == 5 and "NOT CHECKED" in text
    assert not (tmp_path / "comparison.json").exists()
