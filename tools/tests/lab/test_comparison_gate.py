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


def test_level_builds_with_an_outlier_pass():
    calls, log = trial([1, 2, 3], 4, [3, 4, 3, 3])
    assert calls == [OLD, NEW, NEW, OLD]
    assert not log["confirmed"] and len(log["pairs"]) == 1


@pytest.mark.parametrize("third,loss", [((2, 4), True), ((4, 4), False), ((2, 2), False)])
def test_a_loss_stands_only_through_a_third_pair(third, loss):
    calls, log = trial([1, 2, 3], 4, [2, 4, 4, 2, *third])
    assert calls == [OLD, NEW, NEW, OLD, OLD, NEW]
    assert bool(log["confirmed"]) == loss


def judged(check, now, history, answers=()):
    calls, answers = [], iter(answers)

    def run(root):
        calls.append(root)
        return next(answers)

    log = gate.judge(check, False, history, now, run, OLD, NEW, lambda _: OLD)
    return calls, log


def test_one_stored_record_of_the_old_build_starts_nothing():
    for name in ("old", "2130.9.0"):
        rows = [{"build": name, "values": sample(100)}]
        log = gate.judge("long-prompt", False, rows, sample(100.9), None, OLD, NEW, None, names={"2130.9.0"})
        assert not log["pairs"] and "old" not in log
    calls, log = judged("long-prompt", sample(102), [{"build": "other", "values": sample(100)}],
                        map(sample, [100, 100, 100, 100, 100]))
    assert calls[0] == OLD and log["pairs"]


@pytest.mark.parametrize("mean,p99,top1,lost", [
    (1.09, 11.9, 96.8, []), (1.11, 10.0, 97.0, ["mean"]), (1.0, 12.1, 97.0, ["p99"]), (1.0, 10.0, 96.6, ["top1"])])
def test_quality_is_compared_with_the_old_score_and_has_no_pairs(mean, p99, top1, lost):
    old = {"mean": 1.0, "p99": 10.0, "top1": 97.0}
    new = {"mean": mean, "p99": p99, "top1": top1}
    calls, log = judged("quality", new, [], [old])
    assert calls == [OLD] and log["confirmed"] == lost
    calls, log = judged("quality", new, [{"build": "old", "values": old}])
    assert calls == [] and log["confirmed"] == lost


def test_switch_times_never_start_the_old_build():
    calls, log = judged("switch", {"stop_s": 99.0, "reload_s": 99.0}, [])
    assert calls == [] and not log["confirmed"]


def test_window_drafting_and_drift():
    assert data.outside(sample(4), list(map(sample, [8, 2, 1, 3, 2, 1])), [("cold_first_s",)])
    group = [("x_tps", "x_tok_step")]
    history = [{"x_tps": 10, "x_tok_step": 5}]
    assert not data.outside({"x_tps": 9, "x_tok_step": 5}, history, group)
    assert data.outside({"x_tps": 9, "x_tok_step": 4}, history, group)
    calls, log = trial([1, 1, 1, 3, 3], 3, [1, 3, 3, 1, 1, 3])
    assert calls == [Path("first"), NEW, NEW, Path("first"), Path("first"), NEW]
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
    args = SimpleNamespace(out=tmp_path, old=OLD, accept={})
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
    # A second shared check, to see which readings the old build is measured for.
    monkeypatch.setattr(gate, "SHARED", ["long-prompt", "long-context"])
    args = SimpleNamespace(out=tmp_path, old=OLD, new=NEW, accept={})
    # long-context has no record, so the old build is measured for it and that reading is stored.
    jobs = [(NAME, {"long-prompt": ({"key": "long-prompt"}, [{"values": sample(2), "build": str(i)} for i in range(3)]),
                    "long-context": ({"key": "long-context"}, [])}, None)]
    store = tmp_path / "rows"
    assert gate.execute(args, jobs, {"old": "a", "new": "b"}, [], store) == 1
    assert calls[0] == (NEW, ["long-prompt", "long-context"])
    assert calls[1] == (OLD, ["long-context"])
    assert calls[2:] == [(build, ["long-prompt"]) for build in (OLD, NEW, NEW, OLD, OLD, NEW)]
    # A failed comparison stores no baseline for the new build; the old build's readings stay records.
    assert {(r["build"], r["passed"]) for r in data.records(store)} == {("a", True), ("b", False)}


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


def test_selected_checks_then_the_rest_and_a_later_acceptance(tmp_path, monkeypatch, capsys):
    calls = []

    def measure(args, root, name, checks, ref):
        calls.append(checks)
        return {"long-prompt": sample(1), "switch": {"stop_s": 1.0, "reload_s": 1.0}}

    monkeypatch.setattr(gate.live, "measure", measure)
    args = SimpleNamespace(out=tmp_path, old=OLD, new=NEW, accept={}, checks={"switch"})
    rows = [{"values": sample(1), "build": str(i)} for i in range(3)]
    jobs = [(NAME, {"long-prompt": ({"key": "p"}, rows), "switch": ({"key": "s"}, []),
                    "quality": ({"key": "q"}, [])}, None)]
    store, ids = tmp_path / "rows", {"old": "a", "new": "b"}
    assert gate.execute(args, jobs, ids, [], store) == 2
    assert calls == [["switch"]] and not store.exists()
    assert "INCOMPLETE: not run yet: " + NAME + "/long-prompt" in capsys.readouterr().out
    args.checks = None
    assert gate.execute(args, jobs, ids, [], store) == 1  # quality has no reference
    assert calls[1:] == [["long-prompt"]]
    args.accept = {NAME + "/quality": "RUM79"}
    assert gate.execute(args, jobs, ids, [], store) == 0
    assert len(calls) == 2 and store.exists()
