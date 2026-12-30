"""Card-free release comparisons, including the held-out 2130.9.0 Gate E run."""
import json
import struct
import sys
import threading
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
        today = {"qwen4-tp2-xtx-iq8r": "qwen4-tp3-iq8r"}.get(name, name)   # history keeps the name it ran under
        tests = list(data.groups("speed", gate.S["layout"][today].get("drafting")))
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
    assert log["baseline"]["ppl"] == "-"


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
        return {"long-prompt": sample(4 if root == NEW else 1), "second": {"context_ms_step": 1}}

    monkeypatch.setattr(gate.live, "measure", measure)
    # A second shared check, to see which readings the old build is measured for.
    monkeypatch.setitem(gate.S["metrics"], "second", ["context_ms_step"])
    monkeypatch.setattr(gate, "SHARED", ["long-prompt", "second"])
    args = SimpleNamespace(out=tmp_path, old=OLD, new=NEW, accept={})
    # The second check has no record, so the old build is measured for it and that reading is stored.
    jobs = [(NAME, {"long-prompt": ({"key": "long-prompt"}, [{"values": sample(2), "build": str(i)} for i in range(3)]),
                    "second": ({"key": "second"}, [])}, None)]
    store = tmp_path / "rows"
    assert gate.execute(args, jobs, {"old": "a", "new": "b"}, [], store) == 1
    assert calls[0] == (NEW, ["long-prompt", "second"])
    assert calls[1] == (OLD, ["second"])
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
    assert calls[1:] == []  # timing waits for a passing or accepted quality result
    args.accept = {NAME + "/quality": "RUM79"}
    assert gate.execute(args, jobs, ids, [], store) == 0
    assert len(calls) == 2 and store.exists()


def test_reference_recorder_and_independent_reference():
    old = {"mean": 0, "p99": 0, "top1": 100, "other_mean": .00608, "other_p99": .04255, "other_top1": 95.87}
    new = {"mean": .00627, "p99": .04275, "top1": 96.28, "other_mean": .00658, "other_p99": .04987, "other_top1": 96.42}
    def losses(recorder, values):
        return gate.judge("quality", False, [{"build": "old", "values": old}], values, None,
                          OLD, NEW, None, recorded_by=recorder)["confirmed"]
    assert losses("old", new) == []
    assert losses("old", dict(new, other_mean=old["other_mean"] * 1.15)) == ["other_mean"]
    assert losses(None, new) == losses("different", new) == ["mean", "p99", "top1"]
    with pytest.raises(ValueError, match="other step"):
        losses("old", {"mean": 0})


def test_position_scores_and_truncated_rows(tmp_path):
    path = tmp_path / "score.json"
    scores = {"positions": 3, "ppl": {"candidate": 9}, "kld": {"mean": .01, "p99": .03}, "top1_agreement": .8}
    path.write_text(json.dumps({"all": scores}))
    rows = path.with_suffix(".json.rows")
    rows.write_bytes(b"".join(struct.pack("<ffff", 0, 0, nll, hit) for nll, hit in ((0, 1), (.05, 0), (1, 0))))
    values = gate.live.read_scores(path)
    assert (values["ppl"], values["sure_changed"], values["sure"]) == (9, 1, 2)
    rows.write_bytes(rows.read_bytes()[:-1])
    with pytest.raises(ValueError, match="incomplete"):
        gate.live.read_scores(path)


def test_quick_concurrency_and_followup(monkeypatch):
    calls = []
    barrier = threading.Barrier(8, timeout=5)

    def post(url, body, timeout):
        messages = body["messages"]
        word = messages[0]["content"].split()[4].rstrip(".")
        if word not in ("apricot", "cobalt"):
            barrier.wait()
        calls.append((word, len(messages)))
        return {"choices": [{"message": {"content": f"It is {word.upper()}."}}], "usage": {"prompt_tokens": 18}}

    monkeypatch.setattr(gate.live.needle_probe, "post", post)
    monkeypatch.setattr(gate.live, "served_model", lambda url: NAME)
    def context(url, model, reply_tokens, chat_overhead):
        assert chat_overhead == 1
        return {"context_ms_step": 2}

    monkeypatch.setattr(gate.live, "token_count", lambda *a: 17)
    monkeypatch.setattr(gate.live, "context", context)
    assert gate.live.quick("url", 40) == {"context_ms_step": 2}
    assert len(calls) == 11 and calls[-1] == ("cobalt", 3)


def test_wrong_hidden_fact_stops_every_layout_before_quality_and_timing(tmp_path, monkeypatch):
    calls = []
    probe = gate.live.needle_probe
    monkeypatch.setattr(gate.live, "served_model", lambda url: NAME)
    monkeypatch.setattr(gate.live, "counters", lambda url: (1, 1))
    monkeypatch.setattr(gate.live, "hidden_fact", lambda *a: ("prompt", "actual fact"))
    monkeypatch.setattr(probe, "chat", lambda *a: ({"choices": [{"message": {"content": "wrong"}}]}, 1))

    def measure(args, root, name, checks, ref):
        calls.append((name, checks))
        if name != NAME:
            gate.live.context("url", name, 40, 0)
        return {"quick": {"context_ms_step": 1}}

    monkeypatch.setattr(gate.live, "measure", measure)
    args = SimpleNamespace(out=tmp_path, old=OLD, new=NEW, checks={"speed"}, accept={})
    jobs = [(n, {c: ({"key": c}, []) for c in ("speed", "quality", "quick")}, tmp_path)
            for n in (NAME, "qwen27b-tp3-long-q8")]
    with pytest.raises(ValueError, match="WRONG_ANSWER"):
        gate.execute(args, jobs, {}, [], tmp_path / "rows")
    assert calls == [(n, ["quick"]) for n, _, _ in jobs]
    assert not (tmp_path / "rows").exists()


def test_launcher_and_device_reach(tmp_path):
    changes = {"lib": {"host": True, "device": {}}}
    rules = gate.binaries.launchers(["lib:changed=tail handling"], changes)
    with pytest.raises(ValueError):
        gate.binaries.launchers(["lib:changed="], changes)
    assert gate.binaries.reach(changes, rules, tmp_path, NAME)
    for name in gate.S["layout"]:
        row = {"plugin": "lib", "kernel": "changed" if name == NAME else "other"}
        (tmp_path / (name + ".json")).write_text(json.dumps({"ops": [{"bands": [{"device": row}]}]}))
    for name in gate.S["layout"]:
        assert bool(gate.binaries.reach(changes, rules, tmp_path, name)) == (name == NAME)
        assert gate.binaries.reach(changes, {}, tmp_path, name)
        device = {"lib": {"host": False, "device": {"gfx1100": ["changed"]}}}
        assert gate.binaries.reach(device, {}, tmp_path, name) == {"lib": {"gfx1100"}}
        device["lib"]["device"]["gfx1100"] = ["unmapped"]
        assert gate.binaries.reach(device, {}, tmp_path, name)


def test_carried_measurements_keep_identity(tmp_path):
    row = {"layout": NAME, "build": "candidate", "check": "speed", "key": "k", "values": {"rate": 2}, "passed": True}
    def reuse(item):
        return gate.reusable([item], NAME, "speed", "k", "candidate")
    for override in ({"passed": False}, {"key": "other"}, {"build": "unrelated"}, {"layout": "different"}):
        assert reuse(dict(row, **override)) is None
    args = SimpleNamespace(out=tmp_path, old=OLD, accept={}, provenance={"carried": {NAME + "/speed": reuse(row)}})
    data.save(tmp_path / "rows", [row])
    assert gate.execute(args, [], {"old": "old", "new": "later"}, [row], tmp_path / "rows") == 0
    assert data.records(tmp_path / "rows") == [row]
    assert "measured on candidate" in (tmp_path / "comparison.md").read_text()


def test_carry_plan_retests_changed_launcher_and_all_quick_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "platform", dict)
    monkeypatch.setattr(gate, "members", lambda path: {"binary": "earlier"})
    changes = {"libr3d-bc": {"host": True, "device": {}}}
    monkeypatch.setattr(gate.binaries, "differences", lambda *a: (set(), changes))
    args = SimpleNamespace(work_root=tmp_path, model_root=tmp_path, graphs=tmp_path,
                           carry_from=None, old=OLD, new=NEW, launcher=[], layouts=None,
                           all=True, format_changed=False, soak_27b=True)
    changed = "nemochonk-tp3-xtx"
    for name in gate.S["layout"]:
        model, = gate.live.config(name)["models"].values()
        path = tmp_path / model["model"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        row = {"plugin": "libr3d-bc", "kernel": "changed" if name == changed else "other"}
        (tmp_path / (name + ".json")).write_text(json.dumps({"ops": [{"bands": [{"device": row}]}]}))
    builds = [{"binary": "installed"}, {"binary": "new"}]
    earlier = data.digest(gate.members(OLD))
    rows = [{"layout": name, "build": earlier, "check": check, "values": {}, "passed": True, **info}
            for name, checks, _ in gate.plan(args, [], builds) for check, (info, _) in checks.items()]
    args.all = False
    args.carry_from = Path("earlier")
    args.launcher = ["libr3d-bc:changed=tail handling"]
    jobs = {name: set(checks) for name, checks, _ in gate.plan(args, rows, builds)}
    assert jobs.pop(changed) == {"quality", "speed", "long-prompt", "quick"}
    assert len(jobs) == 4 and all(group == {"quick"} for group in jobs.values())
    assert args.provenance["launchers"]["libr3d-bc"]["changed"] == "tail handling"
    assert "qwen27b-tp3-long-q8/soak" in args.provenance["carried"]
    args.launcher = []
    monkeypatch.setattr(gate.binaries, "differences", lambda *a: ({"bin/radiance"}, {}))
    for name, checks, _ in gate.plan(args, rows, builds):
        assert {"quick", "speed", "long-prompt"} <= checks.keys()
        assert ("switch" in checks) == bool(gate.S["layout"][name].get("switch"))
        assert ("soak" in checks) == (name == "qwen27b-tp3-long-q8")


def test_host_sections_compare_code_and_ignore_build_id(tmp_path, monkeypatch):
    binary = tmp_path / "engine"
    headers = """
  [ 1] .note.gnu.build-id NOTE 0000 0000 0002 00 A 0 0 4
  [ 2] .text PROGBITS 0002 0002 0002 00 AX 0 0 4
  [ 3] .hip_fatbin PROGBITS 0004 0004 0002 00 A 0 0 4
  [ 4] .debug_info PROGBITS 0006 0006 0002 00 0 0 4
"""
    monkeypatch.setattr(gate.binaries.code, "run", lambda *args: headers if "-SW" in args else "")
    binary.write_bytes(b"IDabcdxx")
    before = gate.binaries.host_sections(binary)
    binary.write_bytes(b"ZZabcdyy")
    assert gate.binaries.host_sections(binary) == before
    host = gate.binaries.host_sections(binary, separate_device=True)
    binary.write_bytes(b"ZZabefyy")
    assert gate.binaries.host_sections(binary) != before
    assert gate.binaries.host_sections(binary, separate_device=True) == host
    binary.write_bytes(b"ZZzzefyy")
    assert gate.binaries.host_sections(binary, separate_device=True) != host


def test_unknown_library_is_conservative(tmp_path):
    path = "radiance_home/kernels/unknown.so"
    host, changes = gate.binaries.differences(tmp_path, tmp_path, {path: "old"}, {})
    for layout in gate.S["layout"]:
        affected = gate.binaries.reach(changes, {}, None, layout)
        checks, _ = gate.choose(layout, host, affected, "")
        assert {"quality", *gate.SHARED} <= set(checks)


def test_device_comparison_includes_added_removed_and_changed_symbols():
    left = {("gfx1100", "removed"): [b"1"], ("gfx1100", "same"): [b"2"], ("gfx1201", "changed.kd"): [b"3"]}
    right = {("gfx1100", "added"): [b"1"], ("gfx1100", "same"): [b"2"], ("gfx1201", "changed.kd"): [b"4"]}
    assert dict(gate.binaries.device_changes(left, right)) == {"gfx1100": ["added", "removed"], "gfx1201": ["changed"]}


def test_hidden_fact_is_sized_before_inference(monkeypatch):
    def tokenize(url, route, request, timeout):
        assert route == "/tokenize"
        text = request["messages"][0]["content"]
        return {"count": len(text.split()) + 11}

    monkeypatch.setattr(gate.live.reuse, "post", tokenize)
    monkeypatch.setattr(gate.live.needle_probe, "corpus", lambda: "Example paragraph of text.\n\n" * 12000)
    prompt, code = gate.live.hidden_fact("url", "model", 32768)
    assert len(prompt.split()) + 11 == 32768
    assert .45 < prompt.index(code) / len(prompt) < .55


def test_accepted_loss_remains_visible_when_carried(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gate.live, "measure", lambda *a: {"quality": {"mean": 2, "p99": 1, "top1": 97}})
    label = NAME + "/quality"
    args = SimpleNamespace(out=tmp_path, old=OLD, new=NEW, accept={label: "RUM82"})
    history = [{"build": "old", "values": {"mean": 1, "p99": 1, "top1": 97}}]
    jobs = [(NAME, {"quality": ({"key": "k"}, history)}, tmp_path)]
    store = tmp_path / "rows"
    assert gate.execute(args, jobs, {"old": "old", "new": "first"}, [], store) == 0
    rows = data.records(store)
    assert len(rows) == 1 and rows[0]["accepted"] == "RUM82"
    args.provenance = {"carried": {label: gate.reusable(rows, NAME, "quality", "k", "first")}}
    args.accept = {}
    capsys.readouterr()
    assert gate.execute(args, [], {"old": "old", "new": "later"}, rows, store) == 0
    assert "RUM82" in capsys.readouterr().out
    assert "carried accepted RUM82" in (tmp_path / "comparison.md").read_text()


@pytest.mark.parametrize("host,device,expected", [
    (set(), {}, 0), ({"bin/radiance"}, {}, 1), (set(), {"lib": {"unknown": True}}, 1),
])
def test_same_code_needs_no_cards_or_models(monkeypatch, host, device, expected):
    monkeypatch.setattr(gate, "members", lambda path: {"file": str(path)})
    monkeypatch.setattr(gate.binaries, "differences", lambda *args: (host, device))
    assert gate.main(["--same-code", "tested", "rebuilt"]) == expected


def test_soak_uses_served_limit_and_one_reply(monkeypatch, capsys):
    import recall

    live = gate.live
    monkeypatch.setattr(recall, "served_max_len", lambda *args: 450560)
    monkeypatch.setattr(live, "served_model", lambda url: "qwen27b")
    monkeypatch.setattr(live, "token_count", lambda *args: 8)
    monkeypatch.setattr(live, "hidden_fact", lambda url, model, target: (target, "code"))
    values = iter([(10, 1), (10, 1), (450442, 129)])
    monkeypatch.setattr(live, "counters", lambda *args: next(values))

    def chat(url, model, prompt, reply, timeout):
        if isinstance(prompt, str):
            return {"usage": {"prompt_tokens": 9}}, 0
        assert timeout == 3600 and reply == 128
        return {"usage": {"prompt_tokens": prompt + 1, "completion_tokens": 128},
                "timings": {"ttft_ms": 1200000},
                "choices": [{"finish_reason": "length", "message": {"content": "unrelated"}}]}, 1205

    monkeypatch.setattr(live.needle_probe, "chat", chat)
    assert live.soak("url") == {"context": 450560, "seconds": 1205, "prompt_s": 1200, "reply_s": 5,
                                 "prompt_tokens": 450432, "reply_tokens": 128}
    assert "hidden word found=False" in capsys.readouterr().out


def test_slow_prefill_passes_but_a_minute_without_progress_stops(monkeypatch):
    live = gate.live
    ticks = [0]
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: ticks[0]))

    def finished():
        ticks[0] += 5
        return ticks[0] > 1200

    live.watch_progress(finished, lambda: (ticks[0] // 30, 0))
    assert ticks[0] == 1205
    ticks[0] = 0
    with pytest.raises(RuntimeError, match="decode stalled"):
        live.watch_progress(finished, lambda: (0, 0))
    assert ticks[0] == 60
