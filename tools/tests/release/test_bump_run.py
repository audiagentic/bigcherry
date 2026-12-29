"""Exercise the phase journal without building, leasing cards, or publishing."""
import pytest
from bigcherry.release.bump_run import PHASES, Journal, Stop, acceptances


class Workflow:
    def __init__(self):
        self.history = []
        self.fail = None
        self.values = {key: "v1" for phase in PHASES for key in phase.inputs}

    def inputs(self):
        return self.values

    def valid(self, name, result):
        return True

    def perform(self, name, done):
        self.history.append(name)
        if self.fail and name == self.fail[0]:
            raise Stop(self.fail[1], "a-layout/a-figure")
        return {"status": "ok"}


@pytest.mark.parametrize("phase,code", [
    ("ready", "NOT_REVIEWED"), ("ready", "BEHIND_MAIN"), ("build", "COMPILE_FAILED"),
    ("suite", "SUITE_FAILED"), ("quick", "STOP"), ("quick", "WRONG_ANSWER"),
    ("quick", "FAULT"), ("quick", "ROW_DIFFERS"), ("compare", "QUALITY"),
    ("compare", "LOSS"), ("compare", "SWITCH"), ("record", "CODE_CHANGED"),
    ("record", "DOCS_FAILED"), ("publish", "CI_FAILED"), ("publish", "HELD"),
    ("gate-e", "GATE_E"), ("gate-e", "PAGES_STALE"),
])
def test_stop_resume(tmp_path, phase, code):
    w = Workflow()
    w.fail = phase, code
    names = [p.name for p in PHASES]
    with pytest.raises(Stop, match="a-layout") as error:
        Journal(tmp_path).run(w)
    assert error.value.code == code
    assert w.history == names[:names.index(phase) + 1]
    w.history.clear()
    w.fail = None
    if code == "FAULT":
        with pytest.raises(Stop, match="health"):
            Journal(tmp_path).run(w)
        assert not w.history
    Journal(tmp_path).run(w, health_checked=code == "FAULT")
    if code == "CODE_CHANGED":
        assert w.history == ["ready", "build", *names[3:]]
        return
    assert w.history == ["ready", *names[max(1, names.index(phase)):]]


def test_dry_run_and_stop_before_push(tmp_path):
    w = Workflow()
    out = []
    Journal(tmp_path).run(w, dry_run=True, log=out.append)
    assert not w.history and not list(tmp_path.iterdir())
    assert len(out) == 8 and all(p.lease in line for p, line in zip(PHASES, out, strict=True))
    Journal(tmp_path).run(w, through="record")
    assert w.history[-1] == "record" and "publish" not in w.history


def test_changed_documents_preserve_measurements(tmp_path):
    w = Workflow()
    Journal(tmp_path).run(w)
    w.history.clear()
    w.values["docs"] = "v2"
    Journal(tmp_path).run(w)
    assert w.history == ["ready", "suite", "publish"]
    w.history.clear()
    w.values["port"] = "v2"
    Journal(tmp_path).run(w)
    assert w.history[:5] == ["ready", "build", "suite", "quick", "compare"]


def test_acceptances_are_named_and_unique():
    label = "layout/speed"
    assert acceptances([label + "=RUM82"], [label + "=owner"])[label] == {"by": "owner", "plan": "RUM82"}
    for names in ([], [label + "="], ["other/speed=owner"], [label + "=a", label + "=b"]):
        with pytest.raises(Stop):
            acceptances([label + "=RUM82"], names)


@pytest.fixture
def bump(tmp_path):
    from types import SimpleNamespace

    from bigcherry.release.bump_steps import RadianceBump

    args = SimpleNamespace(old=tmp_path / "old", target="v2.15.0", reviewed="1234567", reviewer="second-agent", experiment=None, format_changed=False)
    workflow = RadianceBump(tmp_path, tmp_path / "run", args, "Public summary", {})
    workflow.work = tmp_path / "work"
    workflow.out.mkdir(parents=True)
    return workflow


def test_changed_engine_refused_before_commands(bump, monkeypatch):
    def git(*args):
        return {"status": "", "branch": "node/test", "rev-parse": "1234567",
                "merge-base": "1234567", "fetch": ""}[args[0]]

    monkeypatch.setattr(bump, "git", git)
    monkeypatch.setattr(bump, "patch_id", lambda start, end: end)
    with pytest.raises(Stop, match="engine changed") as error:
        bump.ready({})
    assert error.value.code == "NOT_REVIEWED"


def test_measured_decode_loss_requires_owner_and_goes_in_evidence(bump, monkeypatch):
    import json

    from bigcherry.release import runtime_assets

    label = "qwen/speed"
    row = {"confirmed": ["easy1_ms_step"], "result": "FAIL", "new": {"easy1_ms_step": 25}}
    path = bump.out / "comparison.json"
    state = {"stamp": "ab", "builds": {"new": "hash"}, "done": {label: row}}
    path.write_text(json.dumps(state))
    (bump.out / "comparison.md").write_text("| qwen/speed | 25 |")
    bump.decisions[label] = {"by": "lead", "plan": "RUM82"}
    with pytest.raises(Stop, match="decode speed"):
        bump.compare(bump.root)
    bump.decisions[label]["by"] = "owner"

    def cmd(name, argv, code, **kwargs):
        assert "qwen/speed=RUM82" in argv
        if name == "quality":
            assert kwargs["lease"] == "gpu"
            return 2
        assert name == "compare" and kwargs["lease"] == "gpu + quiet build"
        row["result"] = "accepted RUM82"
        path.write_text(json.dumps(state))
        return 0

    monkeypatch.setattr(bump, "cmd", cmd)
    monkeypatch.setattr(runtime_assets, "candidate_payload_sha256", lambda *a: "payload")
    bump.compare(bump.root)
    evidence = bump.evidence(bump.root)
    assert "qwen/speed accepted by owner under RUM82" in evidence and "| 25 |" in evidence


@pytest.mark.parametrize("check,code", [("quality", "QUALITY"), ("speed", "LOSS"), ("switch", "SWITCH")])
def test_failed_result_names_layout_and_figure(bump, monkeypatch, check, code):
    import json

    row = {"result": "FAIL", "new": {"sample": 99}}
    (bump.out / "comparison.json").write_text(json.dumps({"done": {"layout/" + check: row}}))
    monkeypatch.setattr(bump, "cmd", lambda *a, **kw: 1)
    with pytest.raises(Stop, match="layout/.*99") as error:
        bump.compare(bump.root)
    assert error.value.code == code


def test_rebuild_must_be_equal_before_resuming_pin(bump, monkeypatch):
    called = []

    def pin(experiment, pause):
        called.append(pause)
        return {"path": str(bump.root / "rebuilt")}

    def different(name, argv, code, **kwargs):
        assert "--same-code" in argv
        raise Stop(code, "changed binary")

    monkeypatch.setattr(bump, "pin", pin)
    monkeypatch.setattr(bump, "cmd", different)
    with pytest.raises(Stop) as error:
        bump.rebuild(bump.root / "tested")
    assert error.value.code == "CODE_CHANGED" and called == [True]


def test_download_retry_only_and_gate_e_result_reused(bump, monkeypatch):
    from pathlib import Path

    calls = []

    def cmd(name, command, code, **kwargs):
        calls.append(name)
        if name == "gate-e":
            raise Stop(code, "gate-e: download failed")
        Path(command[-1]).parent.mkdir(parents=True)
        Path(command[-1]).write_text("2150.0.0 | PASS (decode tok/s)")

    monkeypatch.setattr(bump, "cmd", cmd)
    monkeypatch.setattr(bump, "pages", lambda release, result: release)
    for _ in range(2):
        assert bump.gate_e("bc-radiance-2150.0.0") == "bc-radiance-2150.0.0"
    assert calls == ["gate-e", "download-retry"]


@pytest.mark.parametrize("message,code", [
    ("GPU reset", "FAULT"), ("WRONG_ANSWER", "WRONG_ANSWER"),
    ("release:hold", "HELD"), ("pin-bump: STOPPED at phase 'compile' (SOURCE_COMPILE_FAILED)", "SOURCE_COMPILE_FAILED"),
])
def test_command_stops(tmp_path, message, code):
    import sys

    from bigcherry.release.bump_run import run_command

    with pytest.raises(Stop) as error:
        run_command([sys.executable, "-c", "import sys; sys.exit(sys.argv[1])", message],
                    tmp_path, tmp_path / "phase.log", "STOP")
    assert error.value.code == code


def test_adapter_through_record_then_held_then_released(bump, monkeypatch):
    """Exercise the actual command arguments without taking a lease or reaching a forge."""
    import json
    from types import SimpleNamespace

    from bigcherry.release import pin_bump, pin_release, runtime_assets

    candidate = bump.root / "slice" / "plan"
    candidate.mkdir(parents=True)
    (candidate / "CMakeCache.txt").write_text("CMAKE_HOME_DIRECTORY:INTERNAL=/source\n")
    (bump.old / "bin").mkdir(parents=True)
    (bump.old / "bin/radiance").touch()
    roster = bump.root / "layouts/radiance/production"
    roster.mkdir(parents=True)
    (roster / "qwen.yaml").touch()
    bump.report = bump.directory / "pin-bump"
    bump.report.mkdir()
    (bump.report / "state.json").touch()
    bump.args.record_step = []
    bump.work = bump.root / "work"
    calls = []
    hold = [True]
    release = "bc-radiance-2150.0.0"

    def git(*args):
        if args[0] in ("merge-base", "rev-parse"):
            return "1234567"
        if args[0] == "branch":
            return "node/test"
        return ""

    def cmd(name, command, code, **kwargs):
        calls.append(name)
        if name == "build":
            assert "--through-build" in command and "--resume" in command
            assert kwargs["lease"] == "build"
        if name == "hardware":
            assert "--through-build" not in command and kwargs["lease"] == "gpu"
        if name == "quick":
            assert "--save-graphs" in command
            state = {"builds": {"new": "tested"}, "stamp": "stamp",
                     "done": {"qwen/quick": {"result": "PASS"}}}
            (bump.out / "comparison.json").write_text(json.dumps(state))
            (bump.out / "comparison.md").write_text("table")
            return 2
        if name == "record":
            assert command[command.index("--through") + 1] == "notes" and "--yes" not in command
        if name == "publish":
            assert "--yes" in command and "pin-release" in command
            if hold and hold.pop():
                raise Stop("HELD", "release:hold")
        if name == "quality":
            assert kwargs["lease"] == "gpu" and "quality,soak" in command
        if name == "gate-e":
            assert "lease" not in kwargs
            assert release in command
            command[-1].parent.mkdir(parents=True)
            command[-1].write_text("2150.0.0 | PASS (decode tok/s)")
        return 0

    state = SimpleNamespace(lane_build_status="passed", compile_status="passed", to_ref=bump.target,
                            hardware_checks_status="passed", cpu_smoke_status="passed",
                            lane_build_dir=str(candidate), lane_build_payload_sha256="payload")
    monkeypatch.setattr(pin_bump.PinBumpState, "load", lambda _: state)
    monkeypatch.setattr(pin_bump, "_radiance_build_inputs", lambda root: "same")
    monkeypatch.setattr(runtime_assets, "candidate_payload_sha256", lambda *args: "payload")
    monkeypatch.setattr(pin_release, "make_plan", lambda *args: SimpleNamespace(release_tag=release))
    monkeypatch.setattr(bump, "git", git)
    monkeypatch.setattr(bump, "cmd", cmd)
    monkeypatch.setattr(bump, "patch_id", lambda *args: "same")
    monkeypatch.setattr(bump, "document", lambda: calls.append("document"))
    monkeypatch.setattr(bump, "pages", lambda *args: calls.append("pages"))
    Journal(bump.directory).run(bump, through="record")
    assert calls[-1] == "record" and "publish" not in calls
    assert calls.index("first-scheduler") < calls.index("quick") < calls.index("hardware") < calls.index("compare")
    with pytest.raises(Stop, match="release:hold"):
        Journal(bump.directory).run(bump)
    assert calls[-1] == "publish"
    Journal(bump.directory).run(bump)
    assert calls[-2:] == ["gate-e", "pages"]
    assert calls.count("quick") == calls.count("hardware") == calls.count("build") == 1


def test_cli_dry_run_is_read_only(bump, monkeypatch, capsys):
    import argparse

    from bigcherry.cli import bump_run

    parser = argparse.ArgumentParser()
    bump_run.register(parser.add_subparsers())
    monkeypatch.setattr(bump_run.paths, "ARTIFACTS", bump.root / "artifacts")
    monkeypatch.setattr(bump_run.RadianceBump, "inputs", lambda self: Workflow().inputs())
    args = parser.parse_args(["bump-run", "v2.14.0", "--old", str(bump.old),
                              "--summary", "## Reviewed public text", "--dry-run"])
    assert args.func(args) == 0
    output = capsys.readouterr().out
    assert "1. ready" in output and "8. gate-e" in output
    assert not (bump.root / "artifacts").exists()


def test_reject_unmeasured_acceptance(bump):
    (bump.out / "comparison.json").write_text('{"done": {"q/quality": {"confirmed": ["NOT CHECKED: no reference"]}}}')
    bump.decisions = {"q/quality": {"by": "owner", "plan": "RUM84"}}
    with pytest.raises(Stop, match="measured loss"):
        bump.compare(bump.root)


@pytest.mark.parametrize("message", ["Memory access fault by GPU", "unexpected exit", "decode stalled"])
def test_server_log_or_unexplained_death_stops_cards(tmp_path, message):
    import sys

    from bigcherry.release.bump_run import run_command

    folder = tmp_path / "comparison"
    folder.mkdir()
    log = folder / "serve.log"
    script = ("import sys, pathlib; pathlib.Path(sys.argv[1]).write_text(sys.argv[2]); "
              "sys.exit('bc-serve exited 1 before the server ran; see ' + sys.argv[1])")
    with pytest.raises(Stop) as error:
        run_command([sys.executable, "-c", script, str(log), message], tmp_path,
                    tmp_path / "quick.log", "STOP", watch=(folder,))
    assert error.value.code == "FAULT"
    if message.startswith("Memory"):
        assert "serve.log" in str(error.value)
    # The health-checked resume must ignore the previous attempt's log.
    run_command([sys.executable, "-c", "pass"], tmp_path, tmp_path / "later.log", "STOP", watch=(folder,))


def test_reviewed_delta_survives_main_but_not_an_edited_port(bump):
    import subprocess

    def git(*args):
        return subprocess.run(["git", *args], cwd=bump.root, text=True, capture_output=True, check=True).stdout.strip()

    git("init", "-b", "main")
    git("config", "user.name", "Fixture")
    git("config", "user.email", "fixture@example.org")
    engine = bump.root / "engines/radiance"
    engine.mkdir(parents=True)
    (engine / "first").write_text("original\n")
    git("add", "engines")
    git("commit", "-m", "base")
    git("switch", "-c", "port")
    (engine / "first").write_text("reviewed\n")
    git("commit", "-am", "port")
    reviewed = git("rev-parse", "HEAD")
    git("switch", "main")
    (engine / "second").write_text("unrelated\n")
    git("add", "engines")
    git("commit", "-m", "main change")
    git("switch", "port")
    git("merge", "--no-edit", "main")
    expected = bump.patch_id(git("merge-base", "main", reviewed), reviewed)
    assert expected and bump.patch_id("main", "HEAD") == expected
    (engine / "first").write_text("unreviewed resolution\n")
    git("commit", "-am", "change")
    assert bump.patch_id("main", "HEAD") != expected


def test_passed_candidate_survives_rebuild_for_carry(bump, monkeypatch):
    previous = {"path": str(bump.root / "tested"), "payload": "tested"}
    bump.previous = previous
    monkeypatch.setattr(bump, "valid", lambda phase, result: result == previous)
    command = bump.gate_command(bump.root / "new")
    assert command[command.index("--carry-from") + 1] == previous["path"]
    assert "--carry-from" not in bump.gate_command(bump.root / "tested")


def test_rebuild_measures_before_accepting_a_new_loss(bump, monkeypatch, capsys):
    import json

    path = bump.out / "comparison.json"
    path.write_text('{"done": {}}')
    bump.decisions = {"q/speed": {"by": "owner", "plan": "RUM84"}}

    def measure(name, argv, code, **kwargs):
        assert "--accept" not in argv
        if name == "quality":
            return 2
        path.write_text(json.dumps({"done": {"q/speed": {"result": "FAIL", "new": 23}}}))
        return 1

    monkeypatch.setattr(bump, "cmd", measure)
    with pytest.raises(Stop, match="q/speed") as error:
        bump.compare(bump.root)
    assert error.value.code == "LOSS"
    assert "running without acceptance" in capsys.readouterr().out


def test_carried_loss_keeps_its_named_decision(bump, monkeypatch):
    import json

    from bigcherry.release import runtime_assets

    row = {"accepted": "RUM84", "measured_build": "first"}
    state = {"stamp": "new", "builds": {"new": "second"}, "done": {},
             "provenance": {"carried": {"q/speed": row}}}
    (bump.out / "comparison.json").write_text(json.dumps(state))
    (bump.out / "comparison.md").write_text("table")
    bump.decisions = {"q/speed": {"by": "owner", "plan": "RUM84"}}

    def measure(name, argv, code, **kwargs):
        assert "--accept" not in argv
        return 0

    monkeypatch.setattr(bump, "cmd", measure)
    monkeypatch.setattr(runtime_assets, "candidate_payload_sha256", lambda *a: "payload")
    bump.compare(bump.root)
    assert "q/speed accepted by owner under RUM84 (carried from first)" in bump.evidence(bump.root)
    bump.decisions["q/speed"]["plan"] = "RUM90"
    with pytest.raises(Stop, match="needs RUM84"):
        bump.compare(bump.root)
