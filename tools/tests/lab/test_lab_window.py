"""Card-free checks of tools/lab/radiance/lab-window.sh against fake bc-serve, bc-release, gate-e and agent-lease programs.

Covered: option arity; a failed stop / install / Gate E / run step ends the window with nothing after it (the transition reached is
asserted from the step record); an install and Gate E that really run; the previous run directory is renamed, never deleted;
readiness is tied to THIS start (an unrelated HTTP responder on the port with a denied, stale or failing lease is never "restarted";
a delayed lease still is); an interrupt during startup stops what the window launched."""
from __future__ import annotations

import io
import os
import shutil
import signal
import socket
import stat
import subprocess
import tarfile
import tempfile
import threading
import time
import http.server
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "tools" / "lab" / "radiance" / "lab-window.sh"

# fake bc-serve: `stop` exits $FAKE_STOP_RC. `serve` runs the server as a CHILD (never exec), writes session.json for this run with
# the child's pid as the engine, and answers /health on $FAKE_PORT. FAKE_SERVE_DIES=1 exits at once; FAKE_NO_SESSION=1 serves
# without writing a session; FAKE_PIDS lists every process the fakes start so the test can reap them.
FAKE_SERVE = r'''#!/bin/bash
case "$1" in
  stop) echo stop >> "$FAKE_LOG"; exit "${FAKE_STOP_RC:-0}" ;;
  serve)
    echo "serve $*" >> "$FAKE_LOG"; echo $$ >> "$FAKE_PIDS"
    [ "${FAKE_SERVE_DIES:-0}" = 1 ] && exit 3
    if [ "${FAKE_NO_REAP:-0}" = 1 ]; then
      # a non-bash parent that never waits: the engine dies on its first health request and STAYS a zombie, parent alive
      exec python3 - "$FAKE_PORT" "$FAKE_PIDS" "$*" <<'PYEOF'
import json, os, subprocess, sys, time
port, pids, args = sys.argv[1], sys.argv[2], sys.argv[3].split()
rd = args[args.index('--run-dir') + 1]
srv = subprocess.Popen([sys.executable, '-c', """
import http.server,sys,os
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(s):
        s.send_response(200); s.end_headers(); s.wfile.write(b'ok'); s.wfile.flush(); os._exit(0)
    def log_message(*a): pass
http.server.HTTPServer(('127.0.0.1',int(sys.argv[1])),H).serve_forever()""", port])
open(pids, 'a').write(f"{os.getpid()}\n{srv.pid}\n")
json.dump({"state": "running", "owner_pid": os.getpid(), "events": [{"kind": "started", "pid": srv.pid, "role": "engine"}, {"kind": "running"}]}, open(rd + '/session.json', 'w'))
time.sleep(30)
PYEOF
    fi
    python3 -c "
import http.server,sys,os
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(s):
        s.send_response(200); s.end_headers(); s.wfile.write(b'ok'); s.wfile.flush()
        if os.environ.get('FAKE_ENGINE_DIES_ON_HEALTH')=='1': os._exit(0)
    def log_message(*a): pass
http.server.HTTPServer(('127.0.0.1',int(sys.argv[1])),H).serve_forever()" "$FAKE_PORT" &
    child=$!; echo $child >> "$FAKE_PIDS"
    trap 'kill $child 2>/dev/null; exit 0' TERM INT
    while [ "${1:-}" != --run-dir ]; do shift; done; rd=$2
    if [ "${FAKE_SNAP:-0}" = 1 ]; then
      printf '{"state":"running","events":[{"kind":"started","pid":1,"role":"engine"},{"kind":"running"}]}' > "$rd/snap.B"
      printf '{"state":"stopping","events":[{"kind":"started","pid":%s,"role":"engine"},{"kind":"running"},{"kind":"stopping"}]}' "$child" > "$rd/snap.A"
      cp "$rd/snap.B" "$rd/session.json"
    elif [ "${FAKE_NO_SESSION:-0}" != 1 ]; then
      printf '{"state":"%s","owner_pid":%s,"events":[{"kind":"created"},{"kind":"started","pid":%s,"role":"engine"},{"kind":"running"}%s]}' "${FAKE_SESSION_STATE:-running}" $$ "$child" "$([ "${FAKE_SESSION_STATE:-running}" = stopping ] && echo ',{"kind":"stopping"}')" > "$rd/session.json"
    fi
    wait $child; sleep 4 ;;     # the wrapper outlives a dead engine for a moment, as a real one does while it cleans up
esac
'''
# fake lease: after $FAKE_LEASE_DELAY seconds, mode ok runs the command as a child; deny exits 1 without launching it; stale never
# launches it and never exits.
FAKE_LEASE = r'''#!/bin/bash
echo $$ >> "$FAKE_PIDS"
while [ "$1" != -- ]; do shift; done; shift
sleep "${FAKE_LEASE_DELAY:-0}"
case "${FAKE_LEASE_MODE:-ok}" in
  deny) echo "lease denied" >&2; exit 1 ;;
  stale) sleep 600; exit 1 ;;
esac
"$@" &
c=$!; trap 'kill $c 2>/dev/null; exit 0' TERM INT; wait $c
'''
# python3 shim: after each run that was given a session.json it swaps the file, so call k sees snapshot A (k odd) or B (k even):
# A = running with an engine pid that is not ours; B = stopping with the real engine. One snapshot per call is never ready; a reader
# that opens the file twice per call gets A's state and B's engine and would be ready.
FAKE_PY_SHIM = r'''#!/bin/bash
"$FAKE_REAL_PY" "$@"; rc=$?
for a in "$@"; do
  case "$a" in */session.json)
    d=$(dirname "$a"); n=$(cat "$d/.opens" 2>/dev/null || echo 0); n=$((n + 1)); echo $n > "$d/.opens"
    if [ $((n % 2)) -eq 0 ]; then cp "$d/snap.A" "$a.tmp"; else cp "$d/snap.B" "$a.tmp"; fi
    mv "$a.tmp" "$a" ;;
  esac
done
exit $rc
'''
# setsid shim: a controlled delay before the real setsid, so an interrupt can land before lease.pid exists
FAKE_SETSID = '#!/bin/bash\necho $$ >> "$FAKE_PIDS"\nsleep "${FAKE_SETSID_DELAY:-0}"\nexec "$FAKE_REAL_SETSID" "$@"\n'
FAKE_RELEASE = '#!/bin/bash\necho "release $*" >> "$FAKE_LOG"; exit "${FAKE_INSTALL_RC:-0}"\n'
FAKE_GATE = '#!/bin/bash\necho "gate-e $*" >> "$FAKE_LOG"; [ "${FAKE_GATE_NOOP:-0}" = 1 ] || echo "$1 | x | 1 s | 1 s | ${FAKE_GATE_VERDICT:-PASS}" >> "$4"; exit "${FAKE_GATE_RC:-0}"\n'


def _exe(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _runs_executables(d: Path) -> bool:
    try:
        with tempfile.TemporaryDirectory(dir=d) as own:            # our own unique directory: no existing file is touched
            probe = Path(own) / "probe.sh"
            probe.write_text("#!/bin/sh\nexit 0\n")
            probe.chmod(0o755)
            return subprocess.run([str(probe)]).returncode == 0
    except OSError:
        return False


def _exec_base() -> Path:
    """A directory that can run scripts: the default temp dir may be mounted noexec."""
    cands = [Path(tempfile.gettempdir())]
    if os.environ.get("BC_WORK_ROOT"):
        cands.append(Path(os.environ["BC_WORK_ROOT"]))
    cands.append(ROOT / ".lab-window-test")
    for c in cands:
        try:
            c.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        if _runs_executables(c):
            return c
    raise unittest.SkipTest("no directory that can run scripts")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LabWindowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(dir=_exec_base())
        self.addCleanup(self.tmp.cleanup)
        t = self.t = Path(self.tmp.name)
        self.rel = t / "release"
        _exe(self.rel / "radiance_home/bin/bc-serve", FAKE_SERVE)
        _exe(t / "bin/agent-lease", FAKE_LEASE)
        _exe(t / "gate-e.sh", FAKE_GATE)
        _exe(t / "bin/python3", FAKE_PY_SHIM)
        _exe(t / "bin/setsid", FAKE_SETSID)
        self.port = _free_port()
        self.cfg = t / "lab.yaml"
        self.cfg.write_text(f"server:\n  host: 127.0.0.1\n  port: {self.port}\n")
        self.log, self.pids = t / "fake.log", t / "pids"
        self.pids.write_text("")
        self.run_dir, self.logs = t / "run", t / "logs"
        self.env = dict(os.environ, ROCM_PATH="/rocm", PATH=f"{t / 'bin'}:{os.environ['PATH']}", FAKE_LOG=str(self.log),
                        FAKE_PIDS=str(self.pids), FAKE_REAL_PY=shutil.which("python3") or "python3",
                        FAKE_REAL_SETSID=shutil.which("setsid") or "setsid", FAKE_PORT=str(self.port), LAB_WINDOW_SETTLE="0", LAB_WINDOW_POLL="0.2")
        self.addCleanup(self.reap)

    def reap(self) -> None:
        # SIGKILL can leave zombies: killpg(pg, 0) still succeeds for a dead group.
        # Check for live group members, including any not recorded in FAKE_PIDS.
        pids = {int(p) for p in self.pids.read_text().split()}
        for pid in pids:
            for fn in (os.killpg, os.kill):
                try:
                    fn(pid, signal.SIGKILL)
                except (OSError, ValueError):
                    pass
        deadline = time.monotonic() + 5
        while True:
            left = [p for p in pids if self.exists(p)]
            snapshot = subprocess.check_output(["ps", "-eo", "pid=,pgid=,stat="], text=True)
            group_left = [line for line in snapshot.splitlines()
                          if (cols := line.split()) and int(cols[1]) in pids and cols[2][0] not in "ZX"]
            if not left and not group_left or time.monotonic() >= deadline:
                break
            time.sleep(0.1)
        self.assertEqual(left, [], "fake processes still running after cleanup")
        self.assertEqual(group_left, [], "fake process groups still have live members after cleanup")

    @staticmethod
    def exists(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        try:
            return Path(f"/proc/{pid}/status").read_text().split("State:")[1].split()[0] != "Z"
        except (OSError, IndexError):
            return False

    def base_args(self, *extra: str) -> list[str]:
        return ["bash", str(SCRIPT), "--release-root", str(self.rel), "--config", str(self.cfg), "--run-dir", str(self.run_dir),
                "--work-root", str(self.t / "w"), "--model-root", str(self.t / "m"), "--log-dir", str(self.logs),
                "--health-timeout", "20", *extra]

    def run_window(self, *extra: str, timeout: int = 120, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run(self.base_args(*extra), capture_output=True, text=True, timeout=timeout, env=dict(self.env, **env))

    def fake_log(self) -> str:
        return self.log.read_text() if self.log.exists() else ""

    def steps(self) -> str:
        return (self.logs / "steps").read_text()

    def make_bundle(self, name: str = "bundle") -> Path:
        b = self.t / name
        b.mkdir()
        data = FAKE_RELEASE.encode()
        with tarfile.open(b / "a.tar.gz", "w:gz") as tf:
            ti = tarfile.TarInfo("radiance_home/bin/bc-release")
            ti.size, ti.mode = len(data), 0o755
            tf.addfile(ti, io.BytesIO(data))
        (b / "a.receipt.json").write_text("{}")
        return b

    def install_args(self, b: Path) -> list[str]:
        return ["--install-bundle", str(b), "--install-tag", "tag1", "--install-root", str(self.t / "ir")]

    def gate(self) -> list[str]:
        # the test-only option: never the real gate-e.sh (it would reach the network)
        return ["--test-gate-e-script", str(self.t / "gate-e.sh"), "--gate-e", "tag1", "--gate-e-result", str(self.t / "res")]

    # ---- arguments
    def test_parses_and_usage(self) -> None:
        self.assertEqual(subprocess.run(["bash", "-n", str(SCRIPT)]).returncode, 0)
        r = subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True, env=self.env, timeout=30)
        self.assertEqual(r.returncode, 2)
        self.assertIn("lab-window.sh", r.stderr)

    def test_option_without_value_is_refused_not_looped(self) -> None:
        r = subprocess.run(["bash", str(SCRIPT), "--release-root"], capture_output=True, text=True, env=self.env, timeout=30)
        self.assertEqual(r.returncode, 2)
        self.assertIn("needs a value", r.stderr)
        r = subprocess.run(self.base_args("--run"), capture_output=True, text=True, env=self.env, timeout=30)
        self.assertEqual(r.returncode, 2)

    # ---- the normal path and every failing transition
    def test_success_archives_previous_run_and_waits_for_this_start(self) -> None:
        self.run_dir.mkdir()
        (self.run_dir / "old-evidence.txt").write_text("keep me")
        r = self.run_window()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("restarted", r.stdout)
        prev = [p for p in self.t.iterdir() if p.name.startswith("run.prev-")]
        self.assertEqual(len(prev), 1)
        self.assertEqual((prev[0] / "old-evidence.txt").read_text(), "keep me")
        self.assertIn("owner=verified health=ok", self.steps())

    def test_delayed_lease_is_waited_for(self) -> None:
        r = self.run_window(FAKE_LEASE_DELAY="2")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("restarted", r.stdout)

    def test_failed_stop_ends_window_and_keeps_run_dir(self) -> None:
        self.run_dir.mkdir()
        (self.run_dir / "x").write_text("1")
        r = self.run_window(FAKE_STOP_RC="1")
        self.assertEqual(r.returncode, 1)
        self.assertNotIn("serve", self.fake_log())
        self.assertTrue((self.run_dir / "x").exists())
        self.assertIn("NOT restarted", r.stderr)
        self.assertNotIn("install", self.steps())

    def test_install_and_gate_e_really_run_then_the_server_starts(self) -> None:
        r = self.run_window(*self.install_args(self.make_bundle()), *self.gate())
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        log = self.fake_log()
        self.assertIn("release install --tag tag1", log)
        self.assertIn("gate-e tag1 --wait --result", log)
        order = [ln.split()[0] for ln in self.steps().splitlines()[1:]]
        self.assertEqual([o for o in order if o != "GATE"][:3], ["stop", "install", "gate-e"])
        self.assertIn("serve", log)

    def test_failed_install_stops_at_install(self) -> None:
        r = self.run_window(*self.install_args(self.make_bundle()), *self.gate(), FAKE_INSTALL_RC="5")
        self.assertEqual(r.returncode, 1)
        self.assertIn("release install", self.fake_log())
        self.assertIn("install rc=5", self.steps())
        self.assertNotIn("gate-e", self.fake_log())
        self.assertNotIn("serve", self.fake_log())

    def test_failed_gate_e_leaves_production_down(self) -> None:
        r = self.run_window(*self.install_args(self.make_bundle()), *self.gate(), FAKE_GATE_RC="1")
        self.assertEqual(r.returncode, 1)
        self.assertIn("gate-e tag1", self.fake_log())
        self.assertIn("gate-e rc=1", self.steps())
        self.assertNotIn("serve", self.fake_log())
        self.assertIn("production stays down", r.stderr)

    def test_bundle_path_with_spaces_is_accepted(self) -> None:
        r = self.run_window(*self.install_args(self.make_bundle("bundle with space")))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("release install", self.fake_log())

    def test_bundle_needs_exactly_one_archive(self) -> None:
        b = self.make_bundle()
        (b / "b.tar.gz").write_bytes(b"")
        r = self.run_window(*self.install_args(b))
        self.assertEqual(r.returncode, 1)
        self.assertNotIn("serve", self.fake_log())

    def test_failed_run_command_ends_window(self) -> None:
        r = self.run_window("--run", "exit 7")
        self.assertEqual(r.returncode, 1)
        self.assertNotIn("serve", self.fake_log())
        self.assertIn("run rc=7", self.steps())

    def test_no_restart_leaves_server_down(self) -> None:
        r = self.run_window("--run", "true", "--no-restart")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("serve", self.fake_log())

    # ---- readiness is tied to this start
    def with_unrelated_responder(self):
        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(s):
                s.send_response(200)
                s.end_headers()
                s.wfile.write(b"someone else")

            def log_message(*a):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", self.port), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.server_close)

    def test_unrelated_responder_with_failing_lease_is_not_restarted(self) -> None:
        self.with_unrelated_responder()
        r = self.run_window(FAKE_LEASE_MODE="deny", FAKE_LEASE_DELAY="1")
        self.assertEqual(r.returncode, 1)
        self.assertNotIn("restarted", r.stdout)
        self.assertNotIn("serve", self.fake_log())

    def test_unrelated_responder_with_stale_lease_times_out(self) -> None:
        self.with_unrelated_responder()
        r = self.run_window("--health-timeout", "3", FAKE_LEASE_MODE="stale")
        self.assertEqual(r.returncode, 1)
        self.assertNotIn("restarted", r.stdout)
        self.assertIn("not ready within", r.stderr)

    def test_unrelated_responder_and_server_without_a_session_is_not_ready(self) -> None:
        self.with_unrelated_responder()
        r = self.run_window("--health-timeout", "3", FAKE_NO_SESSION="1")
        self.assertEqual(r.returncode, 1)
        self.assertNotIn("restarted", r.stdout)

    def test_server_that_dies_is_not_reported_restarted(self) -> None:
        r = self.run_window(FAKE_SERVE_DIES="1")
        self.assertEqual(r.returncode, 1)
        self.assertNotIn("restarted", r.stdout)

    def test_stale_session_file_from_an_earlier_run_does_not_count(self) -> None:
        self.run_dir.mkdir()
        (self.run_dir / "session.json").write_text('{"events":[{"kind":"started","pid":1,"role":"engine"},{"kind":"running"}]}')
        self.with_unrelated_responder()
        r = self.run_window("--health-timeout", "3", FAKE_LEASE_MODE="stale")
        self.assertEqual(r.returncode, 1)
        self.assertNotIn("restarted", r.stdout)

    def test_engine_that_dies_during_the_health_request_is_not_ready(self) -> None:
        r = self.run_window("--health-timeout", "10", FAKE_ENGINE_DIES_ON_HEALTH="1")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertNotIn("restarted", r.stdout)

    def test_stopping_session_with_historical_running_event_is_not_ready(self) -> None:
        r = self.run_window("--health-timeout", "3", FAKE_SESSION_STATE="stopping")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertNotIn("restarted", r.stdout)

    def test_unreaped_zombie_engine_with_live_parent_is_not_ready(self) -> None:
        r = self.run_window("--health-timeout", "10", FAKE_NO_REAP="1")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertNotIn("restarted", r.stdout)
        self.assertIn("engine or session changed", r.stderr)

    def test_session_file_that_changes_between_reads_is_judged_as_one_snapshot(self) -> None:
        r = self.run_window("--health-timeout", "4", FAKE_SNAP="1")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertNotIn("restarted", r.stdout)
        self.assertGreaterEqual(int((self.run_dir / ".opens").read_text()), 2)         # the reader really ran against the shim

    def alive_function(self, shadow: str) -> subprocess.CompletedProcess:
        fn = subprocess.run(["sed", "-n", "/^alive() {/,/^}/p", str(SCRIPT)], capture_output=True, text=True).stdout
        self.assertIn("alive()", fn)
        return subprocess.run(["bash", "-c", f"{shadow}\n{fn}\nalive $$"], capture_output=True, text=True)

    def test_alive_rejects_an_empty_or_failed_status_read(self) -> None:
        self.assertEqual(self.alive_function("true").returncode, 0)                       # the real read: this shell is alive
        self.assertNotEqual(self.alive_function("sed() { return 0; }").returncode, 0)     # empty output
        self.assertNotEqual(self.alive_function("sed() { return 1; }").returncode, 0)     # failed read
        self.assertNotEqual(self.alive_function("sed() { echo Z; }").returncode, 0)       # zombie

    # ---- Gate E must be real, or visibly substituted, and must leave a PASS receipt
    def test_gate_e_that_exits_0_without_a_receipt_fails(self) -> None:
        r = self.run_window(*self.gate(), FAKE_GATE_NOOP="1")
        self.assertEqual(r.returncode, 1)
        self.assertIn("gate-e rc=3", self.steps())
        self.assertNotIn("serve", self.fake_log())

    def test_gate_e_receipt_that_says_fail_fails(self) -> None:
        r = self.run_window(*self.gate(), FAKE_GATE_VERDICT="FAIL: no canary")
        self.assertEqual(r.returncode, 1)
        self.assertNotIn("serve", self.fake_log())

    def test_substituted_gate_e_is_loud_and_recorded(self) -> None:
        r = self.run_window(*self.gate())
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("GATE E SUBSTITUTED", r.stderr)
        self.assertIn("GATE E SUBSTITUTED", self.steps())

    def test_no_environment_variable_substitutes_gate_e(self) -> None:
        self.assertNotIn("LAB_WINDOW_GATE_E", SCRIPT.read_text())

    # ---- interruption
    def test_group_leader_launch_still_restarts(self) -> None:
        # the window leads its own process group, so setsid must fork: the holder pid must still be the real holder
        p = subprocess.Popen(self.base_args(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=self.env,
                             start_new_session=True)
        out, err = p.communicate(timeout=60)
        self.assertEqual(p.returncode, 0, out + err)
        self.assertIn("restarted", out)
        self.assertEqual(int((self.run_dir / "lease.pid").read_text()), int(self.pids.read_text().split()[0]))

    def test_interrupt_in_the_callers_group_does_not_signal_the_caller(self) -> None:
        self.run_interrupt(new_session=False)
        os.kill(os.getpid(), 0)                                    # this test process is in that group and is still here

    def test_interrupt_when_the_window_leads_its_group(self) -> None:
        self.run_interrupt(new_session=True)

    def test_interrupt_during_startup_stops_what_was_launched(self) -> None:
        self.run_interrupt(new_session=False)

    def test_interrupt_before_lease_pid_exists_leaves_no_server(self) -> None:
        # a delay before the real setsid: the interrupt lands while no lease.pid exists; nothing may start afterwards
        p = subprocess.Popen(self.base_args("--health-timeout", "60"), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             env=dict(self.env, FAKE_SETSID_DELAY="2"))
        for _ in range(100):
            if self.run_dir.exists():
                break
            time.sleep(0.05)
        time.sleep(0.4)
        self.assertFalse((self.run_dir / "lease.pid").exists())
        p.send_signal(signal.SIGINT)
        out, err = p.communicate(timeout=60)
        self.assertEqual(p.returncode, 130, out + err)
        time.sleep(3.5)                                  # longer than the injected delay: a surviving launcher would have started
        self.assertNotIn("serve", self.fake_log())
        self.assertFalse(self.exists_matching("serve"))

    def exists_matching(self, word: str) -> bool:
        # Other pytest workers launch their own bc-serve fakes; scan only ours.
        out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
        own_serve = str(self.rel / "radiance_home/bin/bc-serve")
        return any(word in ln and own_serve in ln for ln in out.splitlines())

    def run_interrupt(self, new_session: bool) -> None:
        p = subprocess.Popen(self.base_args("--health-timeout", "60"), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             env=dict(self.env, FAKE_LEASE_DELAY="30"), start_new_session=new_session)
        pidfile = self.run_dir / "lease.pid"
        for _ in range(100):
            if pidfile.exists() and pidfile.read_text().strip():
                break
            time.sleep(0.1)
        holder = int(pidfile.read_text())
        p.send_signal(signal.SIGINT)
        out, err = p.communicate(timeout=60)
        self.assertEqual(p.returncode, 130, out + err)
        self.assertEqual(self.fake_log().count("stop"), 2)          # the window's own stop, then the interrupt's
        time.sleep(0.3)
        with self.assertRaises(ProcessLookupError):
            os.kill(holder, 0)
        self.assertIn("interrupted-during-startup", self.steps())


def tearDownModule() -> None:
    try:
        (ROOT / ".lab-window-test").rmdir()          # the fallback directory, when it was used and is empty
    except OSError:
        pass


if __name__ == "__main__":
    unittest.main()
