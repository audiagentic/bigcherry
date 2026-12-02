"""Card-free checks of tools/lab/radiance/lab-window.sh against fake bc-serve, bc-release, agent-lease and gate-e programs:
a failed stop/install/gate/run step ends the window with nothing after it; the previous run directory is renamed, never deleted;
"restarted" needs /health to answer while the holder is alive."""
from __future__ import annotations

import os
import socket
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "tools" / "lab" / "radiance" / "lab-window.sh"

FAKE_SERVE = r'''#!/bin/bash
# fake bc-serve: stop exits $FAKE_STOP_RC; serve answers /health on $FAKE_PORT (or exits at once when FAKE_SERVE_DIES=1)
case "$1" in
  stop) echo stop >> "$FAKE_LOG"; exit "${FAKE_STOP_RC:-0}" ;;
  serve) echo "serve $*" >> "$FAKE_LOG"
         [ "${FAKE_SERVE_DIES:-0}" = 1 ] && exit 3
         exec python3 -c "
import http.server,sys
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(s): s.send_response(200); s.end_headers(); s.wfile.write(b'ok')
    def log_message(*a): pass
http.server.HTTPServer(('127.0.0.1',int(sys.argv[1])),H).serve_forever()" "$FAKE_PORT" ;;
esac
'''
FAKE_LEASE = '#!/bin/bash\nwhile [ "$1" != -- ]; do shift; done; shift; exec "$@"\n'
FAKE_RELEASE = '#!/bin/bash\necho "release $*" >> "$FAKE_LOG"; exit "${FAKE_INSTALL_RC:-0}"\n'


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _exe(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class LabWindowTests(unittest.TestCase):
    def setUp(self) -> None:
        base = os.environ.get("BC_WORK_ROOT") or None
        self.tmp = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(self.tmp.cleanup)
        t = Path(self.tmp.name)
        self.t = t
        self.rel = t / "release"
        _exe(self.rel / "radiance_home/bin/bc-serve", FAKE_SERVE)
        _exe(t / "bin/agent-lease", FAKE_LEASE)
        self.port = _free_port()
        self.cfg = t / "lab.yaml"
        self.cfg.write_text(f"server:\n  host: 127.0.0.1\n  port: {self.port}\n")
        self.log = t / "fake.log"
        self.run_dir = t / "run"
        self.logs = t / "logs"
        self.env = dict(os.environ, ROCM_PATH="/rocm", PATH=f"{t / 'bin'}:{os.environ['PATH']}", FAKE_LOG=str(self.log),
                        FAKE_PORT=str(self.port), LAB_WINDOW_SETTLE="0", LAB_WINDOW_POLL="0.2")

    def run_window(self, *extra: str, **env: str) -> subprocess.CompletedProcess:
        args = ["bash", str(SCRIPT), "--release-root", str(self.rel), "--config", str(self.cfg), "--run-dir", str(self.run_dir),
                "--work-root", str(self.t / "w"), "--model-root", str(self.t / "m"), "--log-dir", str(self.logs),
                "--health-timeout", "20", *extra]
        r = subprocess.run(args, capture_output=True, text=True, timeout=120, env=dict(self.env, **env))
        pid = self.run_dir / "lease.pid"
        if pid.exists():                      # stop the fake server this test started, by its own recorded pid
            try:
                os.kill(int(pid.read_text()), 15)
            except OSError:
                pass
        return r

    def fake_log(self) -> str:
        return self.log.read_text() if self.log.exists() else ""

    def test_parses_and_usage(self) -> None:
        self.assertEqual(subprocess.run(["bash", "-n", str(SCRIPT)]).returncode, 0)
        r = subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True, env=self.env)
        self.assertEqual(r.returncode, 2)
        self.assertIn("lab-window.sh", r.stderr)

    def test_success_archives_previous_run_and_waits_for_health(self) -> None:
        self.run_dir.mkdir()
        (self.run_dir / "old-evidence.txt").write_text("keep me")
        r = self.run_window()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("restarted", r.stdout)
        prev = [p for p in self.t.iterdir() if p.name.startswith("run.prev-")]
        self.assertEqual(len(prev), 1)
        self.assertEqual((prev[0] / "old-evidence.txt").read_text(), "keep me")
        self.assertIn("health=ok", (self.logs / "steps").read_text())

    def test_failed_stop_ends_window_and_keeps_run_dir(self) -> None:
        self.run_dir.mkdir()
        (self.run_dir / "x").write_text("1")
        r = self.run_window(FAKE_STOP_RC="1")
        self.assertEqual(r.returncode, 1)
        self.assertNotIn("serve", self.fake_log())
        self.assertTrue((self.run_dir / "x").exists())
        self.assertIn("NOT restarted", r.stderr)

    def test_failed_install_stops_before_gate_and_start(self) -> None:
        bundle = self.t / "bundle"
        bundle.mkdir()
        (bundle / "a.tar.gz").write_bytes(b"")
        (bundle / "a.receipt.json").write_text("{}")
        r = self.run_window("--install-bundle", str(bundle), "--install-tag", "t", "--install-root", str(self.t / "ir"),
                            "--gate-e", "t", "--gate-e-result", str(self.t / "res"))
        self.assertEqual(r.returncode, 1)
        self.assertNotIn("serve", self.fake_log())
        self.assertNotIn("gate-e", (self.logs / "steps").read_text())

    def test_failed_run_command_ends_window(self) -> None:
        r = self.run_window("--run", "exit 7")
        self.assertEqual(r.returncode, 1)
        self.assertNotIn("serve", self.fake_log())
        self.assertIn("run rc=7", (self.logs / "steps").read_text())

    def test_server_that_dies_is_not_reported_restarted(self) -> None:
        r = self.run_window(FAKE_SERVE_DIES="1")
        self.assertEqual(r.returncode, 1)
        self.assertNotIn("restarted", r.stdout)

    def test_no_restart_leaves_server_down(self) -> None:
        r = self.run_window("--run", "true", "--no-restart")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("serve", self.fake_log())


if __name__ == "__main__":
    unittest.main()
