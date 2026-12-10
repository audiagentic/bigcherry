"""One server for one measurement: take the lease, start an arm with the build's bc-serve, hand over the running
server, stop it with `bc-serve stop` and let the lease go.

The lease is `agent-lease acquire ... -- <this command again>`, so it is released however the command ends. The server
is always stopped with bc-serve's own stop, which also restores the power settings it applied; it is never signalled.
"""
from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from ..core import engines
from ..hardware import lease

REEXEC_ENV = "BC_WORKLOAD_UNDER_LEASE"
RUN_SUBDIR = "server"      # bc-serve's run directory inside the measurement's folder: its owner session
STOP_TIMEOUT_S = 600.0


class ServeError(ValueError):
    pass


def run_under_lease(resource: str, ttl: str, purpose: str, wait: bool, argv: list[str]) -> int | None:
    """None when this process already holds the lease; otherwise the exit code of the command run again under it."""
    if lease.held_by_this_process(resource):
        return None
    if os.environ.get(REEXEC_ENV):
        raise ServeError(f"agent-lease ran the command but this process does not hold {resource!r}")
    command = ["agent-lease", "acquire", resource, "--ttl", ttl, "--purpose", purpose, *(["--wait"] if wait else []),
               "--", sys.executable, "-m", "bigcherry", *argv]
    return subprocess.call(command, env={**os.environ, REEXEC_ENV: "1"})


@dataclass(frozen=True)
class Arm:
    build: Path          # holds bin/radiance and radiance_home/bin/bc-serve
    config: str
    native_config: Path
    configs: Path
    model_root: Path
    work_root: Path      # bc-serve's, which holds its named-config store
    allow_power_apply: bool = False

    @property
    def engine_binary(self) -> Path:
        return self.build / "bin" / engines.RADIANCE

    @property
    def bc_serve(self) -> Path:
        return self.build / f"{engines.RADIANCE}_home" / "bin" / "bc-serve"

    def command(self, run_dir: Path) -> list[str]:
        return [str(self.bc_serve), "serve", self.config, "--configs", str(self.configs),
                "--native-config", str(self.native_config), "--model-root", str(self.model_root),
                "--work-root", str(self.work_root), "--engine-binary", str(self.engine_binary),
                "--run-dir", str(run_dir), *(["--allow-power-apply"] if self.allow_power_apply else [])]


def pin_power_profile(native_config: Path, profile: str, dest: Path) -> Path:
    """A copy of the arm's native YAML whose x-bigcherry.power.profile is `profile`.

    The profile otherwise comes from the work root's power-profiles.yaml `default`, so two arms with different work
    roots, or one root edited between runs, differ by power setting. The named profile is resolved from the same file;
    `stock` writes nothing to the cards."""
    import yaml
    doc = yaml.safe_load(native_config.read_text())
    if not isinstance(doc, dict):
        raise ServeError(f"{native_config}: not a mapping")
    section = doc.setdefault("x-bigcherry", {})
    if not isinstance(section, dict):
        raise ServeError(f"{native_config}: x-bigcherry is not a mapping")
    power = section.setdefault("power", {})
    if not isinstance(power, dict):
        raise ServeError(f"{native_config}: x-bigcherry.power is not a mapping")
    power["profile"] = profile
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(yaml.safe_dump(doc, sort_keys=False))
    return dest


def _status(arm: Arm, run_dir: Path) -> str | None:
    done = subprocess.run([str(arm.bc_serve), "status", "--run-dir", str(run_dir), "--json"],
                          capture_output=True, text=True, timeout=60)
    try:
        return json.loads(done.stdout).get("state")
    except (json.JSONDecodeError, AttributeError):
        return None


def _interrupt(signum, _frame):
    raise KeyboardInterrupt(f"signal {signum}")


@contextlib.contextmanager
def served(arm: Arm, folder: Path, *, start_timeout_s: float, poll_s: float = 2.0) -> Iterator[tuple[str, Path]]:
    """(base URL, the running server's manifest)."""
    for path in (arm.bc_serve, arm.engine_binary, arm.native_config):
        if not path.is_file():
            raise ServeError(f"not a file: {path}")
    run_dir = folder / RUN_SUBDIR
    folder.mkdir(parents=True, exist_ok=True)
    previous = signal.signal(signal.SIGTERM, _interrupt)
    try:
        with (folder / "serve.log").open("wb") as log:
            # Its own session: an interrupt of this command must reach bc-serve only as `stop`.
            server = subprocess.Popen(arm.command(run_dir), stdout=log, stderr=subprocess.STDOUT,
                                      start_new_session=True)
            (folder / "serve.pid").write_text(f"{server.pid}\n")
            try:
                deadline = time.monotonic() + start_timeout_s
                while _status(arm, run_dir) != "running":
                    if server.poll() is not None:
                        raise ServeError(f"bc-serve exited {server.returncode} before the server ran; see {log.name}")
                    if time.monotonic() > deadline:
                        raise ServeError(f"the server did not run within {start_timeout_s:.0f} s; see {log.name}")
                    time.sleep(poll_s)
                session = json.loads((run_dir / "session.json").read_text(encoding="utf-8"))
                yield f"http://127.0.0.1:{int(session['port'])}", Path(session["manifest"])
            finally:
                _stop(arm, run_dir, server, folder)
    finally:
        signal.signal(signal.SIGTERM, previous)


def _stop(arm: Arm, run_dir: Path, server: subprocess.Popen, folder: Path) -> None:
    with (folder / "stop.log").open("wb") as log:
        stopped = subprocess.run([str(arm.bc_serve), "stop", "--run-dir", str(run_dir)], stdout=log,
                                 stderr=subprocess.STDOUT, timeout=STOP_TIMEOUT_S).returncode
    try:
        code = server.wait(timeout=STOP_TIMEOUT_S if stopped == 0 else 60)
    except subprocess.TimeoutExpired:
        raise ServeError(f"bc-serve stop exited {stopped} and the server (pid {server.pid}) is still running; "
                         f"stop it with: {arm.bc_serve} stop --run-dir {run_dir}") from None
    # A start that already failed has no session to stop; one that ran must stop cleanly.
    if (stopped or code) and sys.exc_info()[0] is None:
        raise ServeError(f"the server did not stop cleanly: stop exited {stopped}, serve exited {code}")
