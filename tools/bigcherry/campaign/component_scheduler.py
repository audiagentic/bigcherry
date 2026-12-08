"""Build independent components concurrently inside one core budget (docs/reference/build/COMPONENT_BUILD.md).

The engine's components are built from their own CMake trees. `component.toml` `[build] after` declares which component's
BUILD must finish before another's starts (configure of every component comes first, so a configure never reads a
sibling's output); everything else may overlap. The overlap is bounded: every ninja draws its jobs from ONE GNU jobserver
(a FIFO announced in MAKEFLAGS of the build subprocesses only), so the whole build runs on the host's effective cores
however many components run.

The shared budget is only used when it provably holds: nothing else already runs a jobserver (an inherited MAKEFLAGS), and
the ninja each build tree will actually run (its CMAKE_MAKE_PROGRAM) is 1.13 or later. Otherwise the components build one
after another on the calling thread exactly as before, and the driver says why."""
from __future__ import annotations

import math
import os
import re
import signal
import subprocess
import tempfile
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

from ..core import components, process

#: seconds the children of a cancelled build get to end after SIGTERM before SIGKILL
CANCEL_GRACE = 10.0


@dataclass(frozen=True)
class Budget:
    """How many components build at once (`workers`) and the environment their build subprocesses get (`env`: the
    jobserver announcement; empty when the build is serial)."""
    workers: int
    env: dict


SERIAL = Budget(1, {})


# --- effective cores ------------------------------------------------------------------------------------------------

def _quota_cores(root: Path = Path("/sys/fs/cgroup"), cgroup_file: Path = Path("/proc/self/cgroup")) -> float | None:
    """The CPU quota of this process's cgroup (the tightest one up the tree), in cores; None when there is none (cgroup v2
    `cpu.max`, else v1 `cpu.cfs_quota_us` / `cpu.cfs_period_us`)."""
    try:
        lines = cgroup_file.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    limits: list[float] = []
    for line in lines:
        _, controllers, rel = (line.split(":", 2) + ["", ""])[:3]
        rel = rel.strip("/")
        chain = [Path(*Path(rel).parts[:i]) for i in range(len(Path(rel).parts), -1, -1)] if rel else [Path()]
        for sub in chain:
            if controllers == "":                                                        # v2 unified hierarchy
                text = _read(root / sub / "cpu.max")
                if text and text.split()[0] != "max":
                    quota, period = text.split()[:2]
                    limits.append(int(quota) / int(period))
            elif "cpu" in controllers.split(","):                                        # v1
                quota, period = _read(root / "cpu" / sub / "cpu.cfs_quota_us"), _read(root / "cpu" / sub / "cpu.cfs_period_us")
                if quota and period and int(quota) > 0:
                    limits.append(int(quota) / int(period))
    return min(limits) if limits else None


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return None


def effective_cores(environ: dict | None = None, *, affinity: int | None = None, quota: float | None = None) -> int:
    """The cores this build may use: an explicit CMAKE_BUILD_PARALLEL_LEVEL, else the scheduler affinity limited by the
    cgroup CPU quota (a container capped at 4 CPUs on a 64-core host gets 4)."""
    environ = os.environ if environ is None else environ
    if environ.get("CMAKE_BUILD_PARALLEL_LEVEL"):
        return max(1, int(environ["CMAKE_BUILD_PARALLEL_LEVEL"]))
    count = affinity if affinity is not None else len(os.sched_getaffinity(0))
    limit = quota if quota is not None else _quota_cores()
    return max(1, min(count, math.ceil(limit)) if limit is not None else count)


# --- ninja ----------------------------------------------------------------------------------------------------------

def jobserver_supported(version: str | None) -> bool:
    """ninja 1.13 and later take jobs from a GNU make jobserver in MAKEFLAGS."""
    match = re.match(r"(\d+)\.(\d+)", version or "")
    return bool(match) and (int(match.group(1)), int(match.group(2))) >= (1, 13)


def make_program(tree: Path) -> str:
    """The ninja a build tree runs: its configured CMAKE_MAKE_PROGRAM, else `ninja` on the PATH."""
    try:
        for line in (tree / "CMakeCache.txt").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("CMAKE_MAKE_PROGRAM:"):
                value = line.split("=", 1)[1].strip()
                if value:
                    return value
    except OSError:
        pass
    return "ninja"


def program_version(program: str) -> str | None:
    try:
        return subprocess.run([program, "--version"], check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def plan_budget(declared: dict[str, components.Component], trees: dict[str, Path], *, cores: int | None = None,
                environ: dict | None = None, version: Callable[[str], str | None] = program_version,
                say: Callable[[str], None] = lambda text: print(text, flush=True)) -> tuple[Budget, "JobServerSpec | None"]:
    """The budget for building `declared` (each component's configured build tree in `trees`): serial unless two
    components can overlap, no jobserver is inherited, and every tree's own ninja supports one. Says why when it falls back."""
    environ = os.environ if environ is None else environ
    available = cores if cores is not None else effective_cores(environ)
    width = max((len(wave) for wave in components.build_order(declared)), default=1)
    workers = max(1, min(width, available))
    if workers == 1:
        return SERIAL, None
    if "jobserver-auth" in (environ.get("MAKEFLAGS", "") + " " + environ.get("MFLAGS", "")):
        say("bigcherry: jobserver unavailable, building the components serially: this build already runs under a jobserver "
            "(MAKEFLAGS names one); a second budget over it would oversubscribe the host")
        return SERIAL, None
    for name in sorted(declared):
        tree = trees.get(name)
        if tree is None:
            continue
        program = make_program(tree)
        found = version(program)
        if not jobserver_supported(found):
            say(f"bigcherry: jobserver unavailable, building the {len(declared)} components serially: component {name} builds "
                f"with {program} ({'ninja ' + found if found else 'version unreadable'}), which is older than 1.13")
            return SERIAL, None
    return Budget(workers, {}), JobServerSpec(available - workers)


@dataclass(frozen=True)
class JobServerSpec:
    tokens: int


@contextmanager
def jobserver(spec: JobServerSpec, budget: Budget, cores: int) -> Iterator[Budget]:
    """A FIFO jobserver holding `spec.tokens` tokens (each ninja also owns one implicit job, so the total is the core count).
    Yields the budget whose `env` announces it; the FIFO and its tokens are gone when the body ends."""
    with tempfile.TemporaryDirectory(prefix="bc-jobserver-") as directory:
        fifo = Path(directory) / "jobs"
        os.mkfifo(fifo)
        fd = os.open(fifo, os.O_RDWR)   # held open: the FIFO lives, and its tokens with it, until the build is over
        try:
            os.write(fd, b"+" * spec.tokens)
            yield Budget(budget.workers, {"MAKEFLAGS": f" -j{cores} --jobserver-auth=fifo:{fifo}"})
        finally:
            os.close(fd)


@contextmanager
def component_budget(declared: dict[str, components.Component], trees: dict[str, Path], **options) -> Iterator[Budget]:
    """plan_budget, then the jobserver when the plan is concurrent: the budget `run_components` takes."""
    cores = options.get("cores")
    budget, spec = plan_budget(declared, trees, **options)
    if spec is None:
        yield budget
        return
    available = cores if cores is not None else effective_cores(options.get("environ"))
    with jobserver(spec, budget, available) as shared:
        yield shared


# --- undeclared dependencies ------------------------------------------------------------------------------------------

def undeclared_sibling_references(name: str, tree: Path, siblings: dict[str, Path],
                                  declared: dict[str, components.Component]) -> list[str]:
    """Sibling components' build directories that `tree`'s build.ninja names although `name` does not declare them (directly
    or through what it declares) in `build.after`: a build that reads a sibling's output without saying so."""
    allowed, todo = set(), list(declared[name].build_after)
    while todo:
        n = todo.pop()
        if n not in allowed:
            allowed.add(n)
            todo.extend(declared[n].build_after)
    try:
        text = (tree / "build.ninja").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return sorted(other for other, path in siblings.items()
                  if other != name and other not in allowed and path != tree and (str(path) + "/") in text)


# --- running ---------------------------------------------------------------------------------------------------------

class _Terminated(BaseException):
    """SIGTERM reached the driver: cancel the build."""


def run_components(declared: dict[str, components.Component], build: Callable[[str, components.Component], None],
                   budget: Budget) -> None:
    """Build every component with `build(name, component)`, a component only after the ones it names in `build.after`.

    One worker: on the calling thread, in dependency order, exactly as a serial driver would (no threads, no process groups).
    More: at most `budget.workers` at a time; each build subprocess leads its own process group, gets the jobserver's
    MAKEFLAGS and prefixes its output lines with `[component] `. The first failure, in time order, cancels the rest: no new
    start, the running builds' process groups are terminated (SIGTERM, then SIGKILL after CANCEL_GRACE) and joined, and that
    first error is raised with the component's name added as a note. SIGINT and SIGTERM to the driver cancel the same way."""
    if budget.workers <= 1:
        for wave in components.build_order(declared):
            for name in wave:
                build(name, declared[name])
        return
    waiting = dict(sorted(declared.items()))
    finished: set[str] = set()
    failures: list[tuple[float, str, BaseException]] = []
    lock = threading.Lock()
    cancelled = threading.Event()

    def job(name: str, component: components.Component) -> None:
        token = process.build_job.set(process.BuildJob(prefix=f"[{name}] ", env=dict(budget.env), group=True))
        try:
            if cancelled.is_set():
                return
            build(name, component)
        except BaseException as error:
            with lock:
                failures.append((time.monotonic(), name, error))
            cancelled.set()
            raise
        finally:
            process.build_job.reset(token)

    previous = None
    in_main = threading.current_thread() is threading.main_thread()
    if in_main:
        def on_term(signum, frame):
            raise _Terminated()
        previous = signal.signal(signal.SIGTERM, on_term)
    pool = ThreadPoolExecutor(max_workers=budget.workers)
    running: dict[Future, str] = {}
    try:
        while (waiting or running) and not cancelled.is_set():
            for name in [n for n, c in waiting.items() if all(a in finished for a in c.build_after)]:
                if len(running) >= budget.workers:
                    break
                running[pool.submit(job, name, waiting.pop(name))] = name
            if not running:
                break
            done, _ = wait(running, timeout=0.5, return_when=FIRST_COMPLETED)
            for future in done:
                name = running.pop(future)
                if future.exception() is None:
                    finished.add(name)
    except BaseException:
        cancelled.set()
        raise
    finally:
        if cancelled.is_set():
            # a job past its cancel check may still be about to start a child: end children until every job has returned
            pool.shutdown(wait=False, cancel_futures=True)
            deadline = time.monotonic() + 2 * CANCEL_GRACE
            while any(not f.done() for f in running) and time.monotonic() < deadline:
                process.terminate_build_children(CANCEL_GRACE)
                wait(list(running), timeout=0.5)
        else:
            pool.shutdown(wait=True)
        if in_main:
            signal.signal(signal.SIGTERM, previous)
    if failures:
        _, name, error = min(failures, key=lambda item: item[0])
        if hasattr(error, "add_note"):
            error.add_note(f"component {name} failed first; the other running component builds were cancelled")
        raise error
