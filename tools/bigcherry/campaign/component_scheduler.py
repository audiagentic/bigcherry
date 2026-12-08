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
import shutil
import signal
import sys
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
    """How many components build at once (`workers`), the environment their build subprocesses get (`env`: the jobserver
    announcement; empty when the build is serial), and whether the builds take their jobs from a jobserver (`shared`: ours
    or an inherited one), in which case no `-j` is passed to them."""
    workers: int
    env: dict
    shared: bool = False


SERIAL = Budget(1, {})
INHERITED = Budget(1, {}, True)     # serial, under a jobserver the caller already runs: its budget is preserved


class CleanupFailed(RuntimeError):
    """After a cancel, a worker or a build process group could not be shown to be finished."""


# --- effective cores ------------------------------------------------------------------------------------------------

class CgroupUnrecognised(ValueError):
    """The cgroup CPU limit could not be read in a layout this code understands."""


def _quota_cores(root: Path = Path("/sys/fs/cgroup"), cgroup_file: Path = Path("/proc/self/cgroup")) -> float | None:
    """The CPU quota of this process's cgroup (the tightest one up the tree), in cores; None when there is none (cgroup v2
    `cpu.max`, else v1 `cpu.cfs_quota_us` / `cpu.cfs_period_us`). Raises CgroupUnrecognised for a malformed limit."""
    try:
        lines = cgroup_file.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    limits: list[float] = []

    def ratio(quota: str, period: str, where: Path) -> None:
        try:
            q, per = int(quota), int(period)
        except ValueError:
            raise CgroupUnrecognised(f"{where}: not numbers: {quota!r} {period!r}") from None
        if per <= 0:
            raise CgroupUnrecognised(f"{where}: period {per}")
        if q > 0:
            limits.append(q / per)

    for line in lines:
        _, controllers, rel = (line.split(":", 2) + ["", ""])[:3]
        parts = Path(rel.strip("/")).parts
        chain = [Path(*parts[:i]) for i in range(len(parts), -1, -1)]
        for sub in chain:
            if controllers == "":                                                        # v2 unified hierarchy
                text = _read(root / sub / "cpu.max")
                if text:
                    fields = text.split()
                    if len(fields) != 2:
                        raise CgroupUnrecognised(f"{root / sub / 'cpu.max'}: {text!r}")
                    if fields[0] != "max":
                        ratio(fields[0], fields[1], root / sub / "cpu.max")
            elif "cpu" in controllers.split(","):                                        # v1
                quota, period = _read(root / "cpu" / sub / "cpu.cfs_quota_us"), _read(root / "cpu" / sub / "cpu.cfs_period_us")
                if quota and period:
                    ratio(quota, period, root / "cpu" / sub)
    return min(limits) if limits else None


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return None


def effective_cores(environ: dict | None = None, *, affinity: int | None = None, quota: float | None = None,
                    say: Callable[[str], None] = lambda text: print(text, flush=True)) -> int:
    """The cores this build may use: an explicit CMAKE_BUILD_PARALLEL_LEVEL, else the scheduler affinity limited by the
    cgroup CPU quota (a container capped at 4 CPUs on a 64-core host gets 4). A cgroup layout this code does not recognise
    is said aloud and the affinity count is used."""
    environ = os.environ if environ is None else environ
    if environ.get("CMAKE_BUILD_PARALLEL_LEVEL"):
        return max(1, int(environ["CMAKE_BUILD_PARALLEL_LEVEL"]))
    count = affinity if affinity is not None else len(os.sched_getaffinity(0))
    limit = quota
    if limit is None:
        try:
            limit = _quota_cores()
        except CgroupUnrecognised as problem:
            say(f"bigcherry: cgroup CPU limit not understood ({problem}); using the {count} cores of the CPU affinity")
    return max(1, min(count, math.ceil(limit)) if limit is not None else count)


# --- ninja ----------------------------------------------------------------------------------------------------------

def jobserver_supported(version: str | None) -> bool:
    """ninja 1.13 and later take jobs from a GNU make jobserver in MAKEFLAGS."""
    match = re.match(r"(\d+)\.(\d+)", version or "")
    return bool(match) and (int(match.group(1)), int(match.group(2))) >= (1, 13)


def inspect_tree(tree: Path | None) -> tuple[str | None, str]:
    """(the ninja a build tree runs, "") or (None, why the tree cannot be vouched for): it must have a readable CMakeCache.txt
    whose generator is Ninja and which names its CMAKE_MAKE_PROGRAM."""
    if tree is None:
        return None, "no build tree is known for it"
    try:
        lines = (tree / "CMakeCache.txt").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as problem:
        return None, f"its CMakeCache.txt is unreadable ({problem.strerror or problem})"
    values = {}
    for line in lines:
        key, _, rest = line.partition(":")
        if key in ("CMAKE_GENERATOR", "CMAKE_MAKE_PROGRAM"):
            values[key] = rest.split("=", 1)[1].strip() if "=" in rest else ""
    if values.get("CMAKE_GENERATOR") != "Ninja":
        return None, f"its generator is {values.get('CMAKE_GENERATOR') or 'not recorded'}, not Ninja"
    if not values.get("CMAKE_MAKE_PROGRAM"):
        return None, "its cache names no CMAKE_MAKE_PROGRAM"
    return values["CMAKE_MAKE_PROGRAM"], ""


def program_version(program: str) -> str | None:
    try:
        return subprocess.run([program, "--version"], check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def precheck(declared: dict[str, components.Component], *, cores: int | None = None, environ: dict | None = None,
             version: Callable[[str], str | None] = program_version,
             say: Callable[[str], None] = lambda text: print(text, flush=True)) -> Budget | None:
    """Decide BEFORE any configure whether concurrent component builds are possible at all: None when they might be (the per-tree
    check in plan_budget then has the last word), else the classic serial Budget to run with (per component: configure, build,
    next), saying why when concurrency was possible in principle: an inherited jobserver (kept, INHERITED), or a ninja older than 1.13 on the PATH."""
    environ = os.environ if environ is None else environ
    available = cores if cores is not None else effective_cores(environ, say=say)
    width = max((len(wave) for wave in components.build_order(declared)), default=1)
    if max(1, min(width, available)) == 1:
        return INHERITED if "jobserver" in (environ.get("MAKEFLAGS", "") + " " + environ.get("MFLAGS", "")) else SERIAL
    if "jobserver" in (environ.get("MAKEFLAGS", "") + " " + environ.get("MFLAGS", "")):
        say("bigcherry: jobserver unavailable, building the components serially: this build already runs under a jobserver "
            "(MAKEFLAGS names one); its budget is kept and no second one is created")
        return INHERITED
    found = version("ninja")
    if not jobserver_supported(found):
        say(f"bigcherry: jobserver unavailable, building the {len(declared)} components serially: ninja on the PATH is "
            f"{'ninja ' + found if found else 'unreadable'}, older than 1.13")
        return SERIAL
    return None


@contextmanager
def parallel_level_neutral(budget: Budget) -> Iterator[None]:
    """Under an inherited jobserver, hide CMAKE_BUILD_PARALLEL_LEVEL from the builds: it would make cmake pass -j and override the parent's budget."""
    saved = os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL")
    if budget.shared and not budget.env and saved is not None:
        del os.environ["CMAKE_BUILD_PARALLEL_LEVEL"]
    try:
        yield
    finally:
        if saved is not None:
            os.environ["CMAKE_BUILD_PARALLEL_LEVEL"] = saved


def plan_budget(declared: dict[str, components.Component], trees: dict[str, Path], *, cores: int | None = None,
                environ: dict | None = None, version: Callable[[str], str | None] = program_version,
                say: Callable[[str], None] = lambda text: print(text, flush=True)) -> tuple[Budget, "JobServerSpec | None"]:
    """The budget for building `declared` (each component's configured build tree in `trees`): serial unless two
    components can overlap and EVERY participating component can be vouched for: no jobserver inherited, a readable Ninja
    build tree, and a ninja of 1.13 or later. Anything unproven is a loud serial fallback naming the component."""
    environ = os.environ if environ is None else environ
    available = cores if cores is not None else effective_cores(environ, say=say)
    width = max((len(wave) for wave in components.build_order(declared)), default=1)
    workers = max(1, min(width, available))
    if "jobserver" in (environ.get("MAKEFLAGS", "") + " " + environ.get("MFLAGS", "")):
        if workers > 1:
            say("bigcherry: jobserver unavailable, building the components serially: this build already runs under a jobserver "
                "(MAKEFLAGS names one); its budget is kept and no second one is created")
        return INHERITED, None
    if workers == 1:
        return SERIAL, None
    for name in sorted(declared):
        program, why = inspect_tree(trees.get(name))
        if program is None:
            say(f"bigcherry: jobserver unavailable, building the {len(declared)} components serially: component {name}: {why}")
            return SERIAL, None
        found = version(program)
        if not jobserver_supported(found):
            say(f"bigcherry: jobserver unavailable, building the {len(declared)} components serially: component {name} builds "
                f"with {program} ({'ninja ' + found if found else 'version unreadable'}), which is older than 1.13")
            return SERIAL, None
    return Budget(workers, {}, True), JobServerSpec(available - workers)


@dataclass(frozen=True)
class JobServerSpec:
    tokens: int


@contextmanager
def jobserver(spec: JobServerSpec, budget: Budget, cores: int) -> Iterator[Budget]:
    """A FIFO jobserver holding the `spec.tokens` tokens that fit (each ninja also owns one implicit job, so the total is the core count).
    Yields the budget whose `env` announces it, neutralising CMAKE_BUILD_PARALLEL_LEVEL for the builds; the FIFO and its tokens are
    gone when the body ends, except after a CleanupFailed: a worker may still be using it, so it is left in place. The FIFO is filled
    without ever blocking: if the pipe holds fewer tokens than asked, the budget is that much smaller (never larger)."""
    directory = tempfile.mkdtemp(prefix="bc-jobserver-")
    fd = -1
    try:
        fifo = Path(directory) / "jobs"
        os.mkfifo(fifo)
        fd = os.open(fifo, os.O_RDWR | os.O_NONBLOCK)   # held open: the FIFO lives, and its tokens with it, until the build is over
        written = 0
        while written < spec.tokens:
            try:
                n = os.write(fd, b"+" * min(4096, spec.tokens - written))
            except BlockingIOError:
                break                                     # the pipe is full: fewer tokens than asked, not a hang
            written += n
        total = written + budget.workers                  # the real job count: tokens plus one implicit job per ninja
        env = {"MAKEFLAGS": f" -j{total} --jobserver-auth=fifo:{fifo}", "CMAKE_BUILD_PARALLEL_LEVEL": None}
        yield Budget(budget.workers, env, True)
    except CleanupFailed:
        raise
    except BaseException:
        if fd >= 0:
            os.close(fd)
        shutil.rmtree(directory, ignore_errors=True)
        raise
    else:
        os.close(fd)
        shutil.rmtree(directory, ignore_errors=True)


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
    build or retry starts, the running builds' process groups are ended (SIGTERM, then SIGKILL after CANCEL_GRACE) until
    every group is empty, every worker has returned, and only then is that first error raised with the component's name
    added as a note. If that cannot be shown within the deadline CleanupFailed is raised instead and the jobserver is left
    in place. SIGINT and SIGTERM to the driver cancel the same way."""
    if budget.workers <= 1:
        for wave in components.build_order(declared):
            for name in wave:
                build(name, declared[name])
        return
    waiting = dict(sorted(declared.items()))
    finished: set[str] = set()
    failures: list[tuple[float, str, BaseException]] = []
    lock = threading.Lock()
    scope = process.BuildScope()
    running: dict[Future, str] = {}
    active: set[str] = set()      # every worker inside job(), whether or not its future has been recorded yet

    def job(name: str, component: components.Component) -> None:
        token = process.build_job.set(process.BuildJob(scope, prefix=f"[{name}] ", env=dict(budget.env)))
        with lock:
            active.add(name)
        try:
            if scope.cancelled:
                return
            build(name, component)
        except process.BuildCancelled:
            raise
        except BaseException as error:
            with lock:
                failures.append((time.monotonic(), name, error))
            scope.cancel()
            raise
        finally:
            process.build_job.reset(token)
            with lock:
                active.discard(name)

    in_main = threading.current_thread() is threading.main_thread()
    previous = None
    pool = ThreadPoolExecutor(max_workers=budget.workers)
    try:
        if in_main:
            def on_term(signum, frame):
                raise _Terminated()
            previous = signal.signal(signal.SIGTERM, on_term)
        try:
            while (waiting or running) and not scope.cancelled:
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
        finally:
            if scope.cancelled or sys.exc_info()[0] is not None:
                scope.cancel()
                pool.shutdown(wait=False, cancel_futures=True)
                clean = scope.sweep(CANCEL_GRACE)
                deadline = time.monotonic() + 2 * CANCEL_GRACE
                while active and time.monotonic() < deadline:
                    time.sleep(0.05)
                second = scope.sweep(1.0)                  # a worker that was between launches has now returned
                clean = clean and second
                with lock:
                    pending = sorted(active)
                if pending or not clean:
                    raise CleanupFailed(
                        f"cancellation cleanup failed: {len(pending)} worker(s) still running, build process groups "
                        f"{'empty' if clean else 'not empty'}; the jobserver is left in place")
            else:
                pool.shutdown(wait=True)
                left = scope.survivors()
                if left:
                    # same invariant as a cancel: a finished build leaves no process behind; end them, and never destroy the jobserver under them
                    emptied = scope.sweep(CANCEL_GRACE)
                    message = f"component build(s) {', '.join(left)} left running descendants after finishing"
                    raise (RuntimeError(message) if emptied else CleanupFailed(message + "; they could not be ended; the jobserver is left in place"))
    finally:
        if in_main and previous is not None:
            signal.signal(signal.SIGTERM, previous)
    if failures:
        _, name, error = min(failures, key=lambda item: item[0])
        if hasattr(error, "add_note"):
            error.add_note(f"component {name} failed first; the other running component builds were cancelled")
        raise error
