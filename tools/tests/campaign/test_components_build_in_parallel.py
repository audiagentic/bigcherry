"""Independent components build concurrently inside one core budget (campaign/component_scheduler.py).

Unit tests drive the scheduler with in-process builds (barriers, never sleeps for ordering); the integration tests at the
end run REAL `cmake --build` / ninja subprocesses and a real FIFO jobserver, and skip only when no ninja >= 1.13 is installed."""
from __future__ import annotations

import contextlib
import io
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))

from bigcherry.campaign import component_scheduler as cs  # noqa: E402
from bigcherry.core import components, process  # noqa: E402
from bigcherry.core.components import Component, ComponentError  # noqa: E402


def comp(name: str, after: tuple[str, ...] = ()) -> Component:
    return Component(name=name, engine="radiance", root=Path(name), targets=("t",), built_against="x",
                     outputs=("o",), settings={}, build_after=after)


def declared(*items: Component) -> dict[str, Component]:
    return {c.name: c for c in items}


class BuildOrderTests(unittest.TestCase):
    def test_independent_components_share_one_wave_and_after_orders_the_rest(self):
        d = declared(comp("a"), comp("b"), comp("c", ("a",)), comp("d", ("c", "b")))
        self.assertEqual(components.build_order(d), [["a", "b"], ["c"], ["d"]])

    def test_a_cycle_is_an_error_at_once(self):
        with self.assertRaisesRegex(ComponentError, "cycle"):
            components.build_order(declared(comp("a", ("b",)), comp("b", ("a",))))

    def test_a_dependency_missing_from_the_selection_is_an_error_not_a_free_pass(self):
        with self.assertRaisesRegex(ComponentError, "not among the components to build"):
            components.build_order({"c": comp("c", ("gone",))})

    def test_a_partial_selection_carries_its_dependencies(self):
        d = declared(comp("a"), comp("b", ("a",)), comp("c", ("b",)), comp("x"))
        self.assertEqual(sorted(components.with_build_dependencies(d, ("c",))), ["a", "b", "c"])
        self.assertEqual(sorted(components.with_build_dependencies(d, ("x",))), ["x"])


class SchedulerTests(unittest.TestCase):
    def test_one_worker_runs_on_the_calling_thread_in_dependency_order_with_no_job_context(self):
        seen = []

        def build(name, component):
            seen.append((name, threading.current_thread() is threading.main_thread(), process.build_job.get()))

        cs.run_components(declared(comp("b", ("a",)), comp("a"), comp("c")), build, cs.SERIAL)
        self.assertEqual([n for n, _, _ in seen], ["a", "c", "b"])
        self.assertTrue(all(main and job is None for _, main, job in seen))

    def test_independent_components_overlap_up_to_the_workers_and_no_further(self):
        for workers in (3, 2):
            d = declared(*(comp(n) for n in "abcde"))
            live, peak, lock = [0], [0], threading.Lock()
            barrier = threading.Barrier(workers, timeout=10)
            first = set()

            def build(name, component):
                with lock:
                    live[0] += 1
                    peak[0] = max(peak[0], live[0])
                    wait_here = len(first) < workers
                    first.add(name)
                try:
                    if wait_here:
                        barrier.wait()      # `workers` builds are inside at once, or the test fails by timeout
                finally:
                    with lock:
                        live[0] -= 1

            cs.run_components(d, build, cs.Budget(workers, {}))
            self.assertEqual(peak[0], workers)

    def test_a_component_starts_only_after_what_it_names(self):
        d = declared(comp("a"), comp("b", ("a",)), comp("c", ("b",)))
        order, lock = [], threading.Lock()

        def build(name, component):
            with lock:
                order.append(name)

        cs.run_components(d, build, cs.Budget(3, {}))
        self.assertEqual(order, ["a", "b", "c"])

    def test_build_subprocesses_get_the_budget_environment_prefix_and_their_own_group(self):
        seen, lock = {}, threading.Lock()

        def build(name, component):
            job = process.build_job.get()
            with lock:
                seen[name] = (job.prefix, job.env, job.group)

        env = {"MAKEFLAGS": " -j8 --jobserver-auth=fifo:/x"}
        cs.run_components(declared(comp("a"), comp("b")), build, cs.Budget(2, env))
        self.assertEqual(seen["a"], ("[a] ", env, True))
        self.assertEqual(seen["b"][0], "[b] ")
        self.assertIsNone(process.build_job.get())      # the main thread's context is untouched

    def test_the_first_failure_in_time_order_is_raised_with_its_component_and_nothing_new_starts(self):
        d = declared(comp("a"), comp("b"), comp("c"), comp("d"))
        started, lock = [], threading.Lock()
        a_failed = threading.Event()

        def build(name, component):
            with lock:
                started.append(name)
            if name == "a":
                a_failed.set()
                raise RuntimeError("a failed")
            a_failed.wait(10)
            time.sleep(0.05)
            raise ValueError("b failed later")

        # b may start before or after a; whichever fails first is the error, and c and d never start
        with self.assertRaises((RuntimeError, ValueError)) as caught:
            cs.run_components(d, build, cs.Budget(2, {}))
        self.assertTrue(any("failed first" in n for n in getattr(caught.exception, "__notes__", [])))
        self.assertLessEqual(len(started), 2)
        self.assertNotIn("d", started)

    def test_sigterm_to_the_driver_cancels_the_build_and_restores_the_handler(self):
        before = signal.getsignal(signal.SIGTERM)
        entered = threading.Event()
        release = threading.Event()

        def build(name, component):
            entered.set()
            release.wait(30)

        def send():
            entered.wait(10)
            os.kill(os.getpid(), signal.SIGTERM)

        threading.Thread(target=send, daemon=True).start()
        started = time.monotonic()
        try:
            with self.assertRaises(BaseException):
                cs.run_components(declared(comp("a"), comp("b")), build, cs.Budget(2, {}))
        finally:
            release.set()
        self.assertLess(time.monotonic() - started, 25)
        self.assertIs(signal.getsignal(signal.SIGTERM), before)


class BudgetTests(unittest.TestCase):
    def plan(self, d, versions, *, cores=8, environ=None):
        said = []
        with tempfile.TemporaryDirectory() as tmp:
            trees = {}
            for n in d:
                trees[n] = Path(tmp) / n
                trees[n].mkdir()
                (trees[n] / "CMakeCache.txt").write_text(f"CMAKE_MAKE_PROGRAM:FILEPATH=/opt/{n}/ninja\n")
            budget, spec = cs.plan_budget(d, trees, cores=cores, environ=environ or {},
                                          version=lambda program: versions.get(program.split("/")[2]), say=said.append)
        return budget, spec, said

    def test_every_trees_own_ninja_must_support_the_jobserver_or_the_build_is_serial_and_says_which(self):
        d = declared(comp("a"), comp("b"))
        budget, spec, said = self.plan(d, {"a": "1.13.2", "b": "1.11.1"})
        self.assertEqual((budget, spec), (cs.SERIAL, None))
        self.assertEqual(len(said), 1)
        self.assertIn("jobserver unavailable", said[0])
        self.assertIn("component b builds with /opt/b/ninja (ninja 1.11.1)", said[0])
        budget, spec, said = self.plan(d, {"a": "1.13.2", "b": None})
        self.assertEqual(budget, cs.SERIAL)
        self.assertIn("version unreadable", said[0])

    def test_all_trees_supporting_it_gives_workers_capped_at_the_cores_and_the_remaining_tokens(self):
        d = declared(*(comp(n) for n in "abcde"))
        budget, spec, said = self.plan(d, {n: "1.13.2" for n in "abcde"}, cores=8)
        self.assertEqual((budget.workers, spec.tokens, said), (5, 3, []))
        budget, spec, _ = self.plan(d, {n: "1.13.2" for n in "abcde"}, cores=3)
        self.assertEqual((budget.workers, spec.tokens), (3, 0))      # workers == cores: no tokens, each ninja's own job

    def test_an_inherited_jobserver_is_never_given_a_second_budget(self):
        d = declared(comp("a"), comp("b"))
        for flags in ("-j4 --jobserver-auth=3,4", "--jobserver-auth=fifo:/tmp/x"):
            budget, spec, said = self.plan(d, {"a": "1.13.2", "b": "1.13.2"}, environ={"MAKEFLAGS": flags})
            self.assertEqual((budget, spec), (cs.SERIAL, None))
            self.assertIn("already runs under a jobserver", said[0])

    def test_nothing_that_can_overlap_is_serial_without_a_message(self):
        budget, spec, said = self.plan(declared(comp("a"), comp("b", ("a",))), {"a": "1.13.2", "b": "1.13.2"})
        self.assertEqual((budget, spec, said), (cs.SERIAL, None, []))

    def test_make_program_is_the_trees_configured_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            x = Path(tmp) / "x"
            x.mkdir()
            (x / "CMakeCache.txt").write_text("CMAKE_MAKE_PROGRAM:FILEPATH=/usr/local/bin/ninja\n")
            self.assertEqual(cs.make_program(x), "/usr/local/bin/ninja")
            self.assertEqual(cs.make_program(Path(tmp) / "y"), "ninja")

    def test_the_ninja_version_gate(self):
        for version, ok in ((None, False), ("1.12.1", False), ("1.13.0", True), ("1.13.2.git.kitware.jobserver-pipe-1", True), ("2.0.0", True)):
            self.assertEqual(cs.jobserver_supported(version), ok, version)


class CoresTests(unittest.TestCase):
    def test_an_explicit_level_wins_then_affinity_limited_by_the_cgroup_quota(self):
        self.assertEqual(cs.effective_cores({"CMAKE_BUILD_PARALLEL_LEVEL": "6"}, affinity=64, quota=2.0), 6)
        self.assertEqual(cs.effective_cores({}, affinity=64, quota=4.0), 4)
        self.assertEqual(cs.effective_cores({}, affinity=64, quota=2.5), 3)
        self.assertEqual(cs.effective_cores({}, affinity=8, quota=32.0), 8)
        self.assertEqual(cs.effective_cores({}, affinity=8, quota=None), 8)

    def test_cgroup_v2_cpu_max_up_the_tree_and_v1_quota_are_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "v2"
            (root / "job" / "leaf").mkdir(parents=True)
            (root / "job" / "cpu.max").write_text("400000 100000\n")
            (root / "job" / "leaf" / "cpu.max").write_text("max 100000\n")
            cg = Path(tmp) / "proc-cgroup"
            cg.write_text("0::/job/leaf\n")
            self.assertEqual(cs._quota_cores(root, cg), 4.0)
            v1 = Path(tmp) / "v1"
            (v1 / "cpu" / "ci").mkdir(parents=True)
            (v1 / "cpu" / "ci" / "cpu.cfs_quota_us").write_text("250000\n")
            (v1 / "cpu" / "ci" / "cpu.cfs_period_us").write_text("100000\n")
            cg1 = Path(tmp) / "proc-cgroup-v1"
            cg1.write_text("4:cpu,cpuacct:/ci\n")
            self.assertEqual(cs._quota_cores(v1, cg1), 2.5)
            cg2 = Path(tmp) / "none"
            cg2.write_text("0::/\n")
            self.assertIsNone(cs._quota_cores(Path(tmp) / "nothing", cg2))


class UndeclaredDependencyGuardTests(unittest.TestCase):
    def test_a_build_tree_naming_an_undeclared_siblings_directory_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trees = {n: root / "components" / n for n in ("a", "b", "c")}
            for t in trees.values():
                t.mkdir(parents=True)
            (trees["a"] / "build.ninja").write_text(f"build x: CUSTOM {trees['b']}/out.so\nbuild y: CUSTOM {trees['c']}/o.so\n")
            (trees["b"] / "build.ninja").write_text(f"build z: CUSTOM {trees['b']}/own.o\n")
            d = declared(comp("a", ("b",)), comp("b"), comp("c"))
            self.assertEqual(cs.undeclared_sibling_references("a", trees["a"], trees, d), ["c"])
            self.assertEqual(cs.undeclared_sibling_references("b", trees["b"], trees, d), [])
            d2 = declared(comp("a", ("b", "c")), comp("b"), comp("c"))
            self.assertEqual(cs.undeclared_sibling_references("a", trees["a"], trees, d2), [])
            d3 = declared(comp("a", ("b",)), comp("b", ("c",)), comp("c"))                             # transitive counts
            self.assertEqual(cs.undeclared_sibling_references("a", trees["a"], trees, d3), [])


class JobServerTests(unittest.TestCase):
    def test_the_fifo_holds_the_tokens_names_the_core_count_and_is_gone_afterwards(self):
        before = os.environ.get("MAKEFLAGS")
        with cs.jobserver(cs.JobServerSpec(3), cs.Budget(5, {}), 8) as budget:
            flags = budget.env["MAKEFLAGS"]
            self.assertIn("-j8", flags)
            fifo = flags.split("fifo:")[1].strip()
            fd = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
            try:
                self.assertEqual(len(os.read(fd, 100)), 3)
            finally:
                os.close(fd)
        self.assertFalse(Path(fifo).exists())
        self.assertEqual(os.environ.get("MAKEFLAGS"), before)       # the process environment is never touched

    def test_the_serial_fallback_says_why(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), tempfile.TemporaryDirectory() as tmp:
            d = declared(comp("a"), comp("b"))
            trees = {n: Path(tmp) / n for n in d}
            for t in trees.values():
                t.mkdir()
                (t / "CMakeCache.txt").write_text("CMAKE_MAKE_PROGRAM:FILEPATH=/nonexistent/ninja\n")
            with cs.component_budget(d, trees, cores=8, environ={}) as budget:
                self.assertEqual(budget, cs.SERIAL)
        self.assertIn("jobserver unavailable", out.getvalue())


def _real_ninja() -> bool:
    exe = shutil.which("ninja")
    return bool(exe and cs.jobserver_supported(cs.program_version(exe)) and shutil.which("cmake"))


@unittest.skipUnless(_real_ninja(), "needs cmake and a ninja >= 1.13 on the PATH (the jobserver client)")
class RealSubprocessTests(unittest.TestCase):
    """Real cmake --build / ninja subprocesses, a real FIFO, real process groups."""

    PROBE = textwrap.dedent('''
        import fcntl, os, sys, time
        counter, out = sys.argv[1], sys.argv[2]
        def bump(delta):
            with open(counter, "a+") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                f.seek(0)
                n, peak = (int(x) for x in (f.read().split() or ["0", "0"]))
                n += delta
                peak = max(peak, n)
                f.seek(0); f.truncate(); f.write(f"{n} {peak}")
        bump(1); time.sleep(0.4); bump(-1)
        open(out, "w").write("x")
        ''')

    def project(self, root: Path, jobs: int, counter: Path, script: Path) -> Path:
        root.mkdir(parents=True)
        lines = ["cmake_minimum_required(VERSION 3.20)", "project(t NONE)"]
        for i in range(jobs):
            lines.append(f'add_custom_command(OUTPUT ${{CMAKE_BINARY_DIR}}/o{i} COMMAND "{sys.executable}" "{script}" "{counter}" ${{CMAKE_BINARY_DIR}}/o{i})')
        outs = " ".join(f"${{CMAKE_BINARY_DIR}}/o{i}" for i in range(jobs))
        lines.append(f"add_custom_target(all_jobs ALL DEPENDS {outs})")
        (root / "CMakeLists.txt").write_text("\n".join(lines) + "\n")
        return root

    def configure(self, src: Path, build: Path) -> None:
        subprocess.run(["cmake", "-S", str(src), "-B", str(build), "-G", "Ninja"], check=True, capture_output=True)

    def run_two_components(self, cores: int, jobs: int) -> int:
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as tmp:
            root = Path(tmp)
            script = root / "probe.py"
            script.write_text(self.PROBE)
            counter = root / "counter"
            counter.write_text("0 0")
            d = declared(comp("a"), comp("b"))
            trees = {}
            for n in d:
                src = self.project(root / f"src-{n}", jobs, counter, script)
                trees[n] = root / f"bld-{n}"
                self.configure(src, trees[n])

            def build(name, component):
                process.run_checked(["cmake", "--build", str(trees[name])], root)

            with contextlib.redirect_stdout(io.StringIO()):
                with cs.component_budget(d, trees, cores=cores, environ={}) as budget:
                    self.assertEqual(budget.workers, 2)
                    self.assertIn("MAKEFLAGS", budget.env)
                    cs.run_components(d, build, budget)
            for n in d:
                self.assertTrue(all((trees[n] / f"o{i}").exists() for i in range(jobs)), n)
            return int(counter.read_text().split()[1])

    def test_simultaneous_jobs_of_two_real_builds_never_exceed_the_cores(self):
        peak = self.run_two_components(cores=4, jobs=10)
        self.assertLessEqual(peak, 4)
        self.assertGreaterEqual(peak, 2)

    def test_workers_equal_to_cores_leaves_no_tokens_and_still_makes_progress(self):
        self.assertEqual(self.run_two_components(cores=2, jobs=3), 2)   # each ninja's own implicit job, nothing in the FIFO

    def test_a_failing_component_ends_the_running_ones_process_group_and_no_descendant_survives(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as tmp:
            root = Path(tmp)
            pidfile = root / "sleeper.pid"
            src = root / "sleep-src"
            src.mkdir()
            (src / "CMakeLists.txt").write_text(textwrap.dedent(f'''
                cmake_minimum_required(VERSION 3.20)
                project(t NONE)
                add_custom_command(OUTPUT ${{CMAKE_BINARY_DIR}}/slow.out COMMAND "{sys.executable}" -c "import os,time;open('{pidfile}','a').write(str(os.getpid())+' ');time.sleep(60)" VERBATIM)
                add_custom_target(slowtgt ALL DEPENDS ${{CMAKE_BINARY_DIR}}/slow.out)
                '''))
            bad = root / "bad-src"
            bad.mkdir()
            (bad / "CMakeLists.txt").write_text(textwrap.dedent(f'''
                cmake_minimum_required(VERSION 3.20)
                project(t NONE)
                add_custom_command(OUTPUT ${{CMAKE_BINARY_DIR}}/boom.out COMMAND "{sys.executable}" -c "import os,sys,time\nwhile not os.path.exists('{pidfile}') or not open('{pidfile}').read().strip(): time.sleep(0.05)\nsys.exit(3)" VERBATIM)
                add_custom_target(boomtgt ALL DEPENDS ${{CMAKE_BINARY_DIR}}/boom.out)
                '''))
            trees = {"slow": root / "bld-slow", "bad": root / "bld-bad"}
            self.configure(src, trees["slow"])
            self.configure(bad, trees["bad"])
            d = declared(comp("slow"), comp("bad"))

            def build(name, component):
                process.run_checked(["cmake", "--build", str(trees[name])], root)

            started = time.monotonic()
            with contextlib.redirect_stdout(io.StringIO()):
                with cs.component_budget(d, trees, cores=4, environ={}) as budget:
                    with self.assertRaises(subprocess.CalledProcessError):
                        cs.run_components(d, build, budget)
            self.assertLess(time.monotonic() - started, 40)
            pid = int(pidfile.read_text())
            time.sleep(0.3)
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)                     # the sleeper under the cancelled build is gone
            self.assertEqual(process.terminate_build_children(0.1), 0)    # nothing is left registered

    def test_sigterm_to_a_real_driver_process_alone_ends_its_builds_and_exits_promptly(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as tmp:
            root = Path(tmp)
            pidfile = root / "sleeper.pid"
            src = root / "src"
            src.mkdir()
            (src / "CMakeLists.txt").write_text(textwrap.dedent(f'''
                cmake_minimum_required(VERSION 3.20)
                project(t NONE)
                add_custom_command(OUTPUT ${{CMAKE_BINARY_DIR}}/slow.out COMMAND "{sys.executable}" -c "import os,time;open('{pidfile}','a').write(str(os.getpid())+' ');time.sleep(60)" VERBATIM)
                add_custom_target(slowtgt ALL DEPENDS ${{CMAKE_BINARY_DIR}}/slow.out)
                '''))
            for n in ("a", "b"):
                self.configure(src, root / f"bld-{n}")
            driver = root / "driver.py"
            driver.write_text(textwrap.dedent(f'''
                import sys
                sys.path.insert(0, {str(REPO / "tools")!r})
                from pathlib import Path
                from bigcherry.campaign import component_scheduler as cs
                from bigcherry.core import process
                from bigcherry.core.components import Component
                def comp(n):
                    return Component(name=n, engine="radiance", root=Path(n), targets=("t",), built_against="x", outputs=("o",), settings={{}})
                d = {{n: comp(n) for n in ("a", "b")}}
                root = Path({str(root)!r})
                trees = {{n: root / ("bld-" + n) for n in d}}
                def build(name, component):
                    process.run_checked(["cmake", "--build", str(trees[name])], root)
                with cs.component_budget(d, trees, cores=4, environ={{}}) as budget:
                    cs.run_components(d, build, budget)
                '''))
            proc = subprocess.Popen([sys.executable, str(driver)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline and not (pidfile.exists() and len(pidfile.read_text().split()) == 2):
                time.sleep(0.1)
            pids = [int(x) for x in pidfile.read_text().split()]
            self.assertEqual(len(pids), 2)
            os.kill(proc.pid, signal.SIGTERM)       # to the driver ONLY, not its group
            started = time.monotonic()
            proc.wait(timeout=60)
            self.assertLess(time.monotonic() - started, 40)
            time.sleep(0.3)
            for pid in pids:
                with self.assertRaises(ProcessLookupError):
                    os.kill(pid, 0)


if __name__ == "__main__":
    unittest.main()
