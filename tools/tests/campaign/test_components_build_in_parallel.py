"""Independent components build concurrently inside one core budget (runtime_bundle.core_budget / run_components)."""
from __future__ import annotations

import os
import threading
import time
import unittest
from pathlib import Path

from bigcherry.campaign import runtime_bundle as rb
from bigcherry.core import components, process
from bigcherry.core.components import Component, ComponentError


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

    def test_a_name_outside_a_partial_selection_counts_as_built(self):
        self.assertEqual(components.build_order({"c": comp("c", ("gone",))}), [["c"]])


class RunComponentsTests(unittest.TestCase):
    def run_all(self, d, workers, work=lambda n: None, shared=False):
        started, order = [], []
        lock = threading.Lock()
        live = [0]
        peak = [0]

        def build(name, component, shared_jobs):
            with lock:
                started.append(name)
                live[0] += 1
                peak[0] = max(peak[0], live[0])
            try:
                time.sleep(0.05)
                work(name)
            finally:
                with lock:
                    live[0] -= 1
                    order.append(name)

        rb.run_components(d, build, rb.Budget(workers, shared))
        return started, order, peak[0]

    def test_every_independent_component_runs_at_once_up_to_the_budget(self):
        d = declared(*(comp(n) for n in "abcde"))
        _, _, peak = self.run_all(d, 5)
        self.assertEqual(peak, 5)
        _, _, peak = self.run_all(d, 2)
        self.assertEqual(peak, 2)
        _, _, peak = self.run_all(d, 1)
        self.assertEqual(peak, 1)

    def test_a_component_starts_only_after_what_it_names(self):
        d = declared(comp("a"), comp("b", ("a",)), comp("c", ("b",)))
        _, order, peak = self.run_all(d, 3)
        self.assertEqual(order, ["a", "b", "c"])
        self.assertEqual(peak, 1)

    def test_a_failure_starts_nothing_new_and_is_raised_after_the_running_ones_finish(self):
        d = declared(comp("a"), comp("b"), comp("c"), comp("d"))
        started, finished = [], []

        def build(name, component, shared_jobs):
            started.append(name)
            time.sleep(0.1)
            if name == "a":
                raise RuntimeError("a failed")
            finished.append(name)

        with self.assertRaisesRegex(RuntimeError, "a failed"):
            rb.run_components(d, build, rb.Budget(2, False))
        self.assertEqual(sorted(started), ["a", "b"])   # c and d never started
        self.assertEqual(finished, ["b"])               # the running sibling was allowed to finish

    def test_output_lines_of_a_concurrent_build_carry_the_component_name(self):
        seen = {}

        def build(name, component, shared_jobs):
            seen[name] = process.line_prefix.get()

        rb.run_components(declared(comp("a"), comp("b")), build, rb.Budget(2, True))
        self.assertEqual(seen, {"a": "[a] ", "b": "[b] "})
        seen.clear()
        rb.run_components(declared(comp("a")), build, rb.Budget(1, False))
        self.assertEqual(seen, {"a": ""})


class CoreBudgetTests(unittest.TestCase):
    def setUp(self):
        self.saved = {k: os.environ.get(k) for k in ("MAKEFLAGS", "CMAKE_BUILD_PARALLEL_LEVEL")}
        os.environ.pop("MAKEFLAGS", None)
        os.environ.pop("CMAKE_BUILD_PARALLEL_LEVEL", None)

    def tearDown(self):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_without_a_jobserver_ninja_components_build_one_after_another_and_say_so(self):
        import contextlib
        import io
        out = io.StringIO()
        with contextlib.redirect_stdout(out), \
                rb.core_budget(declared(comp("a"), comp("b")), cores=8, version=lambda: "1.11.1") as budget:
            self.assertEqual(budget, rb.Budget(1, False))
            self.assertNotIn("MAKEFLAGS", os.environ)
        self.assertIn("jobserver unavailable, building the 2 components serially: ninja 1.11.1 < 1.13", out.getvalue())

    def test_the_ninja_version_gate(self):
        self.assertFalse(rb.jobserver_supported(None))
        self.assertFalse(rb.jobserver_supported("1.12.1"))
        self.assertTrue(rb.jobserver_supported("1.13.0"))
        self.assertTrue(rb.jobserver_supported("1.13.2.git.kitware.jobserver-pipe-1"))
        self.assertTrue(rb.jobserver_supported("2.0.0"))

    def test_one_dependency_chain_has_nothing_to_overlap(self):
        d = declared(comp("a"), comp("b", ("a",)))
        with rb.core_budget(d, cores=8, version=lambda: "1.13.2.git.kitware.jobserver-pipe-1") as budget:
            self.assertEqual(budget, rb.Budget(1, False))

    def test_the_jobserver_holds_cores_minus_workers_tokens_and_is_gone_afterwards(self):
        d = declared(*(comp(n) for n in "abcde"))
        os.environ["CMAKE_BUILD_PARALLEL_LEVEL"] = "99"   # a -j to ninja would defeat the jobserver
        with rb.core_budget(d, cores=8, version=lambda: "1.13.2.git.kitware.jobserver-pipe-1") as budget:
            self.assertEqual(budget, rb.Budget(5, True))
            flags = os.environ["MAKEFLAGS"]
            self.assertIn("--jobserver-auth=fifo:", flags)
            self.assertNotIn("CMAKE_BUILD_PARALLEL_LEVEL", os.environ)
            fifo = flags.split("fifo:")[1].strip()
            fd = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
            try:
                self.assertEqual(len(os.read(fd, 100)), 3)   # 8 cores - 5 workers; each ninja also owns one job
            finally:
                os.close(fd)
        self.assertNotIn("MAKEFLAGS", os.environ)
        self.assertEqual(os.environ["CMAKE_BUILD_PARALLEL_LEVEL"], "99")
        self.assertFalse(Path(fifo).exists())

    def test_workers_never_exceed_the_cores(self):
        d = declared(*(comp(n) for n in "abcdef"))
        with rb.core_budget(d, cores=3, version=lambda: "1.13.2.git.kitware.jobserver-pipe-1") as budget:
            self.assertEqual(budget, rb.Budget(3, True))

    def test_the_build_command_takes_no_j_when_jobs_are_shared(self):
        from bigcherry.campaign.build import cmake_build_args
        self.assertIn("-j", cmake_build_args(Path("/b")))
        self.assertNotIn("-j", cmake_build_args(Path("/b"), shared_jobs=True))


if __name__ == "__main__":
    unittest.main()
