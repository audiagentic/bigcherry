"""The serving tests a layout change runs (tools/bigcherry/release/layout_tests.py) are the ones that read the layouts."""
import re
import unittest
from pathlib import Path

from bigcherry.release import layout_tests

ROOT = Path(__file__).resolve().parents[3]
CMAKE = (ROOT / "engines/radiance" / layout_tests.COMPONENT / "CMakeLists.txt").read_text(encoding="utf-8")


class LayoutTests(unittest.TestCase):
    def test_every_executable_that_reads_the_layouts_is_labelled(self):
        labelled = set(re.search(r"set\(bc_layout_ctests ([^)]*)\)", CMAKE).group(1).split())
        readers = {name for name, body in re.findall(r"target_compile_definitions\((\w+) PRIVATE([^()]*)\)", re.sub(r"\$<[^>]*>", "", CMAKE))
                   if "BC_TEST_LAYOUTS_DIR" in body}
        self.assertIn("bc_owner_plan_layouts_test", readers)
        last_group = int(re.search(r"foreach\(bc_session_group RANGE 1 (\d+)\)", CMAKE).group(1))
        session_groups = {f"bc_session_test_part{n}" for n in range(1, last_group + 1)}
        session_tests = {"bc_session_host_start_test"} | session_groups
        if "${bc_session_ctests}" in labelled:
            labelled.update(session_groups)
        run_by = {name: {name} for name in readers} | {"bc_session_test": session_tests}
        for name in readers:
            self.assertLessEqual(run_by[name], labelled, name)

    def test_the_runner_builds_and_runs_the_label(self):
        configure, build, run = layout_tests.commands("radiance", *(Path(p) for p in ("/s", "/b", "/clang", "/rocm", "/p")))
        self.assertIn("-DRADIANCE_SRC=/s", configure)
        self.assertIn(f"add_custom_target({build[-1]} DEPENDS ${{bc_layout_ctests}})", CMAKE)
        self.assertIn(f"LABELS {layout_tests.LABEL})", CMAKE)
        self.assertIn("--no-tests=error", run)


if __name__ == "__main__":
    unittest.main()
