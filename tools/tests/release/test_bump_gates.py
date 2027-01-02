"""MEN10 step f: per-engine bump and audit gates, and radiance's component gate."""

from __future__ import annotations

import dataclasses
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bigcherry.campaign import runtime_bundle
from bigcherry.core import components, engines, paths
from bigcherry.core import config as campaign_config
from bigcherry.core.context import ProjectContext
from bigcherry.engine_adapters import BumpCheck, BumpCheckError, adapter, radiance_bump
from bigcherry.engine_adapters.radiance import RadianceAdapter
from bigcherry.release import pin_bump
from bigcherry.source import audit as source_audit

PLATFORM = "linux-radiance"
LAYOUT = 0x1234abcd5678ef90
FAKE_HOST = {"RADIANCE_HOST_CC": "/fake/gcc-14", "RADIANCE_HOST_CXX": "/fake/g++-14"}
HEADER = "#pragma once\n#define RAD_ABI_VERSION 7u\n"


def _tmp(case: unittest.TestCase) -> Path:
    root = Path(tempfile.mkdtemp())
    case.addCleanup(lambda: shutil.rmtree(root, ignore_errors=True))
    return root


class AdapterDispatchTests(unittest.TestCase):
    def test_llamacpp_keeps_the_ggml_cuda_gate_and_audit(self):
        context = ProjectContext.resolve(engine="llamacpp")
        (check,) = adapter("llamacpp").compile_checks(
            context, Path("/src"), Path("/work"), platform_name=None)
        self.assertEqual((check.id, check.failure_code, check.tools, check.patch_attributed),
                         ("ggml-cuda-contracts", "SOURCE_COMPILE_FAILED", ("clang++",), True))
        self.assertEqual(adapter("llamacpp").audit_checks(context), (source_audit.check_ggml_cuda_tree,))

    def test_radiance_declares_the_component_gate_and_its_own_audit(self):
        context = ProjectContext.resolve(engine="radiance")
        with patch.dict(os.environ, FAKE_HOST):
            checks = adapter("radiance").compile_checks(context, Path("/src"), Path("/work"), platform_name=PLATFORM)
        self.assertEqual([c.id for c in checks], ["composition-anchors", "composition-syntax", "components-build",
                                                  "component-plugin-abi", "component-tests"])
        self.assertEqual([c.failure_code for c in checks],
                         ["NATIVE_REWRITE_DRIFT", "COMPOSITION_COMPILE_FAILED", "COMPONENT_BUILD_FAILED", "PLUGIN_ABI_MISMATCH",
                          "COMPONENT_TEST_FAILED"])
        self.assertEqual([c.__name__ for c in adapter("radiance").audit_checks(context)],
                         ["check_overlay_sync", "check_patch_state", "check_components"])

    def test_libr3moe_declares_its_offline_tests_and_targets(self):
        libr3moe = components.load_all(paths.REPO_ROOT, engines.RADIANCE)["libr3moe"]
        self.assertEqual(libr3moe.test_targets, ("r3_moe_mailbox_lifetime_test", "r3_moe_factory_bind_test"))
        self.assertEqual(libr3moe.engine_targets, ("libr3moe", "libr3moe_gfx11"))

    def test_moe_remote_declares_its_offline_tests(self):
        moe_remote = components.load_all(paths.REPO_ROOT, engines.RADIANCE)["moe-remote"]
        self.assertEqual(moe_remote.test_targets, (
            "r3_native_prequeue_contract_test", "r3_rank_launch_test", "r3_hook_identity_test", "r3_layer_map_wait_test", "r3_bootstrap_timing_test", "r3_helper_registration_test", "r3_hook_retire_test", "r3_generation_close_test", "r3_mailbox_trace_test", "r3_topology_v26_test", "r3_worker_topology_v26_test", "r3_v26_gpu_contract_test", "r3_moe_shm_test", "r3_moe_backend_test", "r3_worker_share_test", "r3_worker_heat_test", "r3_heat_source_test", "r3_policy_input_test", "r3_policy_live_test", "r3_policy_config_test", "r3_policy_driver_test", "r3_policy_effect_test", "r3_service_stats_test", "r3_policy_measure_test", "r3_policy_replay_test",
            "r3_moe_epoch_test", "r3_combine_f16_test", "r3_combine_pool_test",
            "r3_admission_ledger_test", "r3_mailbox_completion_test", "r3_owner_generation_test",
            "r3_f3_route_contract_test", "r3_f3_completion_contract_test", "r3_f3_ticket_contract_test", "r3_f3_cancel_contract_test",
            "r3_expert_reader_test", "r3_worker_slot_pool_test", "r3_worker_stop_cause_test", "r3_worker_runner_state_test", "r3_lane_stall_test", "r3_lane_reload_test", "r3_lane_in_use_test", "r3_replay_bootstrap_test", "r3_combine_epoch_test",
            "r3_forced_move_test", "r3_segment_version_test", "r3_helper_settings_test", "r3_helper_plugin_config_test", "r3_expert_runners_test", "r3_helper_plugin_set_test", "r3_policy_calibration_test", "r3_policy_derive_test", "r3_policy_probe_test", "r3_replay_memory_test",
            "r3_tp_exactly_once_test", "r3_worker_footprint_test", "r3_credited_heat_source_test", "r3_credited_heat_ring_test", "r3_native_helper_executor_iqr_test", "r3_native_helper_iqr_select_test", "r3_native_helper_iqr_declare_test", "r3_native_helper_mx_declare_test", "r3_native_helper_w4_declare_test", "r3_weight_footprint_test"))
        # registered with CTest but GPU-only: never declared, so the card-free run never selects them
        for gpu_only in ("r3_route_compact_test", "r3_ticket_replay_test"):
            self.assertNotIn(gpu_only, moe_remote.test_targets)


class AbiHeaderTests(unittest.TestCase):
    def source(self, text: str | None) -> Path:
        root = _tmp(self)
        if text is not None:
            (root / "abi").mkdir()
            (root / "abi" / "rad_abi.h").write_text(text, encoding="utf-8")
        return root

    def test_reads_define_and_constant_forms(self):
        self.assertEqual(radiance_bump.expected_abi_version(self.source(HEADER)), 7)
        self.assertEqual(radiance_bump.expected_abi_version(self.source("enum { RAD_ABI_VERSION = 12 };\n")), 12)

    def test_missing_or_unparseable_header_fails_cleanly(self):
        with self.assertRaises(BumpCheckError):
            radiance_bump.expected_abi_version(self.source(None))
        with self.assertRaises(BumpCheckError):
            radiance_bump.expected_abi_version(self.source("#define RAD_ABI_VERSION RAD_V\n"))


class ComponentGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = _tmp(self)
        self.source = self.tmp / "src"
        (self.source / "abi").mkdir(parents=True)
        (self.source / "abi" / "rad_abi.h").write_text(HEADER, encoding="utf-8")
        self.work = self.tmp / "work"
        self.calls: list[list[str]] = []
        self.failing: str | None = None
        self.unregistered: set[str] = set()   # declared test targets the fake ctest has no test for
        self.extra: dict[str, dict[str, list[str]]] = {}   # further registered tests (name -> labels) by component
        self.context = ProjectContext.resolve(engine="radiance")
        self.report = self.tmp / "rebase-recipe.json"
        self.report.write_text(json.dumps({"selector": {"patch_ids": []}}), encoding="utf-8")
        # The selected ROCm SDK: a fake root carrying every path the engine pins (engine.toml build.rocm-paths).
        self.rocm = self.tmp / "rocm-sdk"
        for _, relative in engines.load(paths.REPO_ROOT, "radiance").rocm_paths:
            (self.rocm / relative).parent.mkdir(parents=True, exist_ok=True)
            (self.rocm / relative).write_bytes(b"")
        (self.rocm / ".info").mkdir()
        (self.rocm / ".info" / "version").write_text("7.2.4\n", encoding="utf-8")
        real_platform = radiance_bump._build_platform

        def platform_with_the_fake_sdk(engine, platform_name):
            return dataclasses.replace(real_platform(engine, platform_name), sdk="7.2", sdk_root=str(self.rocm))

        sdk_patch = patch.object(radiance_bump, "_build_platform", side_effect=platform_with_the_fake_sdk)
        sdk_patch.start()
        self.addCleanup(sdk_patch.stop)

    def runner(self, argv: list[str], cwd: Path) -> None:
        """A fake cmake/ctest: records the call and lays down what a build would produce."""
        self.calls.append(list(argv))
        if self.failing and argv[0] == self.failing:
            raise subprocess.CalledProcessError(2, argv)
        if argv[:2] == ["cmake", "--build"]:
            tree = Path(argv[2])
            tree.mkdir(parents=True, exist_ok=True)
            if tree.parent.name == "components":
                for component in components.load_all(paths.REPO_ROOT, "radiance").values():
                    for output in component.outputs:
                        target = (tree / "radiance_home" / output
                                  if output.startswith("kernels/")
                                  else tree / output)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(b"x")
            else:
                home = tree / "radiance_home"
                for directory in radiance_bump.PLUGIN_DIRS:
                    (home / directory).mkdir(parents=True, exist_ok=True)
                loaded = components.load_all(paths.REPO_ROOT, "radiance")
                for output in (*loaded["moe-remote"].outputs, *loaded["libr3moe"].outputs):
                    (home / output).parent.mkdir(parents=True, exist_ok=True)
                    (home / output).write_bytes(b"x")
                (home / "kernels" / "libr4d.so").write_bytes(b"x")
                (home / "architectures" / "qwen.so").write_bytes(b"x")
                (home / "quantizers" / "q4.so").write_bytes(b"x")

    def lister(self, tree: Path, cwd: Path) -> dict[str, list[str]]:
        """A fake `ctest --show-only=json-v1`: the component's declared tests (unless withheld), moe-remote's two
        GPU tests labelled gpu, as its CMakeLists registers them, and any extra a test adds."""
        self.calls.append(["ctest-list", str(tree)])
        if tree.parent.name == "components":
            name = tree.name
            declared = runtime_bundle.components.load_all(paths.REPO_ROOT, "radiance")[name].test_targets
            return {t: [] for t in declared if t not in self.unregistered} | self.extra.get(name, {})
        # One engine tree holds the tests of every component with engine targets, each labelled with its own.
        listed = {}
        for name, component in runtime_bundle.components.load_all(paths.REPO_ROOT, "radiance").items():
            if not component.engine_targets:
                continue
            tests = {t: [] for t in component.test_targets if t not in self.unregistered}
            if name == "moe-remote":
                tests.update({"r3_route_compact_test": ["gpu"], "r3_ticket_replay_test": ["gpu"]})
            tests.update(self.extra.get(name, {}))
            listed.update({t: [*labels, f"component-{name}"] for t, labels in tests.items()})
        return listed

    def with_targets(self, component: str, targets: tuple[str, ...]):
        """Patch the loaded declaration of `component` to declare `targets`."""
        real = components.load_all(paths.REPO_ROOT, "radiance")
        real[component] = dataclasses.replace(real[component], test_targets=targets)
        return patch.object(runtime_bundle.components, "load_all", return_value=real)

    def checks(self, abi: int = 7, layouts: dict[str, int | None] | None = None, canonical_build=None):
        """`layouts` overrides the layout fingerprint a named plugin reports (None: no export); the rest report LAYOUT."""
        layouts = layouts or {}
        with patch.dict(os.environ, FAKE_HOST):
            return {c.id: c for c in radiance_bump.compile_checks(
                self.context, self.source, self.work, platform_name=PLATFORM, runner=self.runner,
                abi_reader=lambda so: (abi, layouts.get(so.name, LAYOUT)), lister=self.lister,
                canonical_build=canonical_build)
                    if not c.id.startswith("composition-")}   # those two have their own fixtures (patch/test_bump_composition_gates.py)

    def run_phase(self, checks):
        with (
            patch.object(RadianceAdapter, "compile_checks", return_value=tuple(checks)),
            patch.object(pin_bump.shutil, "which", return_value="/usr/bin/tool"),
            patch.object(pin_bump, "_compile_tree_oid", return_value="oid"),
        ):
            return pin_bump.run_phase_compile(engine="radiance", vendor_root=self.source, workdir=self.work,
                                              recipe_report_path=self.report, target_ref="v1.4.0", platform_name=PLATFORM)

    def test_a_selected_sdk_without_a_pinned_path_fails_before_configure(self):
        (self.rocm / "lib" / "libhsa-runtime64.so").unlink()
        problems = self.checks()["components-build"].run()
        self.assertEqual(len(problems), 1)
        self.assertIn("lib/libhsa-runtime64.so", problems[0])
        self.assertEqual(self.calls, [])

    def test_build_then_abi_then_tests_pass(self):
        checks = self.checks()
        self.assertEqual(checks["components-build"].run(), [])
        self.assertEqual(checks["component-plugin-abi"].run(), [])
        self.assertEqual(checks["component-tests"].run(), [])
        self.assertIn(["cmake", "-S"], [call[:2] for call in self.calls])
        self.assertIn(["ctest", "--test-dir"], [call[:2] for call in self.calls])
        self.assertTrue(any("--target" in call and "r3_moe_shm_test" in call for call in self.calls))
        self.assertEqual(self.run_phase(checks.values()), "oid")

    def test_canonical_runtime_is_checked_without_a_second_build(self):
        # Build once with the existing fake runner, then make that runtime the canonical artifact.
        self.assertEqual(self.checks()["components-build"].run(), [])
        canonical = self.work / "radiance-build"
        self.calls.clear()
        requests = []
        def provide():
            requests.append(canonical)
            return canonical
        checks = self.checks(canonical_build=provide)
        self.assertEqual(requests, [])
        self.assertEqual(checks["components-build"].run(), [])
        self.assertEqual(checks["component-plugin-abi"].run(), [])
        self.assertEqual(checks["component-tests"].run(), [])
        self.assertEqual(requests, [canonical])
        self.assertFalse(any(c[:2] == ["cmake", "-S"] for c in self.calls))
        self.assertTrue(all("--target" in c for c in self.calls if c[:2] == ["cmake", "--build"]))
        self.assertTrue(all(str(canonical) in " ".join(c) for c in self.calls))
        bad = self.checks(abi=6, canonical_build=provide)
        self.assertEqual(bad["components-build"].run(), [])
        self.assertTrue(bad["component-plugin-abi"].run())

    def test_missing_canonical_runtime_fails_the_build_gate(self):
        checks = self.checks(canonical_build=lambda: self.tmp / "absent")
        self.assertIn("no runtime home", checks["components-build"].run()[0])
        self.assertEqual(self.calls, [])

    def test_engine_build_honours_the_inherited_parallel_level(self):
        # BU02/RV4231: the bump adapter's own engine build goes through cmake_build_args, so a bare -j
        # is kept only when no CMAKE_BUILD_PARALLEL_LEVEL is inherited, and dropped when one is set
        # (Ninja then honours the cap). The build dir, working directory and no-target order are unchanged.
        # The cap is read by cmake_build_args at build() time (not at check-construction time), so the
        # environment must be pinned for the duration of the .run() call below.
        engine_build_dir = self.work / "radiance-build"
        saved = os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL")
        real_runner = self.runner
        recorded = []

        def record(argv, cwd):
            recorded.append((list(argv), cwd))
            return real_runner(argv, cwd)

        try:
            with patch.object(self, "runner", side_effect=record):
                for cap in (None, "2", "6"):
                    with self.subTest(cap=cap):
                        if cap is None:
                            os.environ.pop("CMAKE_BUILD_PARALLEL_LEVEL", None)
                        else:
                            os.environ["CMAKE_BUILD_PARALLEL_LEVEL"] = cap
                        self.calls.clear()
                        recorded.clear()
                        checks = self.checks()
                        self.assertEqual(checks["components-build"].run(), [])
                        # The engine build follows configure, before the runtime-target build
                        # in the same directory. Pin its position as well as its arguments.
                        expected = ["cmake", "--build", str(engine_build_dir)]
                        if cap is None:
                            expected.append("-j")
                        self.assertEqual(recorded[1], (expected, self.source))
        finally:
            if saved is None:
                os.environ.pop("CMAKE_BUILD_PARALLEL_LEVEL", None)
            else:
                os.environ["CMAKE_BUILD_PARALLEL_LEVEL"] = saved

    def test_configure_uses_the_build_platforms_compilers_options_and_targets(self):
        checks = self.checks()
        self.assertEqual(checks["components-build"].run(), [])
        configure = self.calls[0]
        self.assertEqual(configure[:2], ["cmake", "-S"])
        # compilers resolved from the (fake) host environment, the platform's options, targets unioned with the components'
        self.assertIn("-DCMAKE_C_COMPILER=/fake/gcc-14", configure)
        self.assertIn("-DCMAKE_CXX_COMPILER=/fake/g++-14", configure)
        self.assertIn("-DRAD_BUILD_TESTS=OFF", configure)
        self.assertIn("-DRAD_GPU_TARGETS=gfx1030;gfx1100;gfx1201", configure)
        self.assertIn("-DCMAKE_BUILD_TYPE=Release", configure)
        # the components are built with the same compilers
        component_configures = [c for c in self.calls[1:] if c[:2] == ["cmake", "-S"]]
        self.assertTrue(component_configures)
        self.assertTrue(all("-DCMAKE_CXX_COMPILER=/fake/g++-14" in c for c in component_configures))
        # the engine and every component find ROCm only in the selected SDK, never through /opt/rocm or $ROCM_PATH
        root = self.rocm.resolve().as_posix()
        for argv in (configure, *component_configures):
            for pinned in ("RAD_HIPCC", "CMAKE_HIP_COMPILER", "RAD_HIP_RUNTIME", "RAD_HSA_RUNTIME"):
                values = [a.split("=", 1)[1] for a in argv if a.startswith(f"-D{pinned}=")]
                self.assertEqual(len(values), 1, (pinned, argv))
                self.assertTrue(values[0].startswith(root + "/"), (pinned, values[0]))
        self.assertIn(f"-DRAD_HIP_RUNTIME={root}/lib/libamdhip64.so", configure)
        # RAD18: each component's own separate cmake configure must also get the platform's compiler-launcher
        # options (the bc-ccache launcher) -- without this, a declared component never got ccache at all and recompiled
        # from scratch on every single build regardless of whether its source actually changed.
        self.assertTrue(all(any(a.startswith("-DCMAKE_CXX_COMPILER_LAUNCHER=") and a.endswith("/tools/bigcherry/bin/bc-ccache") for a in c) for c in component_configures))
        self.assertTrue(all(any(a.startswith("-DCMAKE_C_COMPILER_LAUNCHER=") and a.endswith("/tools/bigcherry/bin/bc-ccache") for a in c) for c in component_configures))
        self.assertTrue(all(any(a.startswith("-DCMAKE_HIP_COMPILER_LAUNCHER=") and a.endswith("/tools/bigcherry/bin/bc-ccache") for a in c) for c in component_configures))
        # RAD_BUILD_TESTS is an engine-build-only option, not a compiler launcher -- it must NOT leak into the
        # components' own separate configure (they declare their own options, e.g. R3_NATIVE below).
        self.assertTrue(all("-DRAD_BUILD_TESTS=OFF" not in c for c in component_configures))

    def test_missing_unknown_or_unresolvable_platform_is_a_clean_setup_stop(self):
        for platform, env, needle in (
            (None, FAKE_HOST, "--platform"),
            ("nope", FAKE_HOST, "unknown --platform 'nope'"),
            (PLATFORM, {}, "RADIANCE_HOST_CC"),
        ):
            with self.subTest(platform=platform):
                cleared = {k: v for k, v in os.environ.items() if k not in FAKE_HOST}
                with (
                    patch.dict(os.environ, {**cleared, **env}, clear=True),
                    patch.object(pin_bump.shutil, "which", return_value="/usr/bin/tool"),
                    patch.object(campaign_config, "_local_env_table", return_value={}),
                    self.assertRaises(pin_bump.PinBumpStop) as stopped,
                ):
                    pin_bump.run_phase_compile(engine="radiance", vendor_root=self.source, workdir=self.work,
                                               recipe_report_path=self.report, target_ref="v1.4.0", platform_name=platform)
                self.assertEqual((stopped.exception.phase, stopped.exception.code), ("compile", "SOURCE_COMPILE_FAILED"))
                self.assertIn(needle, stopped.exception.summary)
                self.assertEqual(self.calls, [])

    def test_abi_mismatch_names_each_plugin(self):
        checks = self.checks(abi=6)
        checks["components-build"].run()
        failures = checks["component-plugin-abi"].run()
        self.assertTrue(failures)
        self.assertTrue(all("is 6" in f and "RAD_ABI_VERSION 7" in f for f in failures))
        self.assertTrue(any(f.startswith("kernels/libr3d-bc.so") for f in failures))

    def test_abi_gate_checks_architecture_and_quantizer_plugins(self):
        for plugin in ("architectures/qwen.so", "quantizers/q4.so"):
            with self.subTest(plugin=plugin):
                checks = self.checks(abi=6)
                self.assertEqual(checks["components-build"].run(), [])
                failures = checks["component-plugin-abi"].run()
                self.assertTrue(any(f.startswith(plugin + ":") for f in failures), failures)

    def test_plugin_without_layout_export_fails(self):
        checks = self.checks(layouts={"libr3d-bc.so": None})
        checks["components-build"].run()
        failures = checks["component-plugin-abi"].run()
        self.assertEqual(len(failures), 1)
        self.assertTrue(failures[0].startswith("kernels/libr3d-bc.so") and "RAD_PLUGIN_ABI_LAYOUT_EXPORT" in failures[0])

    def test_plugin_layout_differing_from_libr4d_fails(self):
        checks = self.checks(layouts={"libr3d-bc.so": LAYOUT + 1})
        checks["components-build"].run()
        failures = checks["component-plugin-abi"].run()
        self.assertEqual(len(failures), 1)
        self.assertTrue(failures[0].startswith("kernels/libr3d-bc.so") and "libr4d.so reports" in failures[0])

    def test_reference_plugin_without_layout_refuses_to_judge(self):
        checks = self.checks(layouts={"libr4d.so": None})
        checks["components-build"].run()
        with self.assertRaises(BumpCheckError):
            checks["component-plugin-abi"].run()

    def test_checks_after_a_failed_build_refuse_to_run(self):
        self.failing = "cmake"
        checks = self.checks()
        self.assertEqual(len(checks["components-build"].run()), 1)
        with self.assertRaises(BumpCheckError):
            checks["component-plugin-abi"].run()
        with self.assertRaises(BumpCheckError):
            checks["component-tests"].run()

    def test_component_tests_run_exactly_the_declared_tests_with_a_log_each(self):
        checks = self.checks()
        self.assertEqual(checks["components-build"].run(), [])
        self.assertEqual(checks["component-tests"].run(), [])
        ctests = {c[c.index("--output-log") + 1]: c for c in self.calls if c[:2] == ["ctest", "--test-dir"] and "--output-log" in c}
        build = self.work / "radiance-build"
        logs = {name: str(runtime_bundle.component_test_log(build, name, in_engine_tree=bool(component.engine_targets)))
                for name, component in components.load_all(paths.REPO_ROOT, "radiance").items()}
        for name, component in components.load_all(paths.REPO_ROOT, "radiance").items():
            if not component.test_targets:
                self.assertNotIn(logs[name], ctests)
                continue
            call = ctests[logs[name]]
            self.assertIn("--no-tests=error", call)
            self.assertEqual(call[call.index("-R") + 1], "^(" + "|".join(map(re.escape, component.test_targets)) + ")$")
        # the GPU-only tests are registered with CTest but never declared, so CI's card-free run never selects them
        call = ctests[logs["moe-remote"]]
        moe = call[call.index("-R") + 1]
        self.assertNotIn("r3_route_compact_test", moe)
        self.assertNotIn("r3_ticket_replay_test", moe)

    def test_a_declared_target_without_a_ctest_test_fails_naming_it(self):
        # One declared target builds but registers no CTest test of its name: the others still match the pattern, so
        # --no-tests=error alone would pass. It must fail, naming the target, and its component's ctest must not run.
        checks = self.checks()
        self.assertEqual(checks["components-build"].run(), [])
        self.unregistered = {"r3_worker_heat_test"}
        failures = checks["component-tests"].run()
        self.assertEqual(len(failures), 1)
        self.assertIn("moe-remote: declared test target(s) r3_worker_heat_test have no CTest test of that name", failures[0])
        moe_tree = str(runtime_bundle.component_build_dir(self.work / "radiance-build", "moe-remote"))
        self.assertFalse([c for c in self.calls if c[:2] == ["ctest", "--test-dir"] and c[2] == moe_tree])
        # the components whose tests are all registered still run theirs
        self.assertTrue([c for c in self.calls if c[:2] == ["ctest", "--test-dir"] and c[2] != moe_tree])

    def test_a_registered_test_neither_declared_nor_gpu_labelled_fails(self):
        checks = self.checks()
        self.assertEqual(checks["components-build"].run(), [])
        self.extra = {"moe-remote": {"r3_forgotten_cpu_test": []}}
        failures = checks["component-tests"].run()
        self.assertEqual(len(failures), 1)
        self.assertIn("moe-remote: CTest test(s) r3_forgotten_cpu_test are registered but neither declared", failures[0])
        # the gpu-labelled tests registered beside it are not failures
        self.assertNotIn("r3_route_compact_test", failures[0])
        self.extra = {"moe-remote": {"r3_new_gpu_test": ["gpu"]}}
        self.assertEqual(checks["component-tests"].run(), [])

    def test_a_target_declared_twice_fails(self):
        checks = self.checks()
        self.assertEqual(checks["components-build"].run(), [])
        with self.with_targets("serving", ("bc_serving_test", "bc_serving_test")):
            failures = checks["component-tests"].run()
        self.assertEqual(failures, ["serving: test target(s) bc_serving_test declared more than once in component.toml"])

    def test_target_names_are_escaped_in_the_ctest_pattern(self):
        checks = self.checks()
        self.assertEqual(checks["components-build"].run(), [])
        with self.with_targets("serving", ("bc.serving+x_test",)):
            self.assertEqual(checks["component-tests"].run(), [])
        call = next(c for c in self.calls if c[:2] == ["ctest", "--test-dir"] and Path(c[2]).name == "serving")
        self.assertEqual(call[call.index("-R") + 1], r"^(bc\.serving\+x_test)$")

    def test_ctest_runs_in_parallel_sized_from_the_cpus_this_process_may_use(self):
        checks = self.checks()
        self.assertEqual(checks["components-build"].run(), [])
        self.assertEqual(checks["component-tests"].run(), [])
        calls = [c for c in self.calls if c[:2] == ["ctest", "--test-dir"] and "-R" in c]
        self.assertTrue(calls)
        for call in calls:
            self.assertEqual(call[call.index("--parallel") + 1], str(len(os.sched_getaffinity(0))))

    def test_a_test_target_build_failure_is_told_apart_from_a_test_failure(self):
        checks = self.checks()
        self.assertEqual(checks["components-build"].run(), [])
        self.failing = "cmake"
        failures = checks["component-tests"].run()
        self.assertTrue(failures)
        self.assertTrue(all("building the test targets failed" in f and "log:" not in f for f in failures))

    def test_a_failing_component_test_names_its_log(self):
        checks = self.checks()
        self.assertEqual(checks["components-build"].run(), [])
        self.failing = "ctest"
        failures = checks["component-tests"].run()
        self.assertTrue(failures)
        self.assertTrue(all("the tests failed" in f and re.search(r"ctest-component-tests(-[a-z0-9-]+)?\.log$", f) for f in failures))

    def test_component_test_failure_stops_the_bump_with_a_structured_code(self):
        self.failing = "ctest"
        with self.assertRaises(pin_bump.PinBumpStop) as stopped:
            self.run_phase(self.checks().values())
        stop = stopped.exception
        self.assertEqual((stop.phase, stop.code), ("compile", "COMPONENT_TEST_FAILED"))
        self.assertEqual(stop.evidence["check"], "component-tests")
        # every component with a declared test target fails here (libr3 gained one in #741): the list names each, in any order
        self.assertTrue(any("moe-remote" in failure for failure in stop.evidence["failures"]))

    def test_abi_mismatch_stops_the_bump(self):
        with self.assertRaises(pin_bump.PinBumpStop) as stopped:
            self.run_phase(self.checks(abi=9).values())
        self.assertEqual(stopped.exception.code, "PLUGIN_ABI_MISMATCH")

    def test_build_failure_stops_the_bump(self):
        self.failing = "cmake"
        with self.assertRaises(pin_bump.PinBumpStop) as stopped:
            self.run_phase(self.checks().values())
        self.assertEqual(stopped.exception.code, "COMPONENT_BUILD_FAILED")

    def test_missing_toolchain_stops_offline_with_the_install_hint(self):
        with patch.object(pin_bump.shutil, "which", return_value=None):
            with self.assertRaises(pin_bump.PinBumpStop) as stopped:
                with patch.dict(os.environ, FAKE_HOST):
                    pin_bump.run_phase_compile(engine="radiance", vendor_root=self.source, workdir=self.work,
                                               recipe_report_path=self.report, target_ref="v1.4.0", platform_name=PLATFORM)
        self.assertEqual(stopped.exception.code, "SOURCE_COMPILE_UNAVAILABLE")
        self.assertIn("cmake", stopped.exception.evidence["missing"])
        self.assertTrue(any("--skip-compile" in a for a in stopped.exception.recommended_actions))

    def test_phase_runs_whatever_checks_the_adapter_returns(self):
        fake = BumpCheck("fake", "FAKE_FAILED", (), "", lambda: ["boom"])
        with self.assertRaises(pin_bump.PinBumpStop) as stopped:
            self.run_phase((fake,))
        self.assertEqual(stopped.exception.code, "FAKE_FAILED")


class RadianceAuditTests(unittest.TestCase):
    def setUp(self):
        self.root = _tmp(self)

    def ctx(self) -> source_audit.AuditContext:
        return source_audit.AuditContext(
            engine="radiance", root=self.root, cuda=self.root / "none", instances=self.root / "none",
            overlay_root=self.root / "no-overlay")

    def test_no_overlay_is_nothing_to_sync(self):
        ctx = self.ctx()
        radiance_bump.check_overlay_sync(ctx)
        self.assertTrue(ctx.results[0].ok)

    def test_component_source_and_abi_header_are_checked(self):
        ctx = self.ctx()
        radiance_bump.check_components(ctx)
        self.assertEqual([(r.id, r.ok) for r in ctx.results],
                         [("components.source_present", True), ("components.abi_header", False)])
        (self.root / "abi").mkdir()
        (self.root / "abi" / "rad_abi.h").write_text(HEADER, encoding="utf-8")
        ctx = self.ctx()
        radiance_bump.check_components(ctx)
        self.assertTrue(all(r.ok for r in ctx.results))

    def test_patches_targeting_files_the_tree_lacks_fail(self):
        ctx = self.ctx()
        radiance_bump.check_patch_state(ctx)
        self.assertEqual((ctx.results[0].id, ctx.results[0].ok), ("patches.application_state", False))

    def test_edits_to_a_file_another_patch_creates_are_unapplied_on_an_unpatched_tree(self):
        from types import SimpleNamespace

        from bigcherry.patch import registry as patch_registry

        maker, editor = SimpleNamespace(patch_id="p_make"), SimpleNamespace(patch_id="p_edit")
        files = {"p_make": [SimpleNamespace(path="libx/bc_made.h", create=True, edits=[])],
                 "p_edit": [SimpleNamespace(path="libx/bc_made.h", create=False, edits=[])]}
        with patch.object(patch_registry, "load_registry", return_value=SimpleNamespace(descriptors=[maker, editor])), \
                patch.object(patch_registry, "load_implementation", side_effect=lambda e, d, root: files[d.patch_id]):
            ctx = self.ctx()
            radiance_bump.check_patch_state(ctx)
        self.assertTrue(ctx.results[0].ok, ctx.results[0])
        files["p_edit"][0].path = "libx/upstream_gone.h"
        with patch.object(patch_registry, "load_registry", return_value=SimpleNamespace(descriptors=[maker, editor])), \
                patch.object(patch_registry, "load_implementation", side_effect=lambda e, d, root: files[d.patch_id]):
            ctx = self.ctx()
            radiance_bump.check_patch_state(ctx)
        self.assertFalse(ctx.results[0].ok)

    def test_audit_dispatches_through_the_adapter(self):
        report = source_audit.audit(self.root, engine="radiance")
        ids = {c["id"] for c in report["checks"]}
        self.assertIn("overlay.vendor_sync", ids)
        self.assertNotIn("root.is_ggml_cuda_checkout", ids)


class ReadPluginAbiTests(unittest.TestCase):
    """read_plugin_abi on a real shared object (no mock): a plugin that calls functions only the engine executable
    exports (libr3moe uses rad_event_*) must still report its ABI version with eager binding in the engine."""

    def setUp(self) -> None:
        # The shared object is loaded, which a noexec /tmp (a hardened container) refuses: use an exec-capable scratch.
        self.scratch = pin_bump.exec_capable_tempdir(Path(os.environ.get("BC_WORK_ROOT") or tempfile.gettempdir()) / "test-tmp")
        if self.scratch is not None:
            self.addCleanup(shutil.rmtree, self.scratch, ignore_errors=True)

    def _plugin(self, tmp: Path, body: str) -> Path:
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if cc is None:
            self.skipTest("no C compiler")
        src, so = tmp / "plugin.c", tmp / "libplugin.so"
        src.write_text(body, encoding="utf-8")
        subprocess.run([cc, "-shared", "-Wl,-z,now", "-fPIC", "-o", str(so), str(src)], check=True, capture_output=True)
        return so

    def _reader(self, tmp):
        engine = Path(tmp) / "radiance"
        subprocess.run(["cc", "-rdynamic", "-x", "c", "-", "-o", str(engine)], check=True, text=True,
                       input="void rad_event_destroy(void *e) {} int main(void) { return 99; }")
        return radiance_bump.build_abi_reader(engine, Path(tmp))

    def test_missing_engine_import_is_refused(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as tmp:
            so = self._plugin(Path(tmp), "void absent(void); void calls(void){absent();} "
                              "unsigned rad_plugin_abi_version(void){return 33u;}")
            with self.assertRaisesRegex(BumpCheckError, "absent"):
                self._reader(tmp)(so)

    def test_reads_version_of_plugin_with_engine_only_symbols(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as tmp:
            so = self._plugin(Path(tmp),
                              "void rad_event_destroy(void* e);\n"
                              "unsigned rad_plugin_abi_version(void) { return 33u; }\n"
                              "void uses_engine(void* e) { rad_event_destroy(e); }\n")
            self.assertEqual(self._reader(tmp)(so), (33, None))

    def test_missing_version_export_is_a_check_error(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as tmp:
            so = self._plugin(Path(tmp), "unsigned other(void) { return 1u; }\n")
            with self.assertRaises(BumpCheckError):
                self._reader(tmp)(so)


if __name__ == "__main__":
    unittest.main()
