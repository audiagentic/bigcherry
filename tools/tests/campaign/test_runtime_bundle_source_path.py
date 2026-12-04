"""A content-addressed build dir is shared by every checkout with identical sources, but a component's CMake cache pins the
source path it was first configured from and CMake refuses another. The runtime bundle must configure such a component in
its own tree beside the existing one, and never touch (let alone wipe) the tree another run may be building in."""

import hashlib
import os
from dataclasses import replace
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bigcherry.campaign import runtime_bundle as rb
from bigcherry.core import components, config as campaign_config, paths


def _cache(tree: Path, home: Path) -> Path:
    tree.mkdir(parents=True, exist_ok=True)
    f = tree / "CMakeCache.txt"
    f.write_text(f"CMAKE_BUILD_TYPE:STRING=Release\nCMAKE_HOME_DIRECTORY:INTERNAL={home}\n", encoding="utf-8")
    return f


class ComponentTreeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.build = Path(self._tmp.name) / "build"
        self.src_a = Path(self._tmp.name) / "checkout-a" / "components" / "x"
        self.src_b = Path(self._tmp.name) / "checkout-b" / "components" / "x"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_a_fresh_tree_and_a_matching_cache_use_the_plain_directory(self) -> None:
        plain = self.build / "components" / "x"
        self.assertEqual(plain, rb.component_build_dir(self.build, "x", self.src_a))
        _cache(plain, self.src_a)
        self.assertEqual(plain, rb.component_build_dir(self.build, "x", self.src_a))

    def test_a_cache_from_another_source_path_gets_a_separate_stable_directory(self) -> None:
        plain = self.build / "components" / "x"
        cache = _cache(plain, self.src_a)
        before = cache.read_bytes()
        other = rb.component_build_dir(self.build, "x", self.src_b)
        self.assertNotEqual(plain, other)
        self.assertEqual(self.build / "components", other.parent)
        self.assertEqual(other, rb.component_build_dir(self.build, "x", self.src_b))  # stable
        self.assertEqual(before, cache.read_bytes())  # the other tree is untouched
        # once configured there, its own cache matches and it is found again
        _cache(other, self.src_b)
        self.assertEqual(other, rb.component_build_dir(self.build, "x", self.src_b))
        # a third checkout gets a third tree
        third = rb.component_build_dir(self.build, "x", self.src_b.parent.parent / "checkout-c" / "components" / "x")
        self.assertNotIn(third, (plain, other))

    def test_the_directory_without_a_source_keeps_its_old_meaning(self) -> None:
        self.assertEqual(self.build / "components" / "x", rb.component_build_dir(self.build, "x"))


class BuildRuntimeTests(unittest.TestCase):
    def test_build_commands_preserve_exact_argv_and_cwd_with_parallelism_caps(self) -> None:
        for cap in (None, "2", "6"):
            with self.subTest(cap=cap), tempfile.TemporaryDirectory() as tmp:
                root, build = Path(tmp) / "src", Path(tmp) / "build"
                layout = replace(rb.engines.load(paths.REPO_ROOT, "radiance"),
                                 runtime_targets=("runtime-z", "runtime-a"))
                component = replace(components.load_all(paths.REPO_ROOT, "radiance")["moe-remote"],
                                    name="x", outputs=(), test_targets=("test-z", "test-a"))
                tree = build / "components" / component.name
                calls: list[tuple[list[str], Path]] = []

                def runner(cmd: list[str], cwd: Path) -> None:
                    calls.append((list(cmd), cwd))

                platform = campaign_config.Platform(name="p", targets=(), options=(), stack="s",
                                                    sdk=None, sdk_root=None)
                with mock.patch.dict(os.environ):
                    os.environ.pop("CMAKE_BUILD_PARALLEL_LEVEL", None)
                    if cap is not None:
                        os.environ["CMAKE_BUILD_PARALLEL_LEVEL"] = cap
                    with mock.patch.object(rb.engines, "load", return_value=layout), \
                            mock.patch.object(rb.components, "load_all", return_value={component.name: component}), \
                            mock.patch.object(rb, "rocm_configure_options", return_value={}):
                        rb.build_runtime("radiance", source_root=root, build_dir=build,
                                         platform=platform, runner=runner)
                        failures = rb.run_component_tests(
                            "radiance", source_root=root, build_dir=build, runner=runner,
                            lister=lambda *_: {target: [] for target in component.test_targets})
                self.assertEqual([], failures)
                jobs = ["-j"] if cap is None else []
                self.assertEqual([
                    (["cmake", "--build", str(build), *jobs,
                      "--target", "runtime-z", "runtime-a"], root),
                    (["cmake", "--build", str(tree), *jobs], root),
                    (["cmake", "--build", str(tree), *jobs,
                      "--target", "test-z", "test-a"], root),
                ], [(cmd, cwd) for cmd, cwd in calls if cmd[:2] == ["cmake", "--build"]])

    def test_a_component_cached_for_another_checkout_is_built_in_its_own_tree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            build, root = Path(tmp) / "build", Path(tmp) / "src"
            _cache(build, root).write_text("BC_SERVING_CONTRACT_VERSION:STRING=3\n", encoding="utf-8")
            declared = components.load_all(paths.REPO_ROOT, "radiance")
            declared.pop("moe-remote")
            name, comp = sorted(declared.items())[0]
            old = build / "components" / name
            cache = _cache(old, Path(tmp) / "other-checkout" / name)
            before = cache.read_bytes()
            marker = old / "keep.o"
            marker.write_text("object", encoding="utf-8")
            configured: list[tuple[str, str]] = []

            def runner(cmd: list[str], cwd: Path) -> None:
                if cmd[:2] == ["cmake", "-S"]:
                    src, tree = cmd[2], Path(cmd[cmd.index("-B") + 1])
                    configured.append((src, str(tree)))
                    native_consumers = {str(declared[name].root) for name in ("serving",)}
                    self.assertEqual(src in native_consumers, "-DBC_SERVING_CONTRACT_VERSION=3" in cmd)
                    if src == str(declared["libr3"].root):
                        self.assertIn("-DR3_ONLY=", cmd)
                    _cache(tree, Path(src))
                    for other_name, other in declared.items():
                        if other.root == Path(src):
                            for output in other.outputs:
                                target = (tree / "radiance_home" / output
                                          if output.startswith("kernels/")
                                          else tree / output)
                                target.parent.mkdir(parents=True, exist_ok=True)
                                target.write_text("x", encoding="utf-8")

            platform = campaign_config.Platform(name="p", targets=(), options=(), stack="s", sdk=None, sdk_root=None)
            with mock.patch.object(rb, "rocm_configure_options", return_value={}), \
                    mock.patch.object(rb.components, "load_all", return_value=declared):
                rb.build_runtime("radiance", source_root=root, build_dir=build, platform=platform, runner=runner)
            mine = [tree for src, tree in configured if src == str(comp.root)]
            self.assertEqual(1, len(mine))
            self.assertNotEqual(str(old), mine[0])  # configured beside the pinned one
            self.assertEqual(before, cache.read_bytes())  # the shared tree was not reconfigured
            self.assertTrue(marker.exists())

    def test_runtime_outputs_are_unambiguous(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, build = Path(tmp) / "src", Path(tmp) / "build"
            declared = components.load_all(paths.REPO_ROOT, "radiance")
            name, comp = "moe-remote", declared["moe-remote"]
            platform = campaign_config.Platform(name="p", targets=(), options=(), stack="s", sdk=None, sdk_root=None)

            cache = _cache(build, root)
            cache.write_text(cache.read_text() +
                             f"CMAKE_PROJECT_radiance_INCLUDE:FILEPATH={comp.root / 'native_build.cmake'}\n")

            def runner(cmd: list[str], cwd: Path) -> None:
                self.assertNotEqual(cmd[:2], ["cmake", "-S"])
                if cmd[:2] == ["cmake", "--build"]:
                    for output in comp.outputs:
                        target = build / "radiance_home" / output
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_text("current")
                    if ambiguous:
                        target = build / "components" / name / comp.outputs[0]
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_text("conflicting")

            ambiguous = False
            with mock.patch.object(rb.components, "load_all", return_value={name: comp}), \
                    mock.patch.object(rb, "rocm_configure_options", return_value={}):
                rb.build_runtime("radiance", source_root=root, build_dir=build, platform=platform, runner=runner)
                self.assertEqual("current", (build / "radiance_home" / comp.outputs[1]).read_text())
                ambiguous = True
                with self.assertRaisesRegex(rb.RuntimeBundleError, "ambiguous outputs"):
                    rb.build_runtime("radiance", source_root=root, build_dir=build, platform=platform, runner=runner)

            duplicate = replace(comp, name="duplicate")
            with mock.patch.object(rb.components, "load_all", return_value={name: comp, "duplicate": duplicate}):
                with self.assertRaisesRegex(rb.RuntimeBundleError, "both declare"):
                    rb.build_runtime("radiance", source_root=root, build_dir=build, platform=platform, runner=lambda *_: None)

    def test_native_worker_refuses_unmatched_source_or_registration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, build = Path(tmp) / "src", Path(tmp) / "build"
            comp = components.load_all(paths.REPO_ROOT, "radiance")["moe-remote"]
            platform = campaign_config.Platform(name="p", targets=(), options=(), stack="s", sdk=None, sdk_root=None)
            for source, hook in ((root, "other.cmake"), (root / "other", str(comp.root / "native_build.cmake"))):
                cache = _cache(build, source)
                cache.write_text(cache.read_text() + f"CMAKE_PROJECT_radiance_INCLUDE:FILEPATH={hook}\n")
                with mock.patch.object(rb.components, "load_all", return_value={comp.name: comp}), \
                        mock.patch.object(rb, "rocm_configure_options", return_value={}):
                    runner = mock.Mock()
                    with self.assertRaisesRegex(rb.RuntimeBundleError, "matched native source/build hook"):
                        rb.build_runtime("radiance", source_root=root, build_dir=build,
                                         platform=platform, runner=runner)
                    runner.assert_not_called()

    def test_native_worker_refuses_a_different_requested_compiler(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, build = Path(tmp) / "src", Path(tmp) / "build"
            comp = components.load_all(paths.REPO_ROOT, "radiance")["moe-remote"]
            cache = _cache(build, root)
            cache.write_text(cache.read_text() +
                             f"CMAKE_PROJECT_radiance_INCLUDE:FILEPATH={comp.root / 'native_build.cmake'}\n"
                             f"CMAKE_CXX_COMPILER:FILEPATH={root / 'compiler-a'}\n")
            platform = campaign_config.Platform(name="p", targets=(), options=(), stack="s", sdk=None, sdk_root=None,
                                                cxx_compiler=str(root / "compiler-b"))
            runner = mock.Mock()
            with mock.patch.object(rb.components, "load_all", return_value={comp.name: comp}), \
                    mock.patch.object(rb, "rocm_configure_options", return_value={}):
                with self.assertRaisesRegex(rb.RuntimeBundleError, "toolchain mismatch: CMAKE_CXX_COMPILER"):
                    rb.build_runtime("radiance", source_root=root, build_dir=build, platform=platform, runner=runner)
            runner.assert_not_called()

    def test_native_component_tests_enforce_only_their_own_registered_namespace(self) -> None:
        comp = replace(components.load_all(paths.REPO_ROOT, "radiance")["moe-remote"],
                       test_targets=("worker-test",))
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(rb.components, "load_all", return_value={comp.name: comp}):
            tree = Path(tmp)
            registered = {"worker-test": ["component-moe-remote"], "engine-test": []}
            self.assertEqual([], rb.run_component_tests(
                "radiance", source_root=tree, build_dir=tree,
                runner=lambda *_: None, lister=lambda *_: registered))
            registered["undeclared-worker-test"] = ["component-moe-remote"]
            failures = rb.run_component_tests(
                "radiance", source_root=tree, build_dir=tree,
                runner=lambda *_: None, lister=lambda *_: registered)
            self.assertEqual(1, len(failures))
            self.assertIn("undeclared-worker-test", failures[0])


if __name__ == "__main__":
    unittest.main()
