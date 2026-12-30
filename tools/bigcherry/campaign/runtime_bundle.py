"""The runtime a served build needs beside its binary (RAD01 PR 8b).

Some engines load plugins at run time (radiance: kernel libraries from ``RADIANCE_HOME``). After the lane builds the
engine binary, this builds the engine's declared runtime targets in the same build tree, then each component the
engine declares (core/components.py). ABI plugins build against its installed package; the native worker shares the
engine graph and toolchain. Outputs are staged in the build's runtime home. An engine without runtime targets
or components (llama.cpp) gets nothing here.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable

from ..core import components, engines, paths
from ..core import config as campaign_config
from . import component_scheduler
from ..core.process import run_checked
from .build import cmake_build_args, resolve_launcher, rocm_configure_options

Runner = Callable[[list[str], Path], None]
#: (component build tree, cwd) -> every CTest test registered there, by name, with its labels
TestLister = Callable[[Path, Path], dict[str, list[str]]]
#: where experimental kernel libraries are staged, under the build directory
EXPERIMENTAL_HOME = "experimental_home"
#: the CTest label a test that needs a GPU carries; such a test is registered but never declared card-free
GPU_LABEL = "gpu"


def _cache_value(tree: Path, name: str) -> str | None:
    """Read the effective value from this CMake configuration, if present."""
    try:
        for line in (tree / "CMakeCache.txt").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith(f"{name}:"):
                return line.split("=", 1)[1].strip()
    except OSError:
        pass
    return None


def component_build_dir(build_dir: Path, name: str, source: Path | None = None, *,
                        in_engine_tree: bool = False) -> Path:
    """Where ``build_runtime`` configures and builds component ``name`` from ``source`` (its CMakeLists directory).

    A component with engine targets (component.toml ``[build] engine-targets``) shares the engine tree. Other components
    use a separate tree: a build dir is content-addressed, so every checkout with the same sources shares it. Its cache
    pins the source path it was first configured from and CMake refuses another. The plain ``components/<name>`` tree
    serves the first path (and any later run from it); a run from a different path gets its own
    ``components/<name>@<hash of the path>`` tree beside it. The existing tree is never reconfigured or removed: another
    run may be building in it. Without ``source`` the plain directory is returned."""
    if in_engine_tree:
        return build_dir
    plain = build_dir / "components" / name
    if source is None:
        return plain
    pinned = _cache_value(plain, "CMAKE_HOME_DIRECTORY")
    if pinned is None or Path(pinned).resolve() == Path(source).resolve():
        return plain
    return build_dir / "components" / f"{name}@{hashlib.sha256(str(Path(source).resolve()).encode()).hexdigest()[:10]}"


class RuntimeBundleError(RuntimeError):
    """A runtime target or component did not build, or did not produce a declared output."""


def converter_targets(engine: str, binary: str, plugins: tuple[str, ...], *,
                      smoke: bool = False, extras: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Validate a caller-selected native plugin closure; CMake owns dependencies.
    An explicit kind is needed to verify the output, not just a target name.
    """
    if engine != engines.RADIANCE or binary != "bin/rad-convert" or smoke or extras:
        raise RuntimeBundleError("converter scope requires Radiance rad-convert, without runtime smoke or extra binaries")
    if os.environ.get("BC_LANE_STAGE"):
        raise RuntimeBundleError("converter scope cannot be used in a staged release build")
    kinds = {"architectures", "kernels", "quantizers"}
    if any(not re.fullmatch(r"(architectures|kernels|quantizers)/[A-Za-z][A-Za-z0-9_]*", p)
           for p in plugins):
        raise RuntimeBundleError("converter plugins must be exact kind/target names")
    targets = [p.split("/")[1] for p in plugins]
    if (len(targets) != len(set(targets)) or {p.split("/")[0] for p in plugins} != kinds):
        raise RuntimeBundleError("select unique native architecture, kernel and quantizer targets")
    return ("rad-info", *sorted(targets))


def converter_query(build_dir: Path) -> None:
    """Ask CMake itself for target types and output paths before compiling."""
    query = build_dir / ".cmake/api/v1/query/client-bigcherry-converter/codemodel-v2"
    query.parent.mkdir(parents=True, exist_ok=True)
    query.touch()


def verify_converter_targets(build_dir: Path, home: str, plugins: tuple[str, ...]) -> None:
    """Do not allow an arbitrary CMake target (e.g. all/install) as a plugin."""
    reply = build_dir / ".cmake/api/v1/reply"
    try:
        index = json.loads(sorted(reply.glob("index-*.json"))[-1].read_text())
        descriptor = index["reply"]["client-bigcherry-converter"]["codemodel-v2"]
        model = json.loads((reply / descriptor["jsonFile"]).read_text())
        configs = model["configurations"]
        if len(configs) != 1:
            raise ValueError("converter requires a single CMake configuration")
        targets = configs[0]["targets"]
        for plugin in plugins:
            name = plugin.split("/")[1]
            matches = [t for t in targets if t["name"] == name]
            if len(matches) != 1:
                raise ValueError(f"{plugin}: missing or ambiguous native target")
            info = json.loads((reply / matches[0]["jsonFile"]).read_text())
            expected = (build_dir / home / f"{plugin}.so").resolve()
            outputs = {(build_dir / p["path"]).resolve() for p in info.get("artifacts", ())}
            if info["type"] != "MODULE_LIBRARY" or outputs != {expected}:
                raise ValueError(f"{plugin}: not the requested native plugin output")
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise RuntimeBundleError(f"converter CMake target verification failed: {exc}") from exc


def converter_members(build_dir: Path, home: str, plugins: tuple[str, ...]) -> dict[str, Path]:
    """Check exact selected plugin closure; reject missing or surplus DSOs."""
    expected = {f"{home}/{p}.so": build_dir / home / f"{p}.so" for p in plugins}
    actual = {p.relative_to(build_dir).as_posix() for p in (build_dir / home).rglob("*.so*")
              if p.is_file() or p.is_symlink()}
    if (actual != expected.keys() or any(not p.is_file() or p.is_symlink() for p in expected.values())):
        raise RuntimeBundleError(f"converter plugin closure mismatch: missing={sorted(expected.keys()-actual)} extra={sorted(actual-expected.keys())}")
    return expected


def stage_marker(work_root: Path, stage: str) -> Path:
    """The file a staged lane build writes when its stage completed. The campaign pipeline records a stage's exception
    as text, so the CLI recognises a finished stage by this file, not by the error."""
    return work_root / "lane-stage" / (re.sub(r"[^A-Za-z0-9_.-]", "_", stage) + ".done")


class LaneStageComplete(Exception):
    """A staged lane build (BC_LANE_STAGE) finished its stage. It publishes nothing: no build metadata, no provenance, no
    artifact. It either materializes a source or fills the compiler cache. The full, unstaged lane build records a build."""

    def __init__(self, stage: str):
        super().__init__(f"lane stage {stage} complete")
        self.stage = stage


#: the CMake install steps a component needs from the engine: its headers and its package files. They read only source and
#: configure-time files, so a staged component build can lay them out before the engine compiles (the components use
#: radiance::abi, an interface target, and RadAddPlugin; none links an engine library).
_DEV_DESTINATIONS = ("include/", "lib/cmake/")


def install_development_files(build_dir: Path, prefix: Path, runner: Runner = run_checked) -> None:
    """Run only the configured engine's header and package-file install steps (from CMake's own cmake_install.cmake
    scripts) into ``prefix``."""
    steps = []
    for script in sorted(build_dir.rglob("cmake_install.cmake")):
        if "components" in script.relative_to(build_dir).parts:
            continue
        text = script.read_text(encoding="utf-8", errors="replace")
        for match in re.finditer(r'file\(INSTALL DESTINATION "\$\{CMAKE_INSTALL_PREFIX\}/([^"]*)"(?:[^()"]|"[^"]*")*\)', text):
            if match.group(1).startswith(_DEV_DESTINATIONS) or match.group(1) in ("include", "lib/cmake"):
                steps.append(match.group(0))
    if not steps:
        raise RuntimeBundleError(f"{build_dir} has no header or package install steps; was it configured?")
    script = build_dir / "bc-dev-install.cmake"
    script.write_text("\n".join(steps) + "\n", encoding="utf-8")
    runner(["cmake", f"-DCMAKE_INSTALL_PREFIX={prefix}", "-P", str(script)], build_dir)


def build_runtime(
    engine: str,
    *,
    source_root: Path,
    build_dir: Path,
    platform: campaign_config.Platform,
    runner: Runner = run_checked,
    only: tuple[str, ...] | None = None,
    engine_built: bool = True,
) -> dict[str, str]:
    """Build ``engine``'s runtime targets and components into ``build_dir``. Returns {component: content digest}.

    ``launcher_options`` (RAD18): each component is configured through its OWN separate ``cmake -S -B`` invocation,
    which previously forwarded only ``CMAKE_C_COMPILER``/``CMAKE_CXX_COMPILER`` -- never the platform's
    ``CMAKE_*_COMPILER_LAUNCHER`` options (e.g. ``ccache``), so every component's compile ran uncached on every
    build regardless of whether its source actually changed. Found by measuring a real CI build log: radiance's
    ``libr3`` component (92-99 HIP "units") took the same ~11-14 minutes on two consecutive runs of near-identical
    source, while the main engine build (which DOES get the launcher via the top-level configure) showed real cache
    hits. A component's own declared ``configure`` entries still win if they already set the same key."""
    layout = engines.load(paths.REPO_ROOT, engine)
    c_compiler, cxx_compiler = platform.c_compiler, platform.cxx_compiler
    launcher_options = tuple((k, resolve_launcher(v)) for k, v in platform.options if k.endswith("_COMPILER_LAUNCHER"))
    built: dict[str, str] = {}
    if layout.runtime_targets and engine_built:
        runner(cmake_build_args(build_dir, targets=layout.runtime_targets), source_root)
    declared = components.load_all(paths.REPO_ROOT, engine)
    if only is not None:
        unknown = set(only) - set(declared)
        if unknown:
            raise RuntimeBundleError(f"no such component(s): {', '.join(sorted(unknown))}")
        declared = components.with_build_dependencies(declared, only)
    if not declared:
        return built
    if not layout.runtime_home:
        raise RuntimeBundleError(f"engine {engine!r} declares components but no build.runtime-home")
    home = build_dir / layout.runtime_home
    # Unproven kernels (KSR11) go beside the runtime home, which packaging reads whole. A full build starts that home empty,
    # so a removed library does not linger there.
    experiments = build_dir / EXPERIMENTAL_HOME
    if only is None and experiments.exists():
        shutil.rmtree(experiments)
    destinations: dict[str, str] = {}
    for name, component in sorted(declared.items()):
        for output in component.outputs:
            if output in destinations:
                raise RuntimeBundleError(f"component {name} and {destinations[output]} both declare {output}")
            destinations[output] = name
    rocm_options = rocm_configure_options(platform, layout.rocm_paths)
    prefix = build_dir / "runtime-prefix"
    if prefix.exists():
        shutil.rmtree(prefix)
    if engine_built:
        runner(["cmake", "--install", str(build_dir), "--prefix", str(prefix)], source_root)
    else:
        install_development_files(build_dir, prefix, runner)
    serving_edition = _cache_value(build_dir, "BC_SERVING_CONTRACT_VERSION") if engine == engines.RADIANCE else None
    budget = component_scheduler.SERIAL
    trees = {name: component_build_dir(build_dir, name, component.root, in_engine_tree=bool(component.engine_targets))
             for name, component in declared.items()}

    def configure_component(name: str, component: components.Component) -> None:
        if component.engine_targets:
            return   # registered in the engine graph: never configure a second core or consume an unrelated installed ABI package
        values = {"engine_source": str(source_root), "targets": ";".join(component.targets)}
        options = {key: value.format(**values) for key, value in component.configure}
        for key, value in launcher_options:
            options.setdefault(key, value)
        options.update(rocm_options)
        if serving_edition is not None and name in {"serving", "moe-remote"}:
            options["BC_SERVING_CONTRACT_VERSION"] = serving_edition
        options["CMAKE_PREFIX_PATH"] = str(prefix)
        if c_compiler:
            options["CMAKE_C_COMPILER"] = c_compiler
        if cxx_compiler:
            options["CMAKE_CXX_COMPILER"] = cxx_compiler
        runner(["cmake", "-S", str(component.root), "-B", str(trees[name]), "-G", "Ninja",
                *(f"-D{key}={value}" for key, value in sorted(options.items()))], source_root)

    def build_component(name: str, component: components.Component) -> None:
        component_build = trees[name]
        if component.engine_targets:
            # The engine tree's own targets (the engine graph), built here so the component's outputs exist.
            runner(cmake_build_args(build_dir, targets=component.engine_targets, shared_jobs=budget.shared), source_root)
            built[name] = component.content_digest()
            for output in component.outputs:
                if not (home / output).is_file():
                    raise RuntimeBundleError(f"component {name} did not produce {output}")
            return
        runner(cmake_build_args(component_build, shared_jobs=budget.shared), source_root)
        for output in component.outputs:
            # rad_add_plugin emits into the component's runtime home; the
            # serving and worker executables emit into bin/ or helpers/.
            # Ignore unrelated/stale basenames elsewhere in the build tree.
            produced = [path for path in (component_build / layout.runtime_home / output,
                                          component_build / output) if path.is_file()]
            if not produced:
                raise RuntimeBundleError(f"component {name} did not produce {output}")
            if len(produced) != 1:
                raise RuntimeBundleError(f"component {name} produced ambiguous outputs for {output}: "
                                         + ", ".join(str(path) for path in produced))
            target = (experiments if component.experimental else home) / output
            if component.experimental and (home / output).exists():
                raise RuntimeBundleError(f"experimental component {name}'s {output} is in the runtime home {home}")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(produced[0], target)
        built[name] = component.content_digest()

    mode = component_scheduler.precheck(declared)
    if mode is not None:
        # Concurrency is impossible here (one core, nothing independent, an inherited jobserver, an old ninja): main's sequence, one component
        # at a time: configure, build, next. No sibling guard, no pre-inspection.
        budget = mode
        with component_scheduler.parallel_level_neutral(mode):
            for wave in components.build_order(declared):
                for name in wave:
                    configure_component(name, declared[name])
                    build_component(name, declared[name])
        return built
    # Concurrency is possible: configure every component first (a configure never reads a sibling's build output; the guard fails a
    # build tree that names an undeclared sibling's directory), then build concurrently where `build.after` allows. If a tree then
    # disqualifies the shared budget, plan_budget says so and the builds run serially on the configured trees.
    for name, component in sorted(declared.items()):
        configure_component(name, component)
    siblings = {name: tree for name, tree in trees.items() if tree != build_dir}
    for name in sorted(siblings):
        bad = component_scheduler.undeclared_sibling_references(name, siblings[name], siblings, declared)
        if bad:
            raise RuntimeBundleError(f"component {name}'s build tree names the build directory of {', '.join(bad)} but "
                                     f"component.toml [build] after does not declare it (the builds would race)")
    with component_scheduler.component_budget(declared, trees) as budget:
        component_scheduler.run_components(declared, build_component, budget)
    return built


def component_test_log(build_dir: Path, name: str, source: Path | None = None, *, in_engine_tree: bool = False) -> Path:
    """Where ``run_component_tests`` writes component ``name``'s ctest log."""
    if in_engine_tree:   # one tree holds several components' tests
        return build_dir / f"ctest-component-tests-{name}.log"
    return component_build_dir(build_dir, name, source) / "ctest-component-tests.log"


def ctest_tests(tree: Path, cwd: Path) -> dict[str, list[str]]:
    """Every CTest test registered in ``tree``, with its labels (ctest --show-only=json-v1)."""
    done = subprocess.run(["ctest", "--test-dir", str(tree), "--show-only=json-v1"],
                          cwd=cwd, check=True, capture_output=True, text=True)
    tests = {}
    for test in json.loads(done.stdout).get("tests", []):
        labels = next((p["value"] for p in test.get("properties", []) if p.get("name") == "LABELS"), [])
        tests[test["name"]] = list(labels)
    return tests


def run_component_tests(engine: str, *, source_root: Path, build_dir: Path, runner: Runner = run_checked,
                        lister: TestLister = ctest_tests, suite: str = "all") -> list[str]:
    """Build every component's declared test targets (component.toml ``[test] targets``) in its build tree and run
    the selected suite with CTest, one log per component. Returns failures for components that did not pass.
    The pin-bump gate and PR CI both run this; nothing else runs component tests.

    Before running tests, the tree's registrations must match the declaration exactly: every declared target has a
    registered CTest test of the same name, and every registered test is either declared or labelled ``gpu`` (it needs a
    GPU, so it is deliberately not run card-free). Only the declared tests run (``-R`` on their escaped names)."""
    if suite not in {"all", "without-session", "session"}:
        raise ValueError(f"unknown component test suite {suite!r}")
    failures = []
    session_found = False
    for name, component in sorted(components.load_all(paths.REPO_ROOT, engine).items()):
        if not component.test_targets or (suite == "session" and name != "serving"):
            continue
        declared = list(component.test_targets)
        session = [t for t in declared if name == "serving" and re.fullmatch(r"bc_session_test_part[1-9][0-9]*", t)]
        session_found |= bool(session)
        selected = session if suite == "session" else [t for t in declared if suite == "all" or t not in session]
        repeated = sorted({t for t in declared if declared.count(t) > 1})
        if repeated:
            failures.append(f"{name}: test target(s) {', '.join(repeated)} declared more than once in component.toml")
            continue
        in_engine = bool(component.engine_targets)
        tree = component_build_dir(build_dir, name, component.root, in_engine_tree=in_engine)
        log = component_test_log(build_dir, name, component.root, in_engine_tree=in_engine)
        if selected:
            build = cmake_build_args(tree, targets=tuple(selected))
            try:
                runner(build, source_root)
            except subprocess.CalledProcessError as exc:
                failures.append(f"{name}: building the test targets failed (`{' '.join(build)}` exited {exc.returncode}); "
                                "the build output above says why")
                continue
        try:
            registered = lister(tree, source_root)
            if in_engine:
                registered = {test: labels for test, labels in registered.items()
                              if f"component-{name}" in labels}
        except subprocess.CalledProcessError as exc:
            failures.append(f"{name}: listing the CTest tests in {tree} failed (exit {exc.returncode})")
            continue
        missing = [t for t in declared if t not in registered]
        undeclared = sorted(t for t, labels in registered.items() if t not in declared and GPU_LABEL not in labels)
        if missing or undeclared:
            if missing:
                failures.append(f"{name}: declared test target(s) {', '.join(missing)} have no CTest test of that "
                                f"name in {tree} (add_test NAME must equal the target)")
            if undeclared:
                failures.append(f"{name}: CTest test(s) {', '.join(undeclared)} are registered but neither declared in "
                                f"component.toml [test] targets nor labelled {GPU_LABEL!r}")
            continue
        if not selected:
            continue
        pattern = "^(" + "|".join(re.escape(t) for t in selected) + ")$"
        try:
            runner(["ctest", "--test-dir", str(tree), "--output-on-failure", "--no-tests=error", "-R", pattern,
                    "--parallel", str(len(os.sched_getaffinity(0))), "--output-log", str(log)], source_root)
        except subprocess.CalledProcessError as exc:
            failures.append(f"{name}: the tests failed (ctest exited {exc.returncode}); log: {log}")
    if suite == "session" and not session_found:
        failures.append("serving: no session shards declared")
    return failures
