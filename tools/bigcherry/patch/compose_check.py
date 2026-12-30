"""Compose check (RCS19 gates 1 and 2): does a patch composition still build on every architecture?

A patch that edits a shared source can break what other components rewrite or compile from the same text. Matching an
anchor once proves little: two edits can both match and still define a type twice, repeat a template default or clash in
device code only. This materialises ONE composition (the production patch set of an engine plus optional extra patch
ids, at the pinned revision) and runs, on that tree:

  gate 1   the components' rewrite check (r3_rewrite.py --check): every rule and native block still finds its text;
  gate 2a  a syntax-only compile (clang -fsyntax-only, host pass and device pass) of every unit the patches touch,
           for each architecture: libr4d's own units for gfx12; for gfx10 and gfx11 every unit of the plugins that serve it, as
           each composes it (its own configure of the patched tree: rewritten copies, wrapper units, shim headers, flags);
  gate 2b  optionally, the real compile of those units (code generation, no link).

A gfx11 pass must cover what the patches affect: a touched libr4d unit that no gfx11 plugin compiles fails unless
engines/<engine>/gfx11-not-built.toml lists it with a reason (and a listed unit that is compiled fails as a stale entry).

2a needs seconds per unit; 2b minutes. Without the ROCm compiler the compile gates report SKIPPED, never a pass.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from ..core import components, engines, paths

SOURCE_DIR = "libr4d"
#: per engine: libr4d units no gfx11 plugin compiles, each with the reason
NOT_BUILT_FILE = "gfx11-not-built.toml"
UNIT_LINE = re.compile(r'^\s*"(r4d_[A-Za-z0-9_]+)\|([^"]*)"')
INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.M)


class ComposeError(RuntimeError):
    pass


@dataclass(frozen=True)
class Arch:
    name: str
    #: the components whose compositions compile this architecture's kernels; empty: libr4d's own units
    composed_by: tuple[str, ...] = ()


ARCHES = {"gfx1030": Arch("gfx1030", ("libr2d", "libr2d-bc")),
          "gfx1100": Arch("gfx1100", ("libexchange", "libr3d-bc", "libr4d-bc", "libgeneric-gfx11", "libr3d")),
          "gfx1201": Arch("gfx1201")}


@dataclass
class Report:
    gate1: dict[str, list[str]] = field(default_factory=dict)
    compile_failures: list[str] = field(default_factory=list)
    checked: list[str] = field(default_factory=list)
    skipped: str | None = None
    #: patch-touched libr4d units a component's composition does not contain (nothing builds them for that architecture)
    not_composed: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.gate1 and not self.compile_failures


# ------------------------------------------------------------------------------------------------------ composition
def materialize_tree(engine: str, patch_ids: list[str], out: Path, *,
                     vendor_root: Path | None = None) -> dict[str, list[str]]:
    """Write the pristine pinned source plus the patches, in dependency order, into ``out``. Returns, per patch id, the
    files it edits or creates (relative to the source root)."""
    from . import pinned_source

    pristine = pinned_source.pinned_checkout(engine, vendor_root=vendor_root)
    from ..source.pinned_tree import copy_writable
    shutil.copytree(pristine, out, symlinks=True, dirs_exist_ok=True, copy_function=copy_writable)
    return apply_to_tree(engine, patch_ids, out)


def apply_to_tree(engine: str, patch_ids: list[str], out: Path) -> dict[str, list[str]]:
    """Compose a private copy of a source tree, including an unpinned triage target."""
    from . import patchset
    from . import registry as patch_registry
    from . import apply as patcher

    from ..core.context import ProjectContext
    patches_root = ProjectContext.resolve(engine=engine).patches_root
    selection = patchset.resolve_exact(engine, patch_ids, directory=patches_root, required_state=None)
    registry = patch_registry.load_registry(engine, patches_root)
    loaded, touched = [], {}
    for module in selection.modules:
        descriptor = registry.get(module.patch_id)
        for patch in patch_registry.load_implementation(engine, descriptor, root=patches_root):
            loaded.append(patch)
            touched.setdefault(module.patch_id, []).append(patch.path)
    results = patcher.apply_all(loaded, out)
    bad = [r for r in results if not r.ok]
    if bad:
        raise ComposeError("composition does not apply:\n" + patcher.format_results(bad))
    if skipped := patcher.skipped_edit_error(engine, results):
        raise ComposeError(skipped)
    return {patch_id: sorted(set(files)) for patch_id, files in touched.items()}


def production_ids(engine: str, source_name: str, experiment: str | None = None) -> list[str]:
    """The patch ids of an engine's named source (and optionally one experiment) in the campaign's own resolution."""
    from ..campaign import source as campaign_source
    from ..core import config as campaign_config
    from ..core.context import ProjectContext
    from . import patchset

    context = ProjectContext.resolve(engine=engine)
    plan = campaign_source.source_plan_for(
        engine, campaign_config.load(context.config_path), source_name,
        catalog=patchset.catalog(engine, directory=context.patches_root),
        catalog_directory=context.patches_root, experiment=experiment)
    return list(plan.patch_ids)


def touched_files(engine: str, patch_ids: list[str]) -> list[str]:
    """Files the named patches edit or create (relative to the source root), without applying anything."""
    from . import patchset
    from . import registry as patch_registry
    from ..core.context import ProjectContext

    patches_root = ProjectContext.resolve(engine=engine).patches_root
    selection = patchset.resolve_exact(engine, patch_ids, directory=patches_root, required_state=None)
    registry = patch_registry.load_registry(engine, patches_root)
    return sorted({patch.path for module in selection.modules
                   for patch in patch_registry.load_implementation(engine, registry.get(module.patch_id), root=patches_root)})


# ------------------------------------------------------------------------------------------------------ units
def units(tree: Path) -> dict[str, str]:
    """unit name -> its extra compile flags, as libr4d's build file lists them."""
    found = {}
    for line in (tree / SOURCE_DIR / "CMakeLists.txt").read_text(encoding="utf-8").splitlines():
        match = UNIT_LINE.match(line)
        if match:
            found[match.group(1)] = match.group(2).strip()
    return found


def _includes(path: Path, root: Path, seen: set[Path]) -> set[Path]:
    if path in seen or not path.is_file():
        return seen
    seen.add(path)
    for name in INCLUDE.findall(path.read_text(encoding="utf-8", errors="replace")):
        candidate = (path.parent / name)
        if not candidate.is_file():
            candidate = root / SOURCE_DIR / name
        if candidate.is_file():
            _includes(candidate.resolve(), root, seen)
    return seen


def affected_units(tree: Path, touched: list[str]) -> list[str]:
    """The units whose source, directly or through a local include, is one of the files the patches edit."""
    touched_paths = {(tree / rel).resolve() for rel in touched if rel.startswith(SOURCE_DIR + "/")}
    result = []
    for unit in sorted(units(tree)):
        source = tree / SOURCE_DIR / (unit + ".hip")
        if not source.is_file():
            source = tree / SOURCE_DIR / (unit + ".cpp")
        if source.is_file() and (_includes(source.resolve(), tree, set()) & touched_paths):
            result.append(unit)
    return result


# ------------------------------------------------------------------------------------------------------ gates
def compiler(engine: str) -> Path | None:
    """Find the same named ROCm SDK as the recipe, never a generic PATH clang.

    An explicit ROCM_PATH selects the SDK for an already-resolved build environment.
    For a standalone check, a unique SDK root from the engine's platforms suffices.
    Missing or ambiguous SDK configuration is a skipped compile, not a fallback.
    """
    base = os.environ.get("ROCM_PATH")
    if not base:
        from ..core import config
        from ..core.context import ProjectContext
        try:
            recipes = config.load(ProjectContext.resolve(engine=engine).config_path)
        except (OSError, ValueError):
            return None
        roots = {platform.sdk_root for platform in recipes.platforms.values()
                 if platform.sdk_root}
        if len(roots) != 1:
            return None
        base = roots.pop()
    candidate = Path(base) / "lib" / "llvm" / "bin" / "clang++"
    return candidate if candidate.is_file() else None


def gate1(engine: str, tree: Path) -> dict[str, list[str]]:
    from ..engine_adapters import radiance_bump

    failures: dict[str, list[str]] = {}
    for component in components.load_all(paths.REPO_ROOT, engine).values():
        if radiance_bump.is_rewriter(component):
            failures.update(radiance_bump.rewrite_drift(component, tree))
    return failures


def _command(clang: Path, arch: Arch, tree: Path, unit: str, flags: str,
             *, mode: str, side: str, scratch: Path) -> list[str]:
    source_dir = tree / SOURCE_DIR
    file = source_dir / (unit + ".hip")
    if not file.is_file():
        file = source_dir / (unit + ".cpp")
    argv = [str(clang), "-x", "hip", f"--offload-arch={arch.name}", "-std=gnu++17", "-ffp-contract=off",
            "-D__HIP_PLATFORM_AMD__=1", "-D__HIP_ROCclr__=1", "-I", str(source_dir), "-I", str(tree / "abi"),
            "-I", str(tree / "kernelcommon")]
    argv += flags.split()
    argv += {"host": ["--cuda-host-only"], "device": ["--cuda-device-only"]}[side]
    if mode == "syntax":
        argv += ["-fsyntax-only"]
    else:
        argv += ["-O3", "-c", "-o", str(scratch / f"{arch.name}-{unit}-{side}.o")]
    return argv + [str(file)]


def source_package(tree: Path, into: Path, rocm: Path, arch: str) -> Path:
    """The part of find_package(radiance) a plugin's configure needs, made from the source tree: no engine build exists yet."""
    into.mkdir(parents=True)
    (into / "radianceConfig.cmake").write_text(f"""set(RAD_HIP_FOUND ON)
set(RAD_GPU_TARGETS {arch})
find_library(RAD_HIP_RUNTIME amdhip64 HINTS ENV ROCM_PATH PATH_SUFFIXES lib lib64)
set(RADIANCE_HOME "${{CMAKE_BINARY_DIR}}/radiance_home")
set(RAD_PLUGIN_OUT "${{RADIANCE_HOME}}")
add_library(radiance::abi INTERFACE IMPORTED)
set_target_properties(radiance::abi PROPERTIES
  INTERFACE_COMPILE_DEFINITIONS "RAD_DEFAULT_HOME=\\"/usr/local/share/radiance\\";RAD_HAVE_HIP=1;__HIP_PLATFORM_AMD__=1"
  INTERFACE_INCLUDE_DIRECTORIES "{tree.as_posix()}/abi;{rocm.as_posix()}/include")
include("{tree.as_posix()}/cmake/RadAddPlugin.cmake")
rad_hip_rule_fixes()
""", encoding="utf-8")
    return into


def rocm_root(clang: Path) -> Path:
    """The ROCm install ``clang`` belongs to: the nearest folder above it that holds the HIP headers."""
    for candidate in clang.parents:
        if (candidate / "include" / "hip").is_dir():
            return candidate
    raise ComposeError(f"no ROCm root above {clang}: expected include/hip")


def composed_units(engine: str, name: str, clang: Path, tree: Path, into: Path, arch: str) -> list[tuple[str, list[str]]]:
    """Configure component ``name`` against ``tree`` and return (source file, compile argv without output) per unit."""
    component = components.load_all(paths.REPO_ROOT, engine)[name]
    build = into / "build"
    rocm = rocm_root(clang)
    env = dict(os.environ, ROCM_PATH=str(rocm))
    done = subprocess.run(
        ["cmake", "-S", str(component.root), "-B", str(build), "-G", "Ninja", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
         "-DBUILD_TESTING=OFF", f"-DRADIANCE_SRC={tree.resolve()}", f"-Dradiance_DIR={source_package(tree.resolve(), into / 'package', rocm, arch)}",
         f"-DCMAKE_HIP_COMPILER={clang}", f"-DCMAKE_CXX_COMPILER={clang}", f"-DCMAKE_HIP_ARCHITECTURES={arch}",
         f"-DCMAKE_PREFIX_PATH={rocm}"], capture_output=True, text=True, env=env)
    if done.returncode != 0:
        raise ComposeError(f"{name} does not configure against this composition:\n" + (done.stderr or done.stdout)[-1500:])
    units_found = []
    for entry in json.loads((build / "compile_commands.json").read_text(encoding="utf-8")):
        argv = shlex.split(entry["command"])
        at = argv.index("-o")
        del argv[at:at + 2]
        argv.remove("-c")
        argv.remove(entry["file"])
        units_found.append((entry["file"], argv))
    return units_found


def _dependencies(file: str, argv: list[str], tree: Path, build: Path) -> set[Path]:
    """The files one unit reads, a file of the component's rewritten copy named as the tree's file it was made from."""
    host = ["--cuda-host-only"] if "hip" in argv else []
    done = subprocess.run(argv + host + ["-M", file], capture_output=True, text=True, cwd=build)
    if done.returncode != 0:
        raise ComposeError(" | ".join([l for l in done.stderr.splitlines() if "error" in l][:3] or [done.stderr[-300:]]))
    rewritten = (build / "r4d-src").resolve()
    found = set()
    for word in done.stdout.split(":", 1)[1].replace("\\\n", " ").split():
        path = (build / word).resolve()
        if path.is_relative_to(rewritten):
            path = (tree / SOURCE_DIR / path.relative_to(rewritten)).resolve()
        found.add(path)
    return found


def _compile_composed(engine: str, arch: Arch, clang: Path, tree: Path, touched: list[str], mode: str, scratch: Path,
                      report: Report, executor: ThreadPoolExecutor) -> None:
    wanted = {(tree / rel).resolve() for rel in touched}
    read: set[Path] = set()
    for name in arch.composed_by:
        into = scratch / f"{arch.name}-{name}"
        try:
            composed = composed_units(engine, name, clang, tree, into, arch.name)
        except ComposeError as exc:
            report.checked.append(f"{arch.name} {name} (configure)")
            report.compile_failures.append(f"{arch.name} {name} (configure): {exc}")
            continue
        _compile_units(arch, name, composed, tree, wanted, mode, into, report, read, executor)
    # The libr4d coverage inventory describes gfx11 only. RDNA2 has its own upstream kernel set.
    if arch.name == "gfx1100":
        _judge_coverage(engine, arch, tree, touched, read, report)


def not_built(engine: str) -> dict[str, str]:
    path = paths.REPO_ROOT / "engines" / engine / NOT_BUILT_FILE
    if not path.is_file():
        return {}
    entries = tomllib.loads(path.read_text(encoding="utf-8"))
    return {unit: reason for reason, units_of in ((g["reason"], g["units"]) for g in entries["group"]) for unit in units_of}


def _judge_coverage(engine: str, arch: Arch, tree: Path, touched: list[str], compiled: set[Path], report: Report) -> None:
    """``compiled``: the files read by the units this pass compiled. A pass that covers less than the patches affect fails."""
    listed = not_built(engine)
    for unit in affected_units(tree, touched):
        sources = {(tree / SOURCE_DIR / (unit + suffix)).resolve() for suffix in (".hip", ".cpp")}
        if sources & compiled:
            if unit in listed:
                report.compile_failures.append(f"{arch.name} coverage: {unit} is listed in {NOT_BUILT_FILE} but a gfx11 plugin compiles it")
        elif unit in listed:
            report.not_composed.append(f"{arch.name} {unit}: {listed[unit]}")
        else:
            report.compile_failures.append(f"{arch.name} coverage: the patches affect {unit} and no gfx11 plugin compiled it; "
                                           f"build it, or list it with the reason in {NOT_BUILT_FILE}")


def _compile_units(arch: Arch, name: str, composed: list[tuple[str, list[str]]], tree: Path, wanted: set[Path], mode: str,
                   into: Path, report: Report, read: set[Path], executor: ThreadPoolExecutor) -> None:
    build = into / "build"

    def check(entry):
        index, (file, command) = entry
        targets = [a for a in command if a.startswith("--offload-arch=")]
        if targets and f"--offload-arch={arch.name}" not in targets:
            return set(), []
        argv = [a for a in command if not a.startswith("--offload-arch=") or a == f"--offload-arch={arch.name}"]
        unit = f"{arch.name} {name}/{Path(file).stem}"
        try:
            deps = _dependencies(file, argv, tree.resolve(), build)
        except ComposeError as exc:
            return set(), [(f"{unit} (preprocess)", str(exc))]
        if not deps & wanted:
            return set(), []
        sides = (("host", ["--cuda-host-only"]), ("device", ["--cuda-device-only"])) if "hip" in argv else (("host", []),)
        results = []
        for side, flags in sides:
            output = ["-fsyntax-only"] if mode == "syntax" else ["-c", "-o", str(into / f"{index}-{side}.o")]
            label = f"{unit} ({side} pass, {mode})"
            results.append((label, compile_error(argv + flags + output + [file], cwd=build)))
        return deps, results

    for deps, results in executor.map(check, enumerate(composed)):
        read.update(deps)
        collect_passes(report, results)


def compile_error(argv: list[str], *, cwd: Path | None = None) -> str | None:
    done = subprocess.run(argv, capture_output=True, text=True, cwd=cwd)
    if done.returncode == 0:
        return None
    errors = [line for line in done.stderr.splitlines() if "error" in line][:3]
    return " | ".join(errors or [done.stderr[-300:]])


def collect_passes(report: Report, results) -> None:
    for label, error in results:
        report.checked.append(label)
        if error is not None:
            report.compile_failures.append(f"{label}: {error}")


def compile_gate(engine: str, tree: Path, touched: list[str], arches: list[str], mode: str, report: Report,
                 *, jobs: int = 1) -> None:
    clang = compiler(engine)
    if clang is None:
        report.skipped = "no ROCm clang++ found (set ROCM_PATH): compile gates skipped"
        return
    selected = affected_units(tree, touched)
    if any(ARCHES[a].composed_by for a in arches) and shutil.which("cmake") is None:
        report.skipped = "no cmake on PATH: compile gates skipped"
        return
    all_units = units(tree)
    with tempfile.TemporaryDirectory(prefix="compose-check-") as tmp, ThreadPoolExecutor(max_workers=jobs) as executor:
        for arch_name in arches:
            arch = ARCHES[arch_name]
            if arch.composed_by:
                _compile_composed(engine, arch, clang, tree, touched, mode, Path(tmp), report, executor)
                continue

            def check(pass_spec):
                unit, side = pass_spec
                argv = _command(clang, arch, tree, unit, all_units[unit], mode=mode, side=side, scratch=Path(tmp))
                return f"{arch.name} {unit} ({side} pass, {mode})", compile_error(argv)

            targets = ((unit, side) for unit in selected for side in ("host", "device"))
            collect_passes(report, executor.map(check, targets))
    if not report.checked:
        report.skipped = "the patches touch no unit of these architectures: compile gates have nothing to check"


def run(engine: str, *, tree: Path, touched: list[str], arches: list[str], mode: str, jobs: int = 1) -> Report:
    report = Report()
    report.gate1 = gate1(engine, tree)
    if report.gate1:
        return report                      # a drifted tree fails before any compile
    if mode != "none":
        compile_gate(engine, tree, touched, arches, mode, report, jobs=jobs)
    return report


def render(report: Report) -> str:
    lines = []
    for name, problems in sorted(report.gate1.items()):
        for problem in problems:
            lines.append(f"NATIVE_REWRITE_DRIFT: {name}: {problem}")
    for failure in report.compile_failures:
        lines.append(f"COMPOSITION_COMPILE_FAILED: {failure}")
    for unit in report.not_composed:
        lines.append(f"NOTE: touched but not in that architecture's composition: {unit}")
    if report.skipped:
        lines.append(f"SKIPPED: {report.skipped}")
    if report.checked and report.ok:
        lines.append(f"compose-check: {len(report.checked)} compile pass(es) clean")
    lines.append("compose-check: " + ("PASS" if report.ok and not (report.skipped and not report.checked) else
                                      "FAIL" if not report.ok else "PASS (gate 1 only; compile gates skipped)"))
    return "\n".join(lines)


def main(args) -> int:
    engine = args.engine
    if args.jobs < 1:
        print("compose-check: --jobs must be positive", file=sys.stderr)
        return 2
    out = Path(args.tree) if args.tree else Path(tempfile.mkdtemp(prefix="compose-check-tree-"))
    cleanup = not args.tree and not args.keep
    try:
        if args.tree:
            touched = [t for t in (args.touched or [])]
        else:
            source = args.source if args.source is not None else engines.load(paths.REPO_ROOT, engine).promotion_source
            ids = list(production_ids(engine, source, args.experiment)) if source else []
            ids += [p for p in args.patch or [] if p not in ids]
            by_patch = materialize_tree(engine, ids, out)
            wanted = args.only_patch or list(by_patch)
            touched = sorted({f for patch_id in wanted for f in by_patch.get(patch_id, [])})
        report = run(engine, tree=out, touched=touched, arches=args.arch.split(","), mode=args.compile, jobs=args.jobs)
        print(render(report), file=sys.stderr if not report.ok else sys.stdout)
        if args.json:
            print(json.dumps({"gate1": report.gate1, "compile_failures": report.compile_failures,
                              "checked": report.checked, "skipped": report.skipped, "ok": report.ok}))
        if args.require_compile and not report.checked:
            print("compose-check: FAIL (--require-compile and nothing was compiled)", file=sys.stderr)
            return 1
        return 0 if report.ok else 1
    finally:
        if cleanup:
            shutil.rmtree(out, ignore_errors=True)
