"""Engine components: BigCherry-owned source built against an engine's pinned source and installed into its runtime.

A component is declared by ``component.toml`` in a directory the engine lists under ``[components]`` in its
``engine.toml`` (RAD01 PR 5; docs/archive/radiance/PLATFORM_DESIGN.md decision 2). It is not a patch: it
never modifies the vendor tree. Its runtime settings (the environment variables it reads) are declared with a
default and a status, so profiles and experiments can be checked against them instead of free-form strings.
"""

from __future__ import annotations

import hashlib
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from . import engines

SCHEMA = 1
DECLARATION = "component.toml"
STATUSES = ("production", "validated", "experimental", "evaluated", "diagnostic", "tuning")
#: statuses that claim the setting is fit to be on by default; a non-off default in one of them needs evidence
PROMOTED = ("production", "validated")
#: default values that mean the setting is off
OFF_VALUES = ("", "0", "off", "false")


class ComponentError(ValueError):
    """A component declaration is missing or malformed."""


@dataclass(frozen=True)
class Setting:
    name: str
    default: str
    status: str
    summary: str
    #: a regular expression the server log matches when the setting's path ran; empty when there is none
    activation: str = ""
    #: repo-relative run.json captures (ab-benchmark --server-config) that prove the setting; see promotion_problems
    evidence: tuple[str, ...] = ()
    #: the serving manifest v1 field (JSON pointer, as the registry writes it) this setting became. Such a setting is no
    #: longer an environment variable any process reads: it names the default and the description of that manifest field.
    manifest: str = ""


@dataclass(frozen=True)
class Component:
    name: str
    engine: str
    root: Path
    targets: tuple[str, ...]
    built_against: str
    outputs: tuple[str, ...]
    settings: dict[str, Setting]
    #: CMake cache values for the component's configure; {engine_source} and {targets} are substituted
    configure: tuple[tuple[str, str], ...] = ()
    #: components whose build must finish before this one starts (component.toml [build] after); the build driver runs
    #: every other pair concurrently
    build_after: tuple[str, ...] = ()
    #: CMake targets that build the component's offline tests; the bump gate builds them and runs ctest (MEN10 step f)
    test_targets: tuple[str, ...] = ()
    #: Immutable Radiance upstream/header/ABI coupling declarations.
    coupling: dict[str, tuple[str, ...] | str | int] = field(default_factory=dict)
    #: unproven kernels (KSR11): built beside the shipped home, never packed into a release
    experimental: bool = False
    #: CMake targets of this component that the engine's own tree builds (component.toml [build] engine-targets); empty
    #: when the component is configured and built in a tree of its own
    engine_targets: tuple[str, ...] = ()

    def content_digest(self) -> str:
        """sha256 over every file of the component (path and bytes), the identity a build binds."""
        digest = hashlib.sha256()
        for path in sorted(p for p in self.root.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
            digest.update(path.relative_to(self.root).as_posix().encode("utf-8") + b"\0")
            digest.update(path.read_bytes() + b"\0")
        return digest.hexdigest()


def _strings(value: object, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value or not all(isinstance(v, str) and v for v in value):
        raise ComponentError(f"{where} must be a non-empty list of strings")
    return tuple(value)


def load(root: Path, engine: str) -> Component:
    """Load and validate ``<root>/component.toml`` for ``engine``. Fails closed."""
    path = root / DECLARATION
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ComponentError(f"no component declaration at {path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ComponentError(f"{path} is not valid TOML: {exc}") from exc
    if data.get("schema") != SCHEMA:
        raise ComponentError(f"{path}: unsupported schema {data.get('schema')!r} (expected {SCHEMA})")
    name = data.get("name")
    if name != root.name:
        raise ComponentError(f"{path}: name {name!r} must match its directory {root.name!r}")
    if data.get("engine") != engine:
        raise ComponentError(f"{path}: engine {data.get('engine')!r} is not {engine!r}, the engine listing it")
    unknown = sorted(set(data) - {"schema", "name", "engine", "targets", "built-against", "outputs", "setting", "build", "test", "coupling", "experimental"})
    if unknown:
        raise ComponentError(f"{path}: unknown key(s): {', '.join(unknown)}")
    built_against = data.get("built-against")
    if not isinstance(built_against, str) or not built_against:
        raise ComponentError(f"{path}: built-against must name the engine revision the component is written against")
    settings: dict[str, Setting] = {}
    raw = data.get("setting", {})
    if not isinstance(raw, dict):
        raise ComponentError(f"{path}: [setting.*] must be tables")
    for key, body in raw.items():
        where = f"{path}: setting.{key}"
        if not isinstance(body, dict) or not {"default", "status", "summary"} <= set(body) or set(body) - {
            "default", "status", "summary", "activation", "evidence", "manifest"}:
            raise ComponentError(f"{where} must have default, status and summary, and may have activation, evidence and manifest")
        evidence = body.get("evidence", [])
        if not isinstance(evidence, list) or not all(isinstance(e, str) and e for e in evidence):
            raise ComponentError(f"{where}: evidence must be a list of run.json paths")
        if not all(isinstance(v, str) for k, v in body.items() if k != "evidence"):
            raise ComponentError(f"{where}: every field but evidence must be a string")
        if body["status"] not in STATUSES:
            raise ComponentError(f"{where}: status {body['status']!r} is not one of {', '.join(STATUSES)}")
        settings[key] = Setting(key, body["default"], body["status"], body["summary"], body.get("activation", ""), tuple(evidence), body.get("manifest", ""))
    test = data.get("test", {})
    if not isinstance(test, dict) or set(test) - {"targets"}:
        raise ComponentError(f"{path}: [test] may only declare targets")
    test_targets = _strings(test["targets"], f"{path}: test.targets") if "targets" in test else ()
    # A missing declaration is allowed for older fixture/other-engine readers,
    # but the bump coupling gate rejects it for each Radiance component.
    raw_coupling = data.get("coupling", {})
    names = {"upstream-headers", "upstream-files", "upstream-source-globs",
             "patch-provided-files", "protocol-flags", "owned-flags", "runtime-env"}
    required = names | {"abi-version"}
    if not isinstance(raw_coupling, dict):
        raise ComponentError(f"{path}: [coupling] must be a table")
    if "coupling" in data and (set(raw_coupling) - required - {"option-registry", "wire-constants"} or required - set(raw_coupling)):
        raise ComponentError(f"{path}: [coupling] must declare exactly {', '.join(sorted(required))} and optional option-registry and wire-constants")
    coupling: dict[str, tuple[str, ...] | str | int] = {}
    if "coupling" in data:
        for key in names:
            values = raw_coupling[key]
            if not isinstance(values, list) or any(not isinstance(v, str) or not v for v in values) or len(set(values)) != len(values):
                raise ComponentError(f"{path}: coupling.{key} must be distinct nonempty strings")
            if key in {"upstream-files", "upstream-source-globs", "patch-provided-files"}:
                if any(v.startswith("/") or ".." in Path(v).parts or "\\" in v for v in values):
                    raise ComponentError(f"{path}: coupling.{key} must use relative upstream source paths")
            if key == "upstream-headers" and any("/" in v or "\\" in v or v in {".", ".."} for v in values):
                raise ComponentError(f"{path}: coupling.{key} must use header basenames")
            if key in {"protocol-flags", "owned-flags"} and any(not re.fullmatch(r"--[a-z][a-z0-9-]*", v) for v in values):
                raise ComponentError(f"{path}: coupling.{key} must use --option names")
            if key == "runtime-env" and any(not re.fullmatch(r"[A-Z][A-Z0-9_]*", v) for v in values):
                raise ComponentError(f"{path}: coupling.{key} must use environment variable names")
            coupling[key] = tuple(values)
        abi = raw_coupling["abi-version"]
        if not isinstance(abi, int) or isinstance(abi, bool) or abi < 1:
            raise ComponentError(f"{path}: coupling.abi-version must be a positive integer")
        coupling["abi-version"] = abi
        option_registry = raw_coupling.get("option-registry", "")
        if not isinstance(option_registry, str) or option_registry.startswith("/") or ".." in Path(option_registry).parts:
            raise ComponentError(f"{path}: coupling.option-registry must be a relative path string")
        coupling["option-registry"] = option_registry
        wire = raw_coupling.get("wire-constants", [])
        if not isinstance(wire, list) or any(not isinstance(x, str) or not re.fullmatch(
                r"[a-zA-Z0-9_./-]+::[a-zA-Z][a-zA-Z0-9_]* = (?:0x[0-9a-fA-F]+|[0-9]+)", x)
                or ".." in Path(x.split("::", 1)[0]).parts for x in wire) or len(set(wire)) != len(wire):
            raise ComponentError(f"{path}: coupling.wire-constants must be unique relative-file::symbol = numeric-value entries")
        coupling["wire-constants"] = tuple(wire)
    build_table = data.get("build", {})
    if not isinstance(build_table, dict) or set(build_table) - {"configure", "after", "engine-targets"}:
        raise ComponentError(f"{path}: [build] may only declare configure, after and engine-targets")
    after = build_table.get("after", [])
    if not isinstance(after, list) or not all(isinstance(v, str) and v and v != name for v in after) or len(set(after)) != len(after):
        raise ComponentError(f"{path}: build.after must be distinct names of other components")
    experimental = data.get("experimental", False)
    if not isinstance(experimental, bool):
        raise ComponentError(f"{path}: experimental must be true or false")
    outputs = _strings(data.get("outputs"), f"{path}: outputs")
    if experimental and any(not re.fullmatch(r"kernels/[A-Za-z0-9_-]+\.so", output) for output in outputs):
        raise ComponentError(f"{path}: an experimental component's outputs must be kernels/<name>.so")
    return Component(
        experimental=experimental,
        name=name,
        engine=engine,
        root=root,
        targets=_strings(data.get("targets"), f"{path}: targets"),
        built_against=built_against,
        outputs=outputs,
        settings=settings,
        test_targets=test_targets,
        coupling=coupling,
        configure=tuple(sorted((str(k), str(v)) for k, v in (build_table.get("configure", {}) or {}).items())),
        build_after=tuple(after),
        engine_targets=(_strings(build_table["engine-targets"], f"{path}: build.engine-targets")
                        if "engine-targets" in build_table else ()),
    )


def load_all(repo_root: Path, engine: str) -> dict[str, Component]:
    """Every component ``engine`` declares, by name."""
    layout = engines.load(repo_root, engine)
    declared = {name: load(repo_root / relative, engine) for name, relative in layout.components}
    for name, component in declared.items():
        missing = [after for after in component.build_after if after not in declared]
        if missing:
            raise ComponentError(f"component {name}: build.after names unknown component(s) {', '.join(missing)}")
        if not component.experimental:
            for dependency in component.build_after:
                if declared[dependency].experimental:
                    raise ComponentError(f"component {name}: build.after names experimental component {dependency}")
    build_order(declared)   # a cycle fails here, at load, not in the middle of a build
    return declared


def with_build_dependencies(declared: dict[str, Component], only: set[str] | tuple[str, ...]) -> dict[str, Component]:
    """`only` plus every component they declare in `build.after`, transitively (a selected component is never built without
    what must be built before it)."""
    wanted, todo = set(), list(only)
    while todo:
        n = todo.pop()
        if n not in wanted:
            wanted.add(n)
            todo.extend(declared[n].build_after)
    return {name: component for name, component in declared.items() if name in wanted}


def build_order(declared: dict[str, Component]) -> list[list[str]]:
    """The components in build waves: wave N holds those whose every `after` is in an earlier wave (names sorted, so
    the result is deterministic). Raises ComponentError on a cycle or an `after` that names a component not in
    `declared` (a partial selection must carry the dependencies it needs; build_runtime adds them)."""
    waves: list[list[str]] = []
    done: set[str] = set()
    todo = dict(declared)
    while todo:
        for n, c in todo.items():
            unknown = [a for a in c.build_after if a not in declared]
            if unknown:
                raise ComponentError(f"component {n}: build.after names {', '.join(unknown)}, which is not among the components to build")
        ready = sorted(n for n, c in todo.items() if all(a in done for a in c.build_after))
        if not ready:
            raise ComponentError("build.after forms a cycle among: " + ", ".join(sorted(todo)))
        waves.append(ready)
        done.update(ready)
        for n in ready:
            del todo[n]
    return waves


def repin_components(repo_root: Path, engine: str, ref: str, *, abi: int | None = None) -> list[Path]:
    """Declare every component of ``engine`` as written against ``ref``: updates its revision and declared ABI, so
    comments and formatting survive, and returns the declarations it changed. A bump moves the pin and these together;
    the component tests fail when they disagree."""
    changed = []
    for _, relative in engines.load(repo_root, engine).components:
        path = repo_root / relative / DECLARATION
        text = path.read_text(encoding="utf-8")
        new, count = re.subn(r'^(built-against\s*=\s*)"[^"]*"', rf'\g<1>"{ref}"', text, count=1, flags=re.MULTILINE)
        if count != 1:
            raise ComponentError(f"{path}: no built-against line to move to {ref}")
        if abi is not None and "abi-version" in tomllib.loads(text).get("coupling", {}):
            new, count = re.subn(r'^(\s*abi-version[ \t]*=[ \t]*)[0-9]+(?=[ \t]*(?:#|$))',
                                 rf'\g<1>{abi}', new, flags=re.MULTILINE)
            if count != 1 or tomllib.loads(new)["coupling"]["abi-version"] != abi:
                raise ComponentError(f"{path}: cannot update coupling.abi-version")
        if new != text:
            path.write_text(new, encoding="utf-8")
            changed.append(path)
    return changed


def check_environment(declared: dict[str, Component], environment: dict[str, str], *, production: bool) -> list[str]:
    """Problems with ``environment`` (variables a profile or experiment sets) against every component's settings: a
    variable no component declares, a value equal to its owner's default (a profile restates nothing), and - for a
    production profile - a setting whose status is not production."""
    owners = {key: component for component in declared.values() for key in component.settings}
    problems = []
    for key, value in sorted(environment.items()):
        component = owners.get(key)
        if component is None:
            if key.startswith("R3_"):
                problems.append(f"{key} is not a setting any component declares")
            continue
        setting = component.settings[key]
        if value == setting.default:
            problems.append(f"{key}={value} restates {component.name}'s default")
        if production and setting.status not in PROMOTED:
            problems.append(f"{key} is {setting.status} in {component.name}; a production profile may not set it")
    return problems


def _effective(arm: dict, name: str, default: str) -> str:
    return arm.get("settings", {}).get(name, default)


def _evidence_problem(setting: Setting, run: dict) -> str | None:
    """None when this run.json varies ``setting`` alone between two arms, the arm at the setting's default carries an
    ``executed`` activation record against the other, and the capture is a clean, completed run."""
    arms = run.get("arm_variables")
    if not isinstance(arms, dict) or len(arms) < 2:
        return "no arm_variables with two or more arms"
    activation = run.get("setting_activation", {})
    for subject, variables in arms.items():
        if _effective(variables, setting.name, setting.default) != setting.default:
            continue
        for control, other in arms.items():
            if control == subject or _effective(other, setting.name, setting.default) == setting.default:
                continue
            others = {k for k in set(variables.get("settings", {})) | set(other.get("settings", {}))
                      if _effective(variables, k, "") != _effective(other, k, "")}
            if others != {setting.name} or variables.get("environment") != other.get("environment"):
                continue
            record = activation.get(subject, {}).get(setting.name)
            if not isinstance(record, dict) or record.get("status") != "executed":
                return f"arm {subject} (setting at its default) has no 'executed' activation record for {setting.name}"
            if any(r.get("returncode") != 0 for r in run.get("runs", []) if r.get("mode") in (subject, control)) or (
                    run.get("quality") is not None and not run["quality"].get("passed", False)):
                return "the capture has a failed cell or a failed quality gate"
            return None
    return f"no two arms differ in {setting.name} alone with one at the default {setting.default!r}"


def promotion_problems(component: Component, repo_root: Path) -> tuple[list[str], list[str]]:
    """(problems, warnings) for the settings' promotion lifecycle (MEN11), the same lightweight tier as a patch.

    A setting whose status is ``validated`` must name evidence; so must one that is ``production`` with a default other
    than off/0 (a ``production`` setting without evidence is a warning: it predates the lifecycle and nothing
    demotes it silently). Each evidence path is a ``run.json`` of an ab-benchmark capture that exists, has the
    setting as its only varied variable between two arms, shows an ``executed`` activation record for it, and has no
    failed cell. Balanced separation and greedy identity/quality are read from that capture, not re-checked here.
    ``experimental``, ``evaluated``, ``diagnostic`` and ``tuning`` settings are not judged. Evidence on a setting
    that is not promoted is still checked when present.
    """
    import json

    problems: list[str] = []
    warnings: list[str] = []
    for setting in component.settings.values():
        where = f"{component.name}:{setting.name}"
        on_by_default = setting.default.lower() not in OFF_VALUES
        needs = setting.status == "validated" or (setting.status == "production" and on_by_default)
        if not setting.evidence:
            if needs:
                (problems if setting.status == "validated" else warnings).append(
                    f"{where} is {setting.status} with default {setting.default!r} and names no evidence")
            continue
        for relative in setting.evidence:
            path = repo_root / relative
            try:
                run = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                problems.append(f"{where}: evidence {relative} is not a readable run.json ({exc})")
                continue
            reason = _evidence_problem(setting, run)
            if reason:
                problems.append(f"{where}: evidence {relative}: {reason}")
    return problems, warnings
