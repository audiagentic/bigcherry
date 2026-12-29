"""Read-only upstream pin triage: changed anchors, exact source drift and patch exposure.

The shared upstream *bare mirror* is the only persistent state this command may
update (to fetch a missing ref). The vendor checkout and controller are never
checked out, patched or written.
"""

from __future__ import annotations

import difflib
import re
import shutil
import subprocess
import tempfile
import tomllib
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..core import component_coupling, components, engines, paths
from ..core.context import ProjectContext
from ..engine_adapters import adapter, radiance_bump
from ..patch import registry as patch_registry
from ..source import upstream
from . import pin_repair
from .pin import recipes_path


class PinTriageError(RuntimeError):
    """Usage or environment error (exit 2); an anchor drift is not an error."""


def _git(mirror: Path, *args: str) -> str:
    try:
        return upstream._git(mirror, *args)
    except upstream.UpstreamError as exc:
        raise PinTriageError(str(exc)) from exc


def _revision(mirror: Path, ref: str) -> str:
    # Fetch only when needed. In particular, do not fetch or touch the vendor
    # checkout if both refs are already in the shared mirror.
    try:
        return _git(mirror, "rev-parse", "--verify", f"{ref}^{{commit}}").strip()
    except PinTriageError:
        warning = upstream.sync_mirror_ref(mirror, ref)
        if warning:
            raise PinTriageError(warning)
        return _git(mirror, "rev-parse", "--verify", f"{ref}^{{commit}}").strip()


def _rewriters(engine: str) -> dict[str, components.Component]:
    return {
        name: component
        for name, component in components.load_all(paths.REPO_ROOT, engine).items()
        if radiance_bump.is_rewriter(component)
    }


def _rewrite_anchors(engine: str, changed: list[str], mirror: Path, before: str, after: str) -> dict[str, list[str]]:
    """Intersect changed upstream sources with native block and textual rules.

    Textual rules apply to every rewritten source, not a fixed named file.
    Check their find-side text in either revision of each changed file.
    """
    declared = _rewriters(engine)
    rw = _rewriter() if declared else None
    anchored: dict[str, set[str]] = defaultdict(set)
    for name, component in sorted(declared.items()):
        if not radiance_bump.is_rewriter(component):
            continue
        source = radiance_bump.REWRITE_SOURCE + "/"
        native = component.root / radiance_bump.REWRITE_NATIVE
        rules_file = component.root / radiance_bump.REWRITE_RULES
        native_files = {
            source + p.name[:-3]: f"{name}/native/{p.name}"
            for p in native.glob("*.rw")
        } if native.is_dir() else {}
        rules = [rule.find for rule in rw.rule_entries(rules_file)] if rules_file.is_file() else []
        for file in changed:
            if not file.startswith(source):
                continue
            if file in native_files:
                anchored[file].add(native_files[file])
            if rules:
                texts = []
                for revision in (before, after):
                    try:
                        texts.append(_git(mirror, "show", f"{revision}:{file}"))
                    except PinTriageError:
                        pass  # added/deleted file
                if any(rule in text for rule in rules for text in texts):
                    anchored[file].add(f"{name}/{radiance_bump.REWRITE_RULES}")
    return {file: sorted(anchors) for file, anchors in sorted(anchored.items())}


def _patch_anchors(engine: str, changed: list[str], context: ProjectContext) -> dict[str, list[str]]:
    registry = patch_registry.load_registry(engine, context.patches_root)
    changed_set = set(changed)
    touched: dict[str, set[str]] = defaultdict(set)
    for descriptor in registry.descriptors:
        for patch in patch_registry.load_implementation(engine, descriptor, root=context.patches_root):
            path = Path(patch.path).as_posix()
            if path in changed_set:
                touched[path].add(descriptor.patch_id)
    return {file: sorted(patch_ids) for file, patch_ids in sorted(touched.items())}


def _rewriter():
    try:
        return radiance_bump.rewriter_module()
    except Exception as exc:
        raise PinTriageError(f"cannot load the rewrite script: {exc}") from exc


def _archive(mirror: Path, sha: str, dest: Path, *paths_: str) -> Path:
    """``git archive`` of ``sha`` (the whole tree, or only ``paths_``) unpacked into ``dest``, outside the repository."""
    dest.mkdir(parents=True, exist_ok=True)
    archive = subprocess.Popen(
        ["git", "-C", str(mirror), "archive", sha, *paths_],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    assert archive.stdout is not None
    unpack = subprocess.run(["tar", "-x", "-C", str(dest)], stdin=archive.stdout, check=False, capture_output=True, text=True)
    archive.stdout.close()
    archive_error = archive.communicate()[1].decode("utf-8", errors="replace")
    if archive.returncode or unpack.returncode:
        raise PinTriageError(f"cannot extract {sha}: {archive_error.strip()} {unpack.stderr.strip()}")
    return dest


def _patch_sequence(engine: str, context: ProjectContext) -> list[tuple[str, Any]]:
    """The production composition's file patches, in application order (the composition gate's own selection)."""
    from ..patch import compose_check, patchset

    source = engines.load(paths.REPO_ROOT, engine).promotion_source
    if not source:
        return []
    ids = compose_check.production_ids(engine, source)
    selection = patchset.resolve_exact(engine, ids, directory=context.patches_root, required_state=None)
    registry = patch_registry.load_registry(engine, context.patches_root)
    return [
        (module.patch_id, file_patch)
        for module in selection.modules
        for file_patch in patch_registry.load_implementation(engine, registry.get(module.patch_id), root=context.patches_root)
    ]


def rewrite_inputs(context: ProjectContext, root: Path, out: Path) -> Path:
    """Stage managed edits of existing kernel units before their native rewrites.

    Keep the pristine tree for patch triage. New files still go through the
    post-rebase composition check. A failed patch transaction leaves the
    pristine anchors visible and is diagnosed by the patch check itself.
    """
    from ..patch import apply as patcher

    source = radiance_bump.REWRITE_SOURCE
    edits = [fp for _, fp in _patch_sequence(context.engine, context)
             if Path(fp.path).parent == Path(source) and (root / fp.path).is_file()]
    if not edits:
        return root
    shutil.copytree(root / source, out / source)
    common = "kernelcommon"      # a rules file may also rewrite a header of this folder (`# also-source:`)
    if (root / common).is_dir():
        shutil.copytree(root / common, out / common)
    results = patcher.apply_all(edits, out)
    return out if all(result.ok for result in results) else root


def _repair(engine: str, context: ProjectContext, old_root: Path, new_root: Path, scratch: Path) -> dict[str, Any]:
    verified: list[dict[str, Any]] = []
    manual: list[dict[str, Any]] = []
    declared = _rewriters(engine)
    try:
        if declared:
            rw = _rewriter()
            before = rewrite_inputs(context, old_root, scratch / "old")
            after = rewrite_inputs(context, new_root, scratch / "new")
            for name, component in sorted(declared.items()):
                native = component.root / radiance_bump.REWRITE_NATIVE
                done, left = pin_repair.rewrite_repairs(
                    rw, name, component.root / radiance_bump.REWRITE_RULES, native if native.is_dir() else None,
                    before / radiance_bump.REWRITE_SOURCE, after / radiance_bump.REWRITE_SOURCE, scratch / name)
                verified += done
                manual += left
        done, left = pin_repair.patch_repairs(_patch_sequence(engine, context), old_root, new_root)
    except PinTriageError:
        raise
    except Exception as exc:
        raise PinTriageError(f"the repair pass could not run: {exc}") from exc
    verified += done
    manual += left
    return {"note": pin_repair.NOTE, "verified": verified, "manual": manual}


def _drift(
    engine: str, context: ProjectContext, mirror: Path, from_sha: str, target_sha: str, *, repair: bool,
) -> tuple[dict[str, list[str]], list[dict[str, Any]], list[str], dict[str, Any] | None]:
    # Without the repair pass only the rewritten source is needed; the repair pass also checks the managed patches,
    # which need both whole trees. Engines with neither need no archive at all.
    if not _rewriters(engine) and not repair:
        return {}, [], [], None
    with tempfile.TemporaryDirectory(prefix="pin-triage-") as work:
        scope = () if repair else (radiance_bump.REWRITE_SOURCE,)
        root = _archive(mirror, target_sha, Path(work) / "target", *scope)
        failures: dict[str, list[str]] = {}
        patch_owned: list[str] = []
        if _rewriters(engine):
            try:
                checks = adapter(engine).source_drift_checks(context, root)
                for check in checks:
                    # Coupling is checked with the full target ls-tree and ABI separately; owned origins by origin_drift.
                    if check.id == "component-coupling" or check.id.startswith("owned-origins"):
                        continue
                    for file, problems in check.run().items():
                        failures.setdefault(file, []).extend(problems)
                failures, patch_owned = adapter(engine).split_patch_created(context, root, failures)
            except Exception as exc:
                raise PinTriageError(f"source drift check could not run: {exc}") from exc
        findings = [{"anchor": file, "failure": problem} for file, problems in sorted(failures.items()) for problem in problems]
        repaired = None
        if repair:
            current = _archive(mirror, from_sha, Path(work) / "current")
            repaired = _repair(engine, context, current, root, Path(work) / "scratch")
        return failures, findings, patch_owned, repaired


def _commit_exists(mirror: Path, sha: str) -> bool:
    try:
        _git(mirror, "rev-parse", "--verify", f"{sha}^{{commit}}")
        return True
    except PinTriageError:
        return False


def _path_exists(mirror: Path, sha: str, path: str) -> bool:
    try:
        _git(mirror, "cat-file", "-e", f"{sha}:{path}")
        return True
    except PinTriageError:
        return False


def _is_ancestor(mirror: Path, ancestor: str, descendant: str) -> bool:
    return subprocess.run(["git", "-C", str(mirror), "merge-base", "--is-ancestor", ancestor, descendant], capture_output=True).returncode == 0


def function_text(source: str, name: str) -> list[str]:
    """The text of every definition of ``name`` (``Class::member``) in a C++ source, in file order (overloads too).

    A definition starts at a line in column 0 holding ``name(`` whose signature opens a body before any ``;`` (a declaration
    is skipped); it ends at the next line starting with ``}``, or on its own line when the whole body is on it."""
    lines = source.split("\n")
    found: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line[:1].isspace() or f"{name}(" not in line or line.startswith(("//", "/*", " *", "#")):
            i += 1
            continue
        head = line.split(f"{name}(", 1)[0]
        if head and not head.endswith((" ", "*", "&", "~")):
            i += 1                                   # another name ending in this one (Other_plan( for plan()
            continue
        j = i
        while j < len(lines) and "{" not in lines[j] and not lines[j].rstrip().endswith(";"):
            j += 1
        if j >= len(lines) or "{" not in lines[j]:
            i = j + 1                                # a declaration
            continue
        if lines[j].rstrip().endswith("}") and lines[j].count("{") == lines[j].count("}"):
            end = j                                  # the whole body on one line
        else:
            end = j + 1
            while end < len(lines) and not lines[end].startswith("}"):
                end += 1
        found.append("\n".join(lines[i:end + 1]))
        i = end + 1
    return found


def defined_functions(source: str) -> list[str]:
    """The ``Class::member`` names defined in column 0 of a C++ source, in file order, each once."""
    names: list[str] = []
    for match in re.finditer(r"^[A-Za-z_][^\n;{]*?\b((?:[A-Za-z_]\w*::)+~?[A-Za-z_]\w*)\(", source, re.M):
        if match.group(1) not in names and function_text(source, match.group(1)):
            names.append(match.group(1))
    return names


def _function_drift(mirror: Path, unit: dict[str, Any], to_sha: str) -> tuple[str, str]:
    """The verdict of a unit that lists ``functions``: on the text of those functions only, not on the rest of the file.

    With ``pattern`` (a regular expression), the unit also claims every function at the target whose text matches it:
    one that does and is not listed (upstream added one, or started writing there) is a ``candidate`` too."""
    old = _git(mirror, "show", f"{unit['last-integrated']}:{unit['upstream-path']}")
    new = _git(mirror, "show", f"{to_sha}:{unit['upstream-path']}")
    blocked, changed, added = [], [], []
    if unit.get("pattern"):
        pattern = re.compile(unit["pattern"])
        added = [name for name in defined_functions(new) if name not in unit["functions"]
                    and any(pattern.search(text) for text in function_text(new, name))]
    for name in unit["functions"]:
        before, after = function_text(old, name), function_text(new, name)
        if not before or not after or len(before) != len(after):
            blocked.append(f"{name} ({len(before)} definition(s) at the last integrated commit, {len(after)} at the target)")
        elif before != after:
            changed.append(name)
    if blocked:
        return "blocked", "not found as before: " + "; ".join(blocked)
    if changed or added:
        return "candidate", "; ".join(([f"upstream changed {', '.join(changed)}"] if changed else []) +
                                      ([f"not listed but matching {unit['pattern']}: {', '.join(added)}"] if added else []))
    return "clean", ""


def _origin_roots(root: Path, engine: str) -> dict[str, Path]:
    """Every directory that may hold an ``origins.toml``: the declared components, and the component directories whose
    sources the engine compiles itself (named by a ``build.repo-paths`` file, as kv-cache is), which have no
    ``component.toml`` because nothing builds them on their own."""
    found = {name: component.root for name, component in components.load_all(root, engine).items()}
    layout = engines.load(root, engine)
    base = Path(layout.patches).parent / "components"
    for _, relative in layout.repo_paths:
        parts = Path(relative).relative_to(base).parts if Path(relative).is_relative_to(base) else ()
        if len(parts) > 1:
            found.setdefault(parts[0], root / base / parts[0])
    return found


def origin_drift(engine: str, mirror: Path, to_sha: str, *, root: Path | None = None) -> list[dict[str, Any]]:
    """What upstream did, since the last integrated commit, to each unit a component owns (``origins.toml``).

    ``clean``: the origin path is unchanged between the last integrated commit and the target. ``candidate``: it changed, with
    the commits and a diff stat; the owned copy needs a three-way merge or a decision. ``blocked``: the declaration cannot be
    checked (a commit missing from the mirror, the path absent at the last integrated commit) or upstream renamed or removed the
    path (the new name is reported when git sees a rename). A unit that lists ``functions`` (upstream functions our code
    replaces or edits) is judged on the text of those functions only: one that changed is a ``candidate``, one gone or
    no longer found as many times as before is ``blocked``, and a change elsewhere in the file leaves it ``clean``."""
    root = root or paths.REPO_ROOT
    out: list[dict[str, Any]] = []
    for name, component_root in sorted(_origin_roots(root, engine).items()):
        origins = component_root / "origins.toml"
        if not origins.is_file():
            continue
        try:
            units = tomllib.loads(origins.read_text(encoding="utf-8")).get("unit", [])
        except tomllib.TOMLDecodeError as exc:
            out.append({"component": name, "unit": "-", "state": "blocked", "reason": f"origins.toml is not valid TOML: {exc}"})
            continue
        for unit in units:
            item: dict[str, Any] = {"component": name, "unit": unit.get("name", "?"), "path": unit.get("upstream-path", ""),
                                    "last_integrated": unit.get("last-integrated", ""), "commits": [], "state": "clean", "reason": ""}
            missing = [k for k in ("name", "upstream-path", "owned-source", "base-commit", "last-integrated", "strategy") if not unit.get(k)]
            if missing:
                item.update(state="blocked", reason=f"origins.toml unit lacks {', '.join(missing)}")
            elif not (component_root / unit["owned-source"]).is_file():
                item.update(state="blocked", reason=f"owned source {unit['owned-source']} does not exist")
            elif not _commit_exists(mirror, unit["base-commit"]) or not _commit_exists(mirror, unit["last-integrated"]):
                item.update(state="blocked", reason="the base or last integrated commit is not in the upstream mirror")
            elif not _is_ancestor(mirror, unit["last-integrated"], to_sha):
                item.update(state="blocked", reason="the last integrated commit is not an ancestor of the target")
            elif not _path_exists(mirror, unit["last-integrated"], unit["upstream-path"]):
                item.update(state="blocked", reason=f"{unit['upstream-path']} does not exist at the last integrated commit (wrong path)")
            elif not _path_exists(mirror, to_sha, unit["upstream-path"]):
                renamed = [line.split("\t") for line in _git(mirror, "diff", "--name-status", "-M", unit["last-integrated"], to_sha).splitlines()
                           if line.startswith("R")]
                moved = next((r[2] for r in renamed if len(r) == 3 and r[1] == unit["upstream-path"]), None)
                item.update(state="blocked", reason=(f"upstream renamed {unit['upstream-path']} to {moved}" if moved else
                                                     f"upstream removed {unit['upstream-path']} (or renamed it beyond git's similarity)"))
            elif unit.get("functions") is not None and (not isinstance(unit["functions"], list) or not unit["functions"]):
                item.update(state="blocked", reason="origins.toml unit's functions must be a non-empty list of names")
            elif unit.get("functions"):
                state, reason = _function_drift(mirror, unit, to_sha)
                if state != "clean":
                    item["commits"] = _git(mirror, "log", "--format=%h %s", f"{unit['last-integrated']}..{to_sha}", "--",
                                           unit["upstream-path"]).splitlines()
                item.update(state=state, reason=reason)
            else:
                # The verdict is the file: a change that was reverted leaves nothing to merge. The commits are for the reader.
                differs = subprocess.run(["git", "-C", str(mirror), "diff", "--quiet", unit["last-integrated"], to_sha, "--", unit["upstream-path"]],
                                         capture_output=True).returncode != 0
                if differs:
                    log = _git(mirror, "log", "--format=%h %s", f"{unit['last-integrated']}..{to_sha}", "--", unit["upstream-path"]).splitlines()
                    item.update(state="candidate", commits=log, reason=f"the origin path differs ({len(log)} upstream commit(s) touch it)")
            out.append(item)
    return out


def _shadow_candidates(current: Path, target: Path, root: Path) -> dict[str, list[str]]:
    """Screen row literals, including macro arguments. The built shadow gate confirms active rows."""
    import re

    def literals(files):
        return {name for path in files for name in re.findall(
            r'"([a-zA-Z_][a-zA-Z_0-9]*)"', path.read_text(encoding="utf-8", errors="replace"))}

    def base(name):
        return name.removeprefix("bc_").removesuffix("_bc")

    listed = tomllib.loads((root / "reference/shadows.toml").read_text())["shadow"]

    def upstream_rows(tree, upstream):
        return {base(name) for source in ("libgeneric", upstream)
                for name in literals((tree / source).glob("*rows*.*"))}

    candidates = {}
    providers = [(name, name.removesuffix("-bc"), name) for name in ("libr2d-bc", "libr3d-bc", "libr4d-bc")]
    providers.extend([("libexchange_gfx11", "libr3d", "kernel-shared/exchange"),
                      ("libexchange", "libr4d", "kernel-shared/exchange")])
    for library, upstream, source in providers:
        added = upstream_rows(target, upstream) - upstream_rows(current, upstream)
        component = root / "components" / source
        ours = literals(path for path in component.rglob("*") if path.suffix in {".cpp", ".h", ".inc", ".hip"})
        known = {entry["row"] for entry in listed if entry["library"] == library}
        hits = sorted(name for name in ours - known if base(name) in added)
        if hits:
            candidates[library] = hits
    return candidates


def _triage_patches(context: ProjectContext, ids: list[str], tree: Path, sha: str) -> tuple[list[str], list[dict[str, Any]]]:
    """Probe in memory, then apply only the dependency-closed subset to the untouched archive."""
    from ..patch import patchset, rebase

    selection = patchset.resolve_exact(context.engine, ids, directory=context.patches_root, required_state=None)
    probes, good = rebase.quarantine_fixed_point(
        context.engine, selection, tree, context_lines=0, previous_revision=None, revision=sha, overlay_texts={})
    omitted = []
    for module in selection.modules:
        probe = probes[module.patch_id]
        if probe.patch_id in good:
            continue
        omitted.append({
            "patch_id": probe.patch_id, "status": probe.status,
            "blocked_by": [dep for dep in probe.requires if dep in probes and dep not in good],
            "edits": [{"path": file.path, "edit_id": edit.edit_id, "reason": edit.reason_code}
                      for file in probe.files for edit in file.edits if edit.reason_code],
        })
    return list(good), omitted


def _compose(context: ProjectContext, current_sha: str, sha: str, abi: int | None) -> dict[str, Any]:
    from ..core import config
    from ..patch import compose_check

    engine = context.engine
    declared = components.load_all(paths.REPO_ROOT, engine)
    mismatch = {name: component.coupling["abi-version"] for name, component in declared.items()
                if component.coupling and component.coupling["abi-version"] != abi}
    sources = {}
    with tempfile.TemporaryDirectory(prefix="pin-compose-", dir=context.work_root) as work:
        target = _archive(context.upstream_repo, sha, Path(work) / "target")
        current = _archive(context.upstream_repo, current_sha, Path(work) / "current")
        shadows = _shadow_candidates(current, target, paths.REPO_ROOT / "engines" / engine)
        for name in sorted(config.load(context.config_path).sources):
            ids = compose_check.production_ids(engine, name)
            cell = sources[name] = {"patches": len(ids), "composed": [], "omitted": [], "errors": [],
                                     "checked": 0, "syntax_checks": {}}
            if not ids:
                continue
            with tempfile.TemporaryDirectory(dir=work) as scratch:
                tree = shutil.copytree(target, Path(scratch) / "src", symlinks=True)
                try:
                    good, cell["omitted"] = _triage_patches(context, ids, tree, sha)
                    if not good:
                        continue
                    touched = compose_check.apply_to_tree(engine, good, tree)
                    cell["composed"] = good
                    files = sorted({path for group in touched.values() for path in group})
                    arches = list(radiance_bump.COMPOSITION_ARCHES)
                    report = compose_check.run(engine, tree=tree, touched=files, arches=arches, mode="syntax")
                except compose_check.ComposeError as exc:
                    cell["errors"].append(str(exc))
                    continue
                cell["checked"] = len(report.checked)
                cell["errors"].extend(f"{file}: {error}" for file, errors in report.gate1.items() for error in errors)
                cell["errors"].extend(report.compile_failures)
                if report.skipped:
                    cell["errors"].append(report.skipped)
                if not report.gate1 and not report.skipped:
                    for arch in arches:
                        count = sum(label.startswith(arch + " ") and " pass, " in label for label in report.checked)
                        cell["syntax_checks"][arch] = count
                        if not count:
                            cell["errors"].append(f"{arch}: no compile pass")
    return {"sources": sources, "abi_mismatch": mismatch, "shadow_candidates": shadows,
            "ok": abi is not None and not shadows and not any(s["errors"] or s["omitted"] for s in sources.values())}


def run(*, engine: str, target_ref: str, context: ProjectContext | None = None, repair: bool = True,
        compose: bool = False) -> dict[str, Any]:
    context = context or ProjectContext.resolve(engine=engine)
    mirror = context.upstream_repo
    if not (mirror / "HEAD").is_file():
        raise PinTriageError(f"shared upstream bare mirror does not exist: {mirror}")
    try:
        current = tomllib.loads(recipes_path(engine).read_text(encoding="utf-8"))["pinned"]
        if not isinstance(current, str) or not current:
            raise ValueError("pinned must be a nonempty string")
    except (OSError, tomllib.TOMLDecodeError, KeyError, ValueError) as exc:
        raise PinTriageError(f"cannot read current pin for {engine}: {exc}") from exc

    from_sha, to_sha = _revision(mirror, current), _revision(mirror, target_ref)
    commits = _git(mirror, "rev-list", "--count", f"{from_sha}..{to_sha}").strip()
    stat = _git(mirror, "diff", "--stat", from_sha, to_sha).strip()
    changed = sorted(filter(None, _git(mirror, "diff", "--name-only", from_sha, to_sha).splitlines()))
    rewrites = _rewrite_anchors(engine, changed, mirror, from_sha, to_sha)
    patches = _patch_anchors(engine, changed, context)
    subjects = _git(
        mirror, "log", "--format=%h %s", f"{from_sha}..{to_sha}", "--",
        "core/mem", "core/runtime", "core/engine.cpp",
    ).splitlines()
    failures, findings, patch_owned, repaired = _drift(engine, context, mirror, from_sha, to_sha, repair=repair)
    # RUM02-07: the exact target source inventory also checks every owned
    # component's declared headers, build inputs and plugin ABI. Read-only:
    # no vendor checkout and no patch/materialisation side effects.
    upstream_paths = set(_git(mirror, "ls-tree", "-r", "--name-only", to_sha).splitlines())
    abi_header = _git(mirror, "show", f"{to_sha}:abi/rad_abi.h") if "abi/rad_abi.h" in upstream_paths else ""
    abi_match = radiance_bump._ABI_DECLARATION.search(abi_header)
    # A missing ABI header is an inventory failure, not an exception that
    # prevents the rest of read-only triage (including minimal test mirrors).
    abi = int(abi_match.group(1)) if abi_match else None
    couplings = {
        name: errors
        for name, component in components.load_all(paths.REPO_ROOT, engine).items()
        if (errors := component_coupling.problems(
            component, upstream_paths=upstream_paths, upstream_abi=abi,
            patch_root=context.patches_root))
    }
    drift_count = sum(map(len, failures.values()))
    origins = origin_drift(engine, mirror, to_sha)
    origin_open = [o for o in origins if o["state"] != "clean"]
    verdict = ("patches-affected" if patches else
               "drift-only" if drift_count else
               "coupling-affected" if couplings else
               "origin-affected" if origin_open else "clean")
    composition = _compose(context, from_sha, to_sha, abi) if compose else None
    if composition and not composition["ok"]:
        verdict = "composition-affected"
    return {
        **({"composition": composition} if composition else {}),
        "engine": engine, "current_pin": current, "target": target_ref,
        "current_sha": from_sha, "target_sha": to_sha,
        "commit_count": int(commits), "diff_stat": stat, "changed_files": changed,
        "rewrite_anchors": rewrites, "patch_anchors": patches,
        "core_commit_subjects": subjects, "drift_failures": failures, "patch_owned_rewrites": patch_owned,
        "drift_details": findings, "repair": repaired,
        "coupling_failures": couplings, "upstream_abi": abi, "origin_drift": origins,
        "verdict": verdict,
        "counts": {
            "changed_files": len(changed), "rewrite_anchor_files": len(rewrites),
            "patch_target_files": len(patches), "drift_failures": drift_count, "coupling_failures": sum(map(len, couplings.values())),
            "origin_candidates": sum(o["state"] == "candidate" for o in origins), "origin_blocked": sum(o["state"] == "blocked" for o in origins),
            "repair_verified": len(repaired["verified"]) if repaired else 0, "repair_manual": len(repaired["manual"]) if repaired else 0,
        },
    }


def _diff(old: str, new: str) -> list[str]:
    return [line.rstrip("\n") for line in difflib.unified_diff(
        old.splitlines(keepends=True), new.splitlines(keepends=True), n=0, lineterm="\n") if not line.startswith(("---", "+++"))]


def _format_candidate(source: str, candidate: dict[str, Any]) -> str:
    if candidate.get("rejected"):
        return f"      rejected candidate: {max(1, candidate['new_find'].count(chr(10)))}-line find (--json has it)"
    if "line" in candidate:
        return f"      candidate {source}:{candidate['line']}: {candidate['text']}"
    return f"      candidate find {candidate['new_find']!r} replace {candidate['new_replace']!r} in {', '.join(candidate['files'])}"


def _format_repair(repair: dict[str, Any]) -> list[str]:
    lines = [f"  anchor repairs ({repair['note']}):"]
    for item in repair["verified"]:
        lines.append(f"    verified {item['anchor']}: {item['reason']}")
        lines.extend(f"      find {line}" for line in _diff(item["old_find"], item["new_find"]))
        lines.extend(f"      replace {line}" for line in _diff(item["old_replace"], item["new_replace"]))
    for item in repair["manual"]:
        # The upstream change is the useful part: the hunk's changed lines, else the nearest target lines.
        # --json carries the whole hunk and every candidate.
        lines.append(f"    manual {item['anchor']}: {item['reason']}")
        changed = [line for line in item["hunk"].splitlines()[2:] if line.startswith(("+", "-"))]
        lines.extend(f"      {line}" for line in changed)
        if not changed:
            lines.extend(_format_candidate(item["source"], candidate) for candidate in item["candidates"])
    if not repair["verified"] and not repair["manual"]:
        lines.append("    none needed")
    return lines


def format_report(report: dict[str, Any]) -> str:
    lines = [
        (f"pin-triage: {report['engine']} {report['current_pin']} -> {report['target']} "
        f"({report['commit_count']} commits)"),
        f"  diff: {report['diff_stat'].splitlines()[-1] if report['diff_stat'] else 'no changes'}",
        "  rewritten-source anchors:",
    ]
    lines.extend(
        f"    {file}: {', '.join(anchors)}" for file, anchors in report["rewrite_anchors"].items()
    )
    if not report["rewrite_anchors"]:
        lines.append("    none")
    lines.append("  managed patch targets:")
    lines.extend(
        f"    {file}: {', '.join(patches)}" for file, patches in report["patch_anchors"].items()
    )
    if not report["patch_anchors"]:
        lines.append("    none")
    lines.append("  core memory/runtime/engine commits:")
    lines.extend(f"    {subject}" for subject in report["core_commit_subjects"])
    if not report["core_commit_subjects"]:
        lines.append("    none")
    lines.append("  exact rewrite drift:")
    for item in report["drift_details"]:
        lines.append(f"    {item['anchor']}: {item['failure']}")
    if not report["drift_details"]:
        lines.append("    none")
    if report.get("repair") is not None:
        lines.extend(_format_repair(report["repair"]))
    if report["patch_owned_rewrites"]:
        lines.append("  rewrite rules for sources a managed patch creates (checked on the patched tree after rebase, not here):")
        lines.extend(f"    {file}" for file in report["patch_owned_rewrites"])
    if "coupling_failures" in report:
        lines.append(f"  component coupling (target plugin ABI {report['upstream_abi']}):")
        for name, issues in sorted(report["coupling_failures"].items()):
            lines.extend(f"    {name}: {issue}" for issue in issues)
        if not report["coupling_failures"]:
            lines.append("    all declared upstream component dependencies present")
    if report.get("origin_drift"):
        lines.append("  owned units (origins.toml):")
        for item in report["origin_drift"]:
            lines.append(f"    {item['component']}/{item['unit']}: {item['state']}" + (f" ({item['reason']})" if item["reason"] else ""))
            lines.extend(f"      {c}" for c in item["commits"][:10])
    if composition := report.get("composition"):
        lines.append(f"  target plugin ABI {report['upstream_abi']}, pin-bump updates {composition['abi_mismatch']}")
        for library, names in composition["shadow_candidates"].items():
            lines.append(f"  {library} possible new shadows (verify in built library): {', '.join(names)}")
        for source, cell in composition["sources"].items():
            lines.append(f"  {source}: {len(cell['composed'])}/{cell['patches']} patches composed, {cell['checked']} checks")
            if cell["syntax_checks"]:
                lines.append("    syntax checks: " + ", ".join(f"{k} {v}" for k, v in cell["syntax_checks"].items()))
            for patch in cell["omitted"]:
                blockers = ", ".join(patch["blocked_by"])
                lines.append(f"    {patch['patch_id']}: {patch['status']}" + (f" (requires {blockers})" if blockers else ""))
                lines.extend(f"      {e['path']} {e['edit_id']}: {e['reason']}" for e in patch["edits"])
            lines.extend(f"    {error}" for error in cell["errors"])
    counts = report["counts"]
    lines.append(
        f"  verdict: {report['verdict']} (rewrite anchors {counts['rewrite_anchor_files']}, "
        f"patch targets {counts['patch_target_files']}, drift failures {counts['drift_failures']})"
    )
    return "\n".join(lines)
