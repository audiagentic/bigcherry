"""Build cache garbage collection: automatic retention and manual removal of old, unused, content-addressed build trees.

Only builds/<source-slice>/<build-plan-id> directories are eligible. A build is kept while a visible process uses it, an
installed release, active plan or recent task link points at it, a live build-plan lock exists, or it is younger than the age limit
(and, if asked, among the newest K of its recipe). Everything else is reclaimable: run manifests, run records and stored
serving manifests are history and never pin a build. Inventory is read-only; apply takes the build-plan ResourceLock,
deletes the tree (links and special files inside are unlinked, never followed) and journals each removal.
Sources are never deleted by this module.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
import tomllib
import uuid
from collections.abc import Callable
from pathlib import Path

from . import tree_activity
from .resources import ResourceError, ResourceLock


class BuildGCError(RuntimeError):
    pass


def _cache_id(name: str) -> bool:
    # The build cache only owns content-addressed source slices and plans.
    return re.fullmatch(r"[0-9a-f]{32}", name) is not None


def _inside(path: str, directory: Path) -> bool:
    """A component-boundary path match, not a substring/prefix match."""
    if not path.startswith("/"):
        return False
    path = path.removesuffix(" (deleted)")
    normalized = os.path.normpath(path)
    base = str(directory.resolve())
    return normalized == base or normalized.startswith(base + os.sep)


def _outside_cgroup_namespace(proc: Path) -> bool:
    """True when the process lives outside this cgroup namespace (cgroup path
    escapes ours with "/..", cgroup v1 or v2). Unreadable means unknown, so
    in scope."""
    try:
        lines = (proc / "cgroup").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return False
    paths = [line.split(":", 2)[2] for line in lines if line.count(":") >= 2]
    return bool(paths) and all(path == "/.." or path.startswith("/../") for path in paths)


def _proc_references(proc_root: Path, owner_uid: int) -> tuple[list[tuple[str, str]], list[str]]:
    """One /proc scan for all builds, including open descriptors and mappings.

    Builds are made and used only by the work root's owner inside this
    container, so only that user's processes in this cgroup namespace are in
    scope. Other users' processes (kernel threads, daemons) and processes
    outside the namespace (the host, other containers: their cgroup path
    escapes ours with a leading "/..") cannot hold one and are not inspected.
    Disappearing PIDs are normal; an unreadable *surviving* in-scope process
    (or one whose cgroup cannot be read) is not proof of inactivity and
    fails closed.
    """
    refs: list[tuple[str, str]] = []
    errors: list[str] = []
    try:
        processes = [p for p in proc_root.iterdir() if p.name.isdecimal() and p.is_dir()]
    except OSError as exc:
        return refs, [f"cannot enumerate {proc_root}: {exc}"]
    for proc in processes:
        pid = proc.name
        try:
            if proc.stat().st_uid != owner_uid:
                continue
        except OSError:
            continue  # exited while scanning
        if _outside_cgroup_namespace(proc):
            continue
        for name in ("exe", "cwd"):
            try:
                target = os.readlink(proc / name)
                if target.startswith("/"):
                    refs.append((target, f"live process {pid} {name}"))
            except FileNotFoundError:
                continue
            except OSError as exc:
                if proc.exists():
                    errors.append(f"cannot inspect process {pid} {name}: {exc}")
        try:
            with os.scandir(proc / "fd") as directory:
                for fd in directory:
                    try:
                        target = os.readlink(fd.path)
                        if target.startswith("/"):
                            refs.append((target, f"live process {pid} open file"))
                    except FileNotFoundError:
                        continue
                    except OSError as exc:
                        if proc.exists():
                            errors.append(f"cannot inspect process {pid} fd: {exc}")
        except FileNotFoundError:
            pass
        except OSError as exc:
            if proc.exists():
                errors.append(f"cannot inspect process {pid} open files: {exc}")
        try:
            with (proc / "maps").open(encoding="utf-8", errors="replace") as maps:
                for line in maps:
                    fields = line.split(maxsplit=5)
                    if len(fields) == 6:
                        target = fields[5].strip()
                        if target.startswith("/"):
                            refs.append((target, f"live process {pid} map"))
        except FileNotFoundError:
            pass
        except OSError as exc:
            if proc.exists():
                errors.append(f"cannot inspect process {pid} maps: {exc}")
    return refs, errors


def _process_users(root: Path, proc_root: Path) -> dict[Path, list[str]]:
    """Index one current snapshot of visible process references by build directory."""
    proc_refs, _ = _proc_references(proc_root, root.stat().st_uid)   # a visible process keeps its build; unreadable ones do not block

    base = root / "builds"
    proc_by_build: dict[Path, list[str]] = {}
    prefix = str(base) + os.sep
    for target, reason in proc_refs:
        normalized = os.path.realpath(target.removesuffix(" (deleted)"))
        if normalized.startswith(prefix):
            parts = normalized[len(prefix):].split(os.sep)
            if len(parts) >= 2:
                proc_by_build.setdefault(base / parts[0] / parts[1], []).append(reason)
    return proc_by_build


def _active_plans(active: Path) -> dict[str, list[str]]:
    refs: dict[str, list[str]] = {}
    for plan in active.rglob("*.md"):
        for identity in set(re.findall(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])", plan.read_text())):
            refs.setdefault(identity, []).append(f"active plan {plan.name}")
    return refs


def _task_root() -> Path | None:
    from . import paths

    # The shared workspace puts projects/<project>/workspaces and tmp/<project> side by side.
    for project in paths.REPO_ROOT.parents:
        if project.parent.name == "projects":
            return project.parent.parent / "tmp" / project.name
    return None


def _linked_builds(root: Path, now: float) -> tuple[dict[Path, str], list[str]]:
    """Walk real directories only. A link pins its target while the containing folder is fresh."""
    links: dict[Path, str] = {}
    errors: list[str] = []
    builds = root / "builds"
    cutoff = now - 7 * 86400
    for base in (root, _task_root()):
        if base is None or not base.is_dir() or base.is_symlink():
            continue
        stack = [(base, 0)]
        while stack:
            here, depth = stack.pop()
            try:
                fresh = here.stat().st_mtime >= cutoff
                with os.scandir(here) as entries:
                    for entry in entries:
                        if not depth and entry.name in {"builds", "sources", ".ccache", ".cc-stable"}:
                            continue
                        if entry.is_dir(follow_symlinks=False) and depth < 8:
                            stack.append((Path(entry.path), depth + 1))
                        if not fresh or not entry.is_symlink():
                            continue
                        try:
                            target = Path(entry.path).resolve()
                        except (OSError, RuntimeError) as exc:
                            errors.append(f"{entry.path}: {exc}")
                            continue
                        if target.is_relative_to(builds):
                            parts = target.relative_to(builds).parts
                            if len(parts) >= 2:
                                links.setdefault(builds.joinpath(*parts[:2]), f"recent link {entry.path}")
            except OSError as exc:
                errors.append(f"{here}: {exc}")
    return links, errors


def _installed_release_refs(root: Path) -> tuple[dict[str, list[str]], list[str]]:
    """Installed work-root release receipts pin their exact installed build."""
    releases = root / "releases"
    refs: dict[str, list[str]] = {}
    errors: list[str] = []
    if releases.is_symlink() or (releases.exists() and not releases.is_dir()):
        return refs, ["installed releases directory is untrusted"]
    if not releases.exists():
        return refs, errors
    try:
        for release in sorted(releases.iterdir()):
            try:
                if release.is_symlink() or not release.is_dir():
                    raise ValueError("untrusted release entry")
                receipt = release / "install.json"
                if receipt.is_symlink() or not receipt.is_file():
                    raise ValueError("missing or untrusted install.json")
                doc = json.loads(receipt.read_text(encoding="utf-8"))
                if not isinstance(doc, dict) or doc.get("tag") != release.name:
                    raise ValueError("invalid install receipt identity")
                slice_id, plan_id = doc.get("source_slice_id"), doc.get("plan_id")
                if (not isinstance(slice_id, str)
                        or re.fullmatch(r"[A-Za-z0-9_-]{1,100}", slice_id) is None
                        or not isinstance(plan_id, str)
                        or re.fullmatch(r"[0-9a-f]{32}", plan_id) is None):
                    raise ValueError("invalid install receipt build identity")
                expected = root / "builds" / slice_id / plan_id
                if doc.get("build_dir") != str(expected) or doc.get("source") not in ("ci", "record"):
                    raise ValueError("install receipt build path or source mismatch")
                refs.setdefault(str(expected), []).append(f"installed release {release.name}")
            except (OSError, ValueError, TypeError) as exc:
                errors.append(f"invalid installed release {release.name}: {exc}")
    except OSError as exc:
        errors.append(f"cannot enumerate installed releases: {exc}")
    return refs, errors


def _build_references(refs: dict[str, list[str]], build: Path) -> list[str]:
    keys = (build.name, f"{build.parent.name}/{build.name}",
            f"builds/{build.parent.name}/{build.name}", str(build))
    reasons = [reason for key in keys for reason in refs.get(key, ())]
    # MRC01 identity.build_id is the build metadata ID, not necessarily the
    # directory's build_plan_id. _age already refuses unsafe metadata.
    for metadata in build.glob("bigcherry-build-metadata-*.json"):
        try:
            if metadata.is_symlink():
                continue
            doc = json.loads(metadata.read_text(encoding="utf-8"))
            build_id = doc.get("build_id") if isinstance(doc, dict) else None
            if isinstance(build_id, str) and re.fullmatch(r"[0-9a-f]{32}", build_id):
                reasons.extend(refs.get(build_id, ()))
        except (OSError, ValueError, TypeError):
            pass  # _age protects malformed/unreadable sidecars
    for key, names in refs.items():
        if key.startswith("/") and _inside(key, build):
            reasons.extend(names)
    return list(dict.fromkeys(reasons))


def _age(build: Path, now: float) -> tuple[float, str, list[str]]:
    try:
        metadata = list(build.glob("bigcherry-build-metadata-*.json"))
        mtimes = [build.stat().st_mtime]
        marker = build / "last-used"
        if marker.is_file() and not marker.is_symlink():
            mtimes.append(marker.stat().st_mtime)
        if metadata:
            trimmed = True
            for path in metadata:
                if path.is_symlink() or not path.is_file():
                    return 0.0, "invalid", ["build metadata is not a regular file"]
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    if not isinstance(data, dict):
                        return 0.0, "invalid", ["build metadata is not an object"]
                    if (data.get("source_slice_id", build.parent.name) != build.parent.name
                            or data.get("build_plan_id", build.name) != build.name):
                        return 0.0, "invalid", ["build metadata identity disagrees with directory"]
                    trimmed = trimmed and data.get("trimmed") is True
                    mtimes.append(path.stat().st_mtime)
                except (OSError, ValueError) as exc:
                    return 0.0, "invalid", [f"unreadable build metadata: {exc}"]
            return (now - max(mtimes)) / 86400, "trimmed" if trimmed else "present-unverified", []
        return (now - max(mtimes)) / 86400, "missing", []
    except OSError as exc:
        return 0.0, "untrusted", [f"cannot determine build age: {exc}"]


def _validate_policy(policy) -> None:
    value = policy.min_age_days
    if (not isinstance(value, (float, int)) or not math.isfinite(value)
            or value < 0 or type(policy.newest_k) is not int or policy.newest_k < 0):
        raise ValueError("build GC retention policy must be finite and non-negative")



def inspect(root: Path, *, policy, now: float | None = None,
            measure: bool = True, blocked: str | None = None,
            proc_root: Path = Path("/proc"), owned_lock: str | None = None,
            active_root: Path | None = None, include_sources: bool = True) -> list[dict]:
    """Candidate/protected inventory. Non-build cache paths are read-only."""
    from . import retention
    from .retention import dir_size

    root = Path(root).resolve()
    now = time.time() if now is None else now
    _validate_policy(policy)
    records: list[dict] = []
    reasons_by_path: dict[Path, list[str]] = {}
    builds_by_recipe: dict[Path, list[tuple[Path, float]]] = {}

    def record(path: Path, kind: str, metadata: str, reasons: list[str],
               age_days: float | None = None) -> None:
        records.append({
            "kind": kind, "path": str(path), "metadata": metadata,
            "size_bytes": dir_size(path, allocated=True) if measure and path.is_dir() and not path.is_symlink() else None,
            "age_days": age_days,
            "action": "protected" if reasons else "candidate",
            "reasons": reasons or ["aged, unreferenced build; eligible for build GC"],
        })

    activity = tree_activity.cleanup_activity_blocker(root)
    blockers = [f"cleanup blocked: {why}" for why in (blocked, activity) if why]
    from . import paths
    references = _active_plans(active_root or paths.REPO_ROOT / "docs/planning/active")
    links, warnings = _linked_builds(root, now)
    for message in warnings:
        records.append({"path": str(root), "kind": "warning", "metadata": "unreadable",
                        "size_bytes": None, "age_days": None, "action": "warning", "reasons": [message]})
    installed_refs, _ = _installed_release_refs(root)
    for key, names in installed_refs.items():
        references.setdefault(key, []).extend(names)
    extra_refs, _ = retention.native_installed_build_refs(root)
    for key, names in extra_refs.items():
        references.setdefault(key, []).extend(names)
    try:
        mounts = _mount_points()
        mount_error = None
    except BuildGCError as exc:
        mounts = set()
        mount_error = str(exc)
    base = root / "builds"
    proc_by_build = _process_users(root, proc_root)
    if base.is_symlink() or (base.exists() and not base.is_dir()):
        record(base, "build", "untrusted", ["build cache root is not a trusted directory"])
    elif base.is_dir():
        try:
            for recipe in sorted(base.iterdir()):
                if recipe.is_symlink() or not recipe.is_dir():
                    record(recipe, "unclassified", "untrusted", ["unclassified build recipe or symlink"])
                    continue
                managed_recipe = _cache_id(recipe.name)
                if managed_recipe:
                    builds_by_recipe[recipe] = []
                for build in sorted(recipe.iterdir()):
                    if not managed_recipe:
                        record(build, "unclassified", "untrusted",
                               [f"non-content-addressed recipe: {recipe.name}"])
                        continue
                    if build.is_symlink() or not build.is_dir() or not _cache_id(build.name):
                        record(build, "unclassified", "untrusted",
                               ["non-build entry, symlink or invalid build-plan ID"])
                        continue
                    age, metadata, errors = _age(build, now)
                    builds_by_recipe[recipe].append((build, age))
                    reasons = list(errors)
                    if build in links:
                        reasons.append(links[build])
                    if age < policy.min_age_days:
                        reasons.append(f"younger than {policy.min_age_days:g} days ({age:.1f})")
                    reasons.extend(_build_references(references, build))
                    reasons.extend(proc_by_build.get(build, ()))
                    reasons.extend(blockers)
                    lock = ResourceLock(root / "resource-locks", f"build-{build.name}")
                    if (build.name != owned_lock and (lock.path.exists() or lock.path.is_symlink())
                            and not lock.dead_local_owner()):
                        reasons.append(f"build-plan resource lock exists: {lock.path.name}")
                    reasons_by_path[build] = list(dict.fromkeys(reasons))
                    record(build, "build", metadata, [], age)
            # Newest K per recipe, including any partial builds. They cannot
            # become candidates simply because another build was deleted.
            newest = {
                build for group in builds_by_recipe.values()
                for build, _ in sorted(group, key=lambda item: (item[1], item[0].name))[:policy.newest_k]
            } if policy.newest_k else set()
            for item in records:
                path = Path(item["path"])
                if path not in reasons_by_path:
                    continue
                reasons = reasons_by_path[path]
                if path in newest:
                    reasons.append(f"one of the newest {policy.newest_k} builds for recipe {path.parent.name}")
                if not reasons:
                    if mount_error:
                        reasons.append(mount_error)
                    else:
                        try:
                            _single_device_tree(path, mounts=mounts)
                        except BuildGCError as exc:
                            reasons.append(str(exc))
                if reasons:
                    item["action"] = "protected"
                    item["reasons"] = reasons
        except OSError as exc:
            # Inventory cannot be complete; all enumerated candidates must
            # be revoked, including those inspected before the error.
            for item in records:
                if item["kind"] == "build" and item["action"] == "candidate":
                    item["action"] = "protected"
                    item["reasons"] = [f"build listing incomplete: {exc}"]
            record(base, "build", "untrusted", [f"build listing incomplete: {exc}"])

    if not include_sources:
        return records

    source = root / "sources"
    if source.is_symlink() or (source.exists() and not source.is_dir()):
        record(source, "source", "untrusted", ["source cache is not a trusted directory"])
    elif source.is_dir():
        try:
            for entry in sorted(source.iterdir()):
                if (entry.is_file() and not entry.is_symlink()
                        and entry.name.endswith(".metadata.json")
                        and (source / entry.name[:-len(".metadata.json")]).is_dir()):
                    continue
                if entry.is_symlink() or not entry.is_dir():
                    record(entry, "source", "untrusted", ["unclassified source entry or symlink"])
                    continue
                sidecar = source / (entry.name + ".metadata.json")
                if sidecar.is_file() and not sidecar.is_symlink():
                    try:
                        metadata = "present-unverified" if isinstance(json.loads(sidecar.read_text()), dict) else "invalid"
                    except (OSError, ValueError):
                        metadata = "invalid"
                else:
                    metadata = "missing"
                record(entry, "source", metadata, ["source cache has read-only inventory; source GC is not authorised"])
        except OSError as exc:
            record(source, "source", "untrusted", [f"source listing incomplete: {exc}"])
    return records


def _mount_points(mountinfo: Path = Path("/proc/self/mountinfo")) -> set[Path]:
    """Decode Linux mountinfo paths, including same-device bind mount targets."""
    try:
        lines = mountinfo.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise BuildGCError(f"cannot inspect mount table: {exc}") from exc
    points: set[Path] = set()
    for line in lines:
        fields = line.split(" - ", 1)[0].split()
        if len(fields) < 5 or not fields[4].startswith("/"):
            raise BuildGCError("invalid mount table entry")
        decoded = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), fields[4])
        points.add(Path(decoded))
    return points


def _reject_build_mounts(build: Path, mounts: set[Path]) -> None:
    """Protect mounts from builds/ down to the candidate and its descendants.

    A mount at/above the work root is an explicit policy choice; a mount at
    builds/, the recipe, the candidate or any descendant is never eligible.
    """
    builds = build.parent.parent
    for mount in sorted(mounts):
        if mount.is_relative_to(builds) and (
                build.is_relative_to(mount) or mount.is_relative_to(build)):
            raise BuildGCError(f"mount point on build GC path: {mount}")


def _single_device_tree(path: Path, *, mounts: set[Path] | None = None) -> None:
    """Refuse a symlinked build and any mount point in or above it. Symlinks, special files and files of other
    filesystems inside the tree are fine: removal unlinks them and never follows a link."""
    if mounts is None:
        mounts = _mount_points()
    try:
        if path.is_symlink():
            raise BuildGCError(f"symlinked build: {path}")
        _reject_build_mounts(path, mounts)
    except OSError as exc:
        raise BuildGCError(f"cannot verify build tree: {exc}") from exc


def _remove_build_tree(path: Path) -> str | None:
    """Delete the build directory. Symlinks and special files inside are unlinked, never followed."""
    import shutil

    if path.parent.parent.name != "builds" or path.is_symlink() or not path.is_dir():
        raise BuildGCError(f"not a build directory: {path}")
    _reject_build_mounts(path, _mount_points())
    shutil.rmtree(path)
    return None


GIB = 1024 ** 3


def _trim(build: Path) -> int:
    """Remove rebuildable products only. Preserve the original last-use timestamps."""
    from .retention import dir_size

    _single_device_tree(build)
    records: dict[Path, dict] = {}
    paths = list(build.glob("bigcherry-build-metadata-*.json"))
    if not paths:
        raise BuildGCError("build records disappeared")
    before = dir_size(build, allocated=True)
    original = build.stat()
    keep = set()
    for record in paths:
        if record.is_symlink() or not record.is_file():
            raise BuildGCError("unsafe metadata")
        data = json.loads(record.read_text(encoding="utf-8"))
        records[record] = data
        keep.update(Path(key).name for key in data.get("runtime_artifacts", {}))
        keep.add(record.stem.removeprefix("bigcherry-build-metadata-"))

    # A stopped trim must never leave a reusable test/component record.
    # Publish every marker before unlinking even the first object.
    for record, data in records.items():
        stamp = record.stat()
        temp = build / f".trim-{uuid.uuid4().hex}"
        with temp.open("x", encoding="utf-8") as out:
            json.dump({**data, "trimmed": True}, out, indent=2, sort_keys=True)
            out.write("\n")
        os.utime(temp, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        temp.replace(record)

    def fail(error: OSError) -> None:
        raise error

    for directory, folders, files in os.walk(build, onerror=fail):
        folders[:] = [name for name in folders if name not in {
            "runtime-prefix", "radiance_home", "experimental_home", "generated-inputs",
        }]
        parts = Path(directory).relative_to(build).parts
        fixture = any(name.startswith("bc-session-fixture-") for name in parts)
        for name in files:
            path = Path(directory) / name
            if name in keep or path.is_symlink() or not path.is_file():
                continue
            test = re.fullmatch(r"(?:.+_test(?:_part[0-9]+)?|test_.+|bc_fake_engine)(?:[.]exe)?", name)
            if (name.endswith((".o", ".a")) or (test and os.access(path, os.X_OK))
                    or (fixture and not name.endswith((".log", ".txt")))):
                path.unlink()
    os.utime(build, ns=(original.st_atime_ns, original.st_mtime_ns))
    return max(0, before - dir_size(build, allocated=True))


def automatic(root: Path, *, blocked_check: Callable[[], str | None]) -> str:
    """Best effort at build admission, before this build takes its activity lease."""
    from . import environment, retention

    try:
        if not (root / "builds").is_dir() or blocked_check():
            return ""
        config = environment.default_path()
        settings = tomllib.loads(config.read_text()).get("build-retention", {}) if config.exists() else {}
        hours = settings.get("max-age-hours", 48)
        ceiling = settings.get("max-gib", 200)
        if type(hours) is not int or hours < 6 or type(ceiling) is not int or ceiling < 1:
            raise ValueError("build-retention requires integer max-age-hours >= 6 and max-gib >= 1")
        result = apply(root, policy=retention.Policy(min_age_days=0.25, newest_k=0),
                       blocked_check=blocked_check, limits=(hours / 24, ceiling * GIB))
        if not result:
            return ""
        left = result["remaining"]
        warnings = result["warnings"]
        if left > ceiling * GIB:
            warnings.append(f"above {ceiling} GiB limit")
        if result["skipped"]:
            warnings.append(f'{len(result["skipped"])} skipped ({result["skipped"][0]["reason"]})')
        summary = []
        for action in ("removed", "trimmed"):
            rows = result[action]
            size = sum(row["size_bytes"] for row in rows)
            summary.append(f"{action} {len(rows)} ({size / GIB:.2f} GiB)")
        summary.append(f'{left / GIB:.2f} GiB in {result["count"]} builds')
        return "build cache: " + ", ".join(summary) + ("; warning: " + ", ".join(warnings) if warnings else "")
    except Exception as exc:
        return f"build cache: warning: {exc}"


def apply(root: Path, *, policy, blocked_check: Callable[[], str | None],
          now: float | None = None, limits: tuple[float, int] | None = None) -> dict:
    _validate_policy(policy)
    root = Path(root).resolve()
    if not root.is_dir() or (root / "builds").is_symlink():
        raise BuildGCError("work root or build cache root is not a trusted directory")
    if (root / "resource-locks").is_symlink():
        raise BuildGCError("resource-locks is a symlink")
    lock = ResourceLock(root / "resource-locks", "build-gc")
    lock.reclaim_dead()
    try:
        lock.acquire(timeout_seconds=0)
    except ResourceError as exc:
        if limits is not None:
            return {}
        raise BuildGCError(str(exc)) from exc
    try:
        return _apply(root, policy=policy, blocked_check=blocked_check, now=now, limits=limits)
    finally:
        lock.release()


def _apply(root: Path, *, policy, blocked_check: Callable[[], str | None],
           now: float | None, limits: tuple[float, int] | None) -> dict:
    """Delete only freshly revalidated candidates, with an append-only audit."""
    initial = inspect(root, policy=policy, now=now, blocked=blocked_check(), include_sources=limits is None)
    builds = [e for e in initial if e["kind"] == "build"]
    total = sum(e["size_bytes"] or 0 for e in builds)
    trimmed: list[dict] = []
    candidates = sorted((e for e in initial
                         if e["kind"] == "build" and e["action"] == "candidate"),
                        key=lambda entry: (-(entry["age_days"] or 0), entry["path"]))
    removed: list[dict] = []
    skipped: list[dict] = []
    journal: Path | None = None

    def audit(record: dict) -> None:
        nonlocal journal
        if journal is None:
            directory = root / "cleanup-records"
            if directory.is_symlink():
                raise BuildGCError("cleanup-records is a symlink")
            directory.mkdir(exist_ok=True)
            journal = directory / f"build-gc-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex}.jsonl"
        with journal.open("a", encoding="utf-8") as out:
            out.write(json.dumps(record, sort_keys=True) + "\n")
            out.flush()
            os.fsync(out.fileno())

    # Expire first, then trim, then evict oldest first only while over budget.
    expiry, ceiling = limits or (policy.min_age_days, 0)
    actions = [("removed", e, expiry) for e in candidates if e["age_days"] >= expiry]
    if limits:
        actions.extend(("trimmed", e, 0.5) for e in candidates
                       if 0.5 <= e["age_days"] < expiry and e["metadata"] == "present-unverified")
        actions.extend(("pressure", e, policy.min_age_days) for e in candidates if e["age_days"] < expiry)

    for action, entry, minimum in actions:
        if action == "pressure" and total <= ceiling:
            break
        path = Path(entry["path"])
        try:
            lock = ResourceLock(root / "resource-locks", f"build-{path.name}")
            lock.reclaim_dead()
            lock.acquire(timeout_seconds=0)
            try:
                if (path.is_symlink() or path.parent.is_symlink() or path.parent.parent.is_symlink()
                        or not path.is_dir()):
                    skipped.append({"path": str(path), "reason": "no longer a build directory"})
                    continue
                age, _, errors = _age(path, time.time() if now is None else now)
                if errors or age < minimum or blocked_check():
                    skipped.append({"path": str(path), "reason": "build changed or cleanup blocked"})
                    continue
                # A process can start during the removal of earlier candidates.
                users = _process_users(root, Path("/proc")).get(path)
                if users:
                    skipped.append({"path": str(path), "reason": users[0]})
                    continue
                record = {
                    "path": str(path), "size_bytes": entry["size_bytes"],
                    "age_days": entry["age_days"], "reason": entry["reasons"][0],
                    "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                if action == "trimmed":
                    record["reason"] = "unused for at least 12 hours"
                    audit({**record, "state": "trim-pending"})
                    freed = _trim(path)
                    total -= freed
                    entry["size_bytes"] -= freed
                    record["size_bytes"] = freed
                    audit({**record, "state": "trimmed"})
                    trimmed.append(record)
                    continue
                if action == "pressure":
                    record["reason"] = "build cache above ceiling"
                audit({**record, "state": "pending"})
                warning = _remove_build_tree(path)
                if warning:
                    record["warning"] = warning
                try:
                    audit({**record, "state": "removed"})
                except OSError as exc:
                    record["warning"] = f"completion journal entry not written: {exc}"
                removed.append(record)
                total -= record["size_bytes"]
            finally:
                lock.release()
        except (OSError, ResourceError, BuildGCError) as exc:
            skipped.append({"path": str(path), "reason": str(exc)})
    base = root / "builds"
    if base.is_dir() and not base.is_symlink() and not blocked_check() and not tree_activity.cleanup_activity_blocker(root):
        for recipe in base.iterdir():
            if _cache_id(recipe.name) and not recipe.is_symlink():
                try:
                    recipe.rmdir()  # atomic, empty recipe directories only
                except OSError:
                    pass
    result = {"removed": removed, "skipped": skipped, "record": str(journal) if journal else None}
    if limits:
        result.update(trimmed=trimmed, remaining=total, count=len(builds) - len(removed),
                      warnings=[e["reasons"][0] for e in initial if e["kind"] == "warning"])
    return result
