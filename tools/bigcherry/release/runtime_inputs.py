"""What can change the bytes of a Radiance runtime bundle, as one digest of a ref.

The reuse key used to be the git trees of ``engines/radiance`` and ``config``, so a README, an experiment patch outside the
release lane or a test edit made a new runtime and a new build of the same bytes. This digest covers only the release
lane's inputs, each taken from what the lane and the packer already declare:

- the composed upstream source: the pinned upstream tree with the lane's patches applied by the composer itself, less
  Markdown and the upstream ``tests/`` files nothing outside ``tests/`` includes or names (the release platform builds
  with ``RAD_BUILD_TESTS=OFF``; another value is refused);
- the lane's resolved recipe (pin, source, patch sets, build, platform, stack), not the whole ``recipes.toml``;
- the components and ``repo-inputs`` of ``engine.toml``, ``shim/`` and ``rewrite/``, less docs and test payloads;
- ``engine.toml``, the compose gate list, the shipped configs, data files and heat seeds, and ``config/``.

A file under ``engines/radiance`` that none of these rules names is an error, not a silent skip. The build tooling, the
payload policy and the ROCm version stay their own members of the runtime key (``ci_bundle.runtime_key``).
"""
from __future__ import annotations

import functools
import hashlib
import io
import json
import re
import subprocess
import tarfile
import tempfile
import time
import tomllib
from pathlib import Path, PurePosixPath

from . import runtime_assets as ra
from .. import serving_layouts

ENGINE_DIR = "engines/radiance"
#: top-level entries of engines/radiance that no build step reads
NOT_BUILT = frozenset({"tests", "examples", "reference", "model-recipes", "model_constant_guard.toml"})
#: top-level files that are build inputs beside what engine.toml declares and the packer ships
BUILD_FILES = frozenset({"engine.toml", "gfx11-not-built.toml"})
SOURCE_DIRS = frozenset({"shim", "rewrite"})
TEST_DIRS = frozenset({"tests", "harness", "fixtures"})
#: file kinds a source directory may hold; anything else is refused until it is classified here
PAYLOAD_KINDS = frozenset({".c", ".cpp", ".h", ".hpp", ".hip", ".inc", ".in", ".rw", ".txt", ".cmake", ".toml",
                           ".json", ".yaml", ".yml", ".py", ".map", ".table", ".golden", ".gz", ".MIT",
                           ".tomlplusplus"})
#: editor and linter settings: read by no build
IGNORED_KINDS = frozenset({".md", ".clang-format", ".clang-tidy"})
RECIPE_KEYS = frozenset({"version", "engine", "schema", "pinned", "pinned-version", "patch-set", "source", "build",
                         "stack", "platform", "experiment", "runtime-profile"})
_INCLUDE = re.compile(rb'#\s*include\s*"(?:\.\./)*tests/([^"]+)"')
_CMAKE_PATH = re.compile(rb"\btests/([A-Za-z0-9_./-]+)")


class RuntimeInputsError(ra.BundleError):
    pass


def _git(repo: Path, *args: str) -> bytes:
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=False)
    if result.returncode:
        raise RuntimeInputsError(f"git {' '.join(args[:2])} failed in {repo}: {result.stderr.decode(errors='replace').strip()[-300:]}")
    return result.stdout


def _extract(repo: Path, revision: str, target: Path, *paths: str) -> None:
    archive = _git(repo, "archive", "--format=tar", revision, *paths)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(target, filter="data")


def _toml(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise RuntimeInputsError(f"cannot read {path.name}: {exc}") from exc


def resolved_recipe(recipes: dict, lane: str) -> tuple[dict, list[str]]:
    """The recipe entries the lane ``source:build:platform`` names, and its patch ids in declaration order."""
    unknown = sorted(set(recipes) - RECIPE_KEYS)
    if unknown:
        raise RuntimeInputsError(f"recipes.toml has unclassified keys {unknown}: say whether they shape a build")
    try:
        source_name, build_name, platform_name = lane.split(":")
        source = recipes["source"][source_name]
        build = recipes["build"][build_name]
        platform = recipes["platform"][platform_name]
        stack = recipes["stack"][platform["stack"]]
        sets = {name: recipes["patch-set"][name] for name in source["patch-sets"]}
    except (KeyError, ValueError) as exc:
        raise RuntimeInputsError(f"recipes.toml cannot resolve lane {lane}: {exc}") from exc
    if source.get("overlay"):
        raise RuntimeInputsError(f"source {source_name} uses an overlay, which the runtime key does not cover")
    if platform.get("options", {}).get("RAD_BUILD_TESTS") != "OFF":
        raise RuntimeInputsError("the release platform does not set RAD_BUILD_TESTS=OFF, so upstream tests may be built")
    ids = list(dict.fromkeys(patch for name in source["patch-sets"] for patch in sets[name]["patches"]))
    resolved = {"lane": lane, "pinned": recipes["pinned"], "pinned-version": recipes.get("pinned-version"),
                "source": source, "patch-sets": sets, "build": build, "platform": platform, "stack": stack}
    return resolved, ids


def _tested_only(files: dict[str, bytes]) -> set[str]:
    """The ``tests/`` files of a composed tree that nothing outside ``tests/`` includes or names."""
    used: set[str] = set()
    for rel, data in files.items():
        if rel.startswith("tests/"):
            continue
        name = PurePosixPath(rel).name
        if name == "CMakeLists.txt" or name.endswith(".cmake"):
            code = b"\n".join(line.split(b"#", 1)[0] for line in data.splitlines())
            used.update(m.decode(errors="replace") for m in _CMAKE_PATH.findall(code))
        else:
            used.update(m.decode(errors="replace") for m in _INCLUDE.findall(data))
    return {rel for rel in files if rel.startswith("tests/") and rel[len("tests/"):] not in used}


def source_entries(files: dict[str, bytes]) -> dict[str, str]:
    skip = _tested_only(files)
    return {rel: hashlib.sha256(data).hexdigest() for rel, data in files.items()
            if rel not in skip and not rel.endswith(".md")}


def composed_source(patches_root: Path, patch_ids: list[str], pristine: Path, out: Path) -> dict[str, bytes]:
    """``pristine`` with the patches applied by the composer, as {relative path: bytes}."""
    from ..patch import apply as patcher
    from ..core import engines
    from ..patch import patchset, registry

    selection = patchset.resolve_exact(engines.RADIANCE, patch_ids, directory=patches_root, required_state=None)
    catalog = registry.load_registry(engines.RADIANCE, patches_root)
    loaded = [patch for module in selection.modules
              for patch in registry.load_implementation(engines.RADIANCE, catalog.get(module.patch_id), root=patches_root)]
    _extract_tree(pristine, out)
    results = patcher.apply_all(loaded, out)
    if not all(result.ok for result in results):
        raise RuntimeInputsError("the release lane does not compose:\n" + patcher.format_results(results))
    return {path.relative_to(out).as_posix(): (str(path.readlink()).encode() if path.is_symlink() else path.read_bytes())
            for path in out.rglob("*") if path.is_symlink() or path.is_file()}


def _extract_tree(pristine: Path, out: Path) -> None:
    import shutil

    shutil.copytree(pristine, out, symlinks=True, dirs_exist_ok=True)


def _is_payload(rel: str) -> bool:
    """Whether a file of a source directory is a build input; an unknown kind is refused."""
    path = PurePosixPath(rel)
    if any(part in TEST_DIRS for part in path.parts[:-1]) or "__pycache__" in path.parts:
        return False
    kind = path.suffix or path.name
    if kind in IGNORED_KINDS or path.name in IGNORED_KINDS:
        return False
    if kind not in PAYLOAD_KINDS:
        raise RuntimeInputsError(f"{rel}: unclassified file kind in a build input directory")
    return True


#: Where refs from before layouts/radiance (RSC52) kept their heat files, and how their configs named them. Tags of
#: that form are still digested.
_OLD_HEAT_DIR = "tools/lab/radiance/heat"
_OLD_HEAT_REFERENCE = re.compile(r"@bundle/heat/([A-Za-z0-9._-]+)")


def engine_entries(root: Path) -> dict[str, str]:
    """The BigCherry-owned build inputs of an extracted ref, classified file by file."""
    engine_dir = root / ENGINE_DIR
    engine = _toml(engine_dir / "engine.toml")
    components = tuple(value.rstrip("/") + "/" for value in engine.get("components", {}).values())
    experimental = tuple(f"{ENGINE_DIR}/components/{name}/" for name in ra.experimental_components(root))
    declared = set(engine.get("build", {}).get("repo-inputs", engine.get("repo-inputs", [])))
    picked: list[str] = []
    for path in sorted(engine_dir.rglob("*")):
        if path.is_dir() and not path.is_symlink():
            continue
        rel = path.relative_to(root).as_posix()
        inner = PurePosixPath(rel).relative_to(ENGINE_DIR)
        top = inner.parts[0]
        if rel.endswith(".md") or top in NOT_BUILT or top == "patches" or rel == f"{ENGINE_DIR}/recipes.toml":
            continue  # patches count through the composed source, recipes through the resolved lane
        if top == "configs":
            if len(inner.parts) == 2 and inner.suffix == ".yaml":  # what the packer ships
                picked.append(rel)
            continue
        if top == "components":
            if rel.startswith(experimental):
                continue   # never in a release, so no part of its identity (KSR11)
            if rel.startswith(components) or rel in declared:
                if _is_payload(rel):
                    picked.append(rel)
            elif _is_payload(rel) and inner.name != "origins.toml":   # pin-triage's record, never compiled
                raise RuntimeInputsError(f"{rel}: in no declared component and not a repo-input")
            continue
        if top in SOURCE_DIRS:
            if _is_payload(rel):
                picked.append(rel)
            continue
        if len(inner.parts) == 1 and (top in BUILD_FILES or top in ra.SHIPPED_DATA):
            picked.append(rel)
            continue
        raise RuntimeInputsError(f"{rel}: unclassified entry of {ENGINE_DIR}; say whether it shapes a build")
    # what the packer ships: the layouts folder's packed files, or engines/radiance/configs in a ref from before it
    for folder, reference, configs in (
            (ra.HEAT_DIR, ra._HEAT_REFERENCE, [p.relative_to(root).as_posix() for p in serving_layouts.packed_files(root)]),
            (_OLD_HEAT_DIR, _OLD_HEAT_REFERENCE, [rel for rel in picked if rel.startswith(f"{ENGINE_DIR}/configs/")])):
        picked.extend(rel for rel in configs if rel not in picked)
        for name in sorted({seed for rel in configs
                            for seed in reference.findall((root / rel).read_text(encoding="utf-8"))}):
            picked.append(f"{folder}/{name}")
    config = root / "config"
    for path in sorted(config.rglob("*")) if config.is_dir() else ():
        rel = path.relative_to(root).as_posix()
        if path.is_file() and _is_payload(rel):
            picked.append(rel)
    missing = [rel for rel in picked if not (root / rel).is_file()]
    if missing:
        raise RuntimeInputsError(f"declared build inputs are absent: {missing}")
    return {rel: hashlib.sha256((root / rel).read_bytes()).hexdigest() for rel in picked}


#: The bare clone the release workflow restores from its cache, under the checkout.
WORKFLOW_CLONE = "work/upstream/radiance.git"
#: Pauses before each further fetch attempt: the upstream host answers with a gateway error now and then.
FETCH_PAUSES = (5, 20, 60)


def _holds(repo: Path, commit: str) -> bool:
    return repo.is_dir() and subprocess.run(["git", "-C", str(repo), "cat-file", "-e", commit + "^{commit}"],
                                            capture_output=True, check=False).returncode == 0


def _fetch(repo: Path, url: str, commit: str) -> None:
    """The commit alone first; then with its history, which the host sends when cutting it off takes it too long."""
    depth = ["--depth", "1"]
    for pause in (*FETCH_PAUSES, None):
        try:
            _git(repo, "fetch", "-q", *depth, url, commit)
            return
        except RuntimeInputsError as exc:
            if pause is None:
                raise RuntimeInputsError(f"cannot fetch the pinned commit {commit} from {url} after "
                                         f"{len(FETCH_PAUSES) + 1} attempts: {exc}") from exc
            time.sleep(pause)
            depth = []


def upstream_tree(root: Path, engine_dir: Path, pinned: str, scratch: Path) -> Path:
    """A pristine tree of the pinned upstream commit: from the vendor checkout or the workflow's clone, else fetched
    from the engine's upstream."""
    from ..core import engines, paths

    target = scratch / "pristine"
    vendor = engines.load(paths.REPO_ROOT, engines.RADIANCE).vendor_root(paths.primary_root())
    source = next((repo for repo in (vendor, Path(root) / WORKFLOW_CLONE) if _holds(repo, pinned)), None)
    if source is None:
        source = scratch / "upstream.git"
        declared = _toml(engine_dir / "engine.toml")
        url = str(declared.get("fetch-url") or declared.get("upstream", ""))
        if not url:
            raise RuntimeInputsError("engine.toml names no upstream to fetch the pinned source from")
        subprocess.run(["git", "init", "-q", "--bare", str(source)], check=True, capture_output=True)
        _fetch(source, url, pinned)
    _extract(source, pinned, target)
    return target


def describe(root: Path, ref: str = "HEAD", *, lane: str = ra.RELEASE_LANE) -> dict[str, dict]:
    """The three groups the digest covers, for a digest or for saying which file made two refs differ."""
    with tempfile.TemporaryDirectory(prefix="runtime-inputs-") as directory:
        scratch = Path(directory)
        tree = scratch / "ref"
        present = [p for p in (ENGINE_DIR, "config", serving_layouts.ROOT, _OLD_HEAT_DIR)
                   if _git(root, "ls-tree", "--name-only", ref, p).strip()]
        _extract(root, ref, tree, *present)
        engine_dir = tree / ENGINE_DIR
        recipe, ids = resolved_recipe(_toml(engine_dir / "recipes.toml"), lane)
        pristine = upstream_tree(root, engine_dir, recipe["pinned"], scratch)
        files = composed_source(engine_dir / "patches", ids, pristine, scratch / "composed")
        return {"recipe": recipe, "source": source_entries(files), "engine": engine_entries(tree)}


@functools.lru_cache(maxsize=32)
def _digest(root: str, commit: str, lane: str) -> str:
    parts = describe(Path(root), commit, lane=lane)
    return hashlib.sha256(json.dumps(parts, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def runtime_digest(root: Path, ref: str = "HEAD", *, lane: str = ra.RELEASE_LANE) -> str:
    commit = _git(root, "rev-parse", ref + "^{commit}").decode().strip()
    return _digest(str(Path(root).resolve()), commit, lane)


if __name__ == "__main__":
    import sys

    repo = Path.cwd()
    for name in sys.argv[1:] or ["HEAD"]:
        print(name, runtime_digest(repo, name))
