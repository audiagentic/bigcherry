"""Patch registry: one normalized, content-identified descriptor for every
patch package in an engine-owned ``engines/<engine>/patches/`` (flat files are compatibility fixtures only).

patch-system PA02 / RS01 (docs/planning/active/patching-patch-system/
PATCH_REFACTOR_RUNBOOK.md, sections 3-14). Before this module there were two
implicit discovery notions (``patchset.discover_modules()``'s recursive
``*.py`` glob) and one physical representation; after it, the single rule
"patch ID -> resolve once -> :class:`PatchDescriptor`" holds and no
downstream code ever decides whether a patch is flat or packaged.

Discovery (runbook section 4), exactly:

* simple:  root-level ``engines/<engine>/patches/*.py`` compatibility fixtures only
* packaged: ``engines/<engine>/patches/**/patch.toml`` at any depth, no relative path
  component may start ``_``
* NEVER: arbitrary nested ``*.py`` (a package's ``patch.py`` and every
  ``validation/*.py`` are only reachable through their package)

The v1 dependency DAG (runbook section 11) is normative: this module imports
only ``paths`` and ``patcher`` (plus stdlib). It never imports ``patchset``,
``check``, or any upper layer. ``patch_validation.py`` (RS07) imports
:const:`VALIDATION_FRAMEWORK_VERSION` from here rather than the other way
around — the constant is pinned in the lower layer so the validation digest
computed during discovery stays cycle-free; ``patch_validation`` re-exports it.

Path fields on :class:`PatchDescriptor` are RELATIVE to the registry root
(the directory passed to :func:`load_registry`; normally
the caller-supplied engine patch root). That is the canonical, checkout-independent form the
runbook asks for: for the real tree, root-relative IS repo-relative under
``engines/llamacpp/patches/``, and tests can point the registry at a temp root without
changing descriptor contents. Convert to absolute at the I/O boundary only.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from ..core import engines, paths
from .apply import FilePatch

# The "validation framework semantic version" (runbook 14.2). Bumping it
# invalidates validation evidence while leaving production source/build
# identity reusable (15). Pinned HERE (lower layer) so the validation digest
# computed at discovery time stays import-cycle-free; patch_validation.py
# imports and re-exports it.
VALIDATION_FRAMEWORK_VERSION = "2"

# "evaluated": the patch has been run on real hardware (A/B, KLD or contract
# sessions with recorded results) but has not passed qualification, so it is
# not "untested". It composes exactly like "untested" (experiments may select
# it, qualification may still promote it; recipes requiring "validated" do not).
STATES: tuple[str, ...] = ("validated", "diagnostic", "rejected", "untested", "evaluated", "superseded")
# Both are terminal/excluded from discovery (patch-rebase-check --all,
# disposition coverage, composition prerequisites): "rejected" means the
# patch failed our own validation as a candidate; "superseded" means it
# was never wrong, upstream just implemented the same fix independently.
# Kept distinct so a lifecycle/registry reader can tell "we rejected this"
# from "this became unnecessary" instead of collapsing both into one code.
RETIRED_STATES: tuple[str, ...] = ("rejected", "superseded")


SOURCE_ALLOWED_STATES = {
    "production": frozenset(("validated",)),
    "diagnostic": frozenset(("validated", "diagnostic")),
}
EXPERIMENT_ALLOWED_STATES = frozenset(("validated", "diagnostic", "untested", "evaluated"))


def where_it_builds(state: str) -> str:
    """One lifecycle rule for source policy and reporting (before PRQ04 waivers)."""
    if state not in STATES:
        raise KeyError(state)
    permitted = [
        name for name, accepted in SOURCE_ALLOWED_STATES.items()
        if state in accepted
    ]
    if state in EXPERIMENT_ALLOWED_STATES:
        permitted.append("experiments")
    return ", ".join(permitted) if permitted else "nowhere (retired)"

PATCH_KINDS: tuple[str, ...] = ("framework", "diagnostic", "upstream-backport", "enhancement")
PATCH_ORIGINS: tuple[str, ...] = ("local", "upstream-commit", "upstream-pr", "external-fork")
PATCH_BACKENDS: tuple[str, ...] = ("hip", "vulkan", "agnostic")

# Sparse, opt-in cross-cutting classification for our own analysis -- never
# a build-selection input (kind is). Applied only where genuinely true and
# specific; most patches carry 0-3 tags, never one from every category out
# of habit. This is the single source of truth: PATCH_AUTHORING.md's
# "## Tags" section is asserted to match this exact set by
# tools/tests/patch/test_patch_tags_registry.py, the same pattern
# TOOL_DISPOSITION.md uses against test_tooling_boundaries.py.
PATCH_TAGS: frozenset[str] = frozenset({
    # Purpose refinement -- only values that add information beyond `kind`
    # itself (kind already distinguishes framework/diagnostic/upstream-
    # backport/enhancement; these two split "enhancement" further).
    "optimization", "tuning",
    # Architecture: chip-specific or family-wide, never both on one patch --
    # tag the narrowest true scope.
    "gfx1100", "gfx1101", "gfx1151", "gfx1201", "rdna3", "rdna3.5", "rdna4",
    # Comm subsystem / feature area.
    "allreduce", "p2p", "tensor-parallel", "meta-backend", "graph-fusion",
    "gated-delta-net", "mtp", "state-snapshots", "wmma", "prefill",
    "speculative-decoding", "top-k", "moe-routing", "wave32",
    "flash-attention", "mmvq", "mmq", "mmvf", "quantization", "kv-cache",
    "dispatch",
    # Split-mode: llama.cpp's real enum llama_split_mode (include/llama.h).
    # Hyphen-prefixed so a bare "tensor" is never ambiguous against the
    # subsystem tag "tensor-parallel" -- genuinely orthogonal to it (row
    # split can also use tensor parallelism per the enum's own comment).
    "split-none", "split-layer", "split-row", "split-tensor",
})

PATCH_TOML_SCHEMA = 1
#: Patch whose ggml.c help table receives ENV_DOCS rows (see load_implementation).
ENV_DOCS_PATCH_ID = "0910_feature_sets"
REPRESENTATION_SIMPLE = "simple"
REPRESENTATION_PACKAGED = "packaged"

# Canonical patch ID: the engine's declared prefix (engine.toml layout.patch-id-prefix: "" for llama.cpp, "rad"
# for radiance) + numeric order + ``_`` + identifier characters, so IDs never collide across engines.
def _patch_id_pattern(engine: str) -> re.Pattern[str]:
    prefix = engines.load(paths.REPO_ROOT, engine).patch_id_prefix
    return re.compile(rf"^{re.escape(prefix)}(\d{{2,}})_[0-9A-Za-z_]+$")

_PATCH_TOML_REQUIRED_KEYS = frozenset({"schema", "id", "order", "state", "kind"})
_PATCH_TOML_STRING_LIST_KEYS = frozenset({
    "plan-ids", "requires", "conflicts", "requires-options", "forbids-options",
    "subsystems", "hardware", "validation-architectures", "backends",
    "experiment-contracts", "tags", "units", "architectures",
})
_PATCH_TOML_KNOWN_KEYS = _PATCH_TOML_REQUIRED_KEYS | _PATCH_TOML_STRING_LIST_KEYS | frozenset({
    "kind", "origin", "backend", "upstream", "upstream-ref", "retirement",
    "plan-item", "external-source", "experiment-contract",
})


class PatchRegistryError(ValueError):
    """Raised when an engine patch tree violates the registry's fail-closed rules
    (bad schema, duplicate identity, path escape, missing implementation)."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# load_registry results by (root, contracts path), each with the tree fingerprint it was read at; parsed contracts
# by (file, content hash). Both are replaced when the tree or the file changes.
_REGISTRY_CACHE: dict = {}
_CONTRACTS_CACHE: dict = {}


def _tree_fingerprint(root: Path, contracts_file: Path) -> tuple:
    """(relative path, mtime, size) of every file under ``root`` and of the contracts file."""
    rows = []
    stack = [str(root)]
    while stack:
        with os.scandir(stack.pop()) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(entry.path)
                else:
                    stat = entry.stat(follow_symlinks=False)
                    rows.append((entry.path, stat.st_mtime_ns, stat.st_size))
    rows.sort()
    try:
        stat = contracts_file.stat()
        rows.append((str(contracts_file), stat.st_mtime_ns, stat.st_size))
    except OSError:
        rows.append((str(contracts_file), None, None))
    return tuple(rows)


def _contains(base: Path, candidate: Path) -> bool:
    try:
        candidate.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def _safe_resolve(base: Path, candidate: Path, *, what: str) -> Path:
    """Resolve ``candidate`` (following symlinks) and fail closed if it
    escapes ``base`` (runbook section 4 path safety, section 73 sheet)."""
    resolved = candidate.resolve()
    if not _contains(base, candidate):
        raise PatchRegistryError(f"{what} escapes {base}: {candidate}")
    return resolved


# Retired patches are kept as evidence under ``<patches root>/archive/<patch_id>/`` (PATCH_SYSTEM.md, "Retired patches:
# archive, never delete"). Nothing under it is ever discovered, composed, linted or built: it is reserved like a ``_``
# directory.
ARCHIVE_DIR = "archive"


def is_reserved_part(part: str) -> bool:
    """A path component the patch tree never looks inside: helpers (``_x``, ``__pycache__``) and the archive."""
    return part.startswith("_") or part == ARCHIVE_DIR


_is_reserved = is_reserved_part


# ---------------------------------------------------------------- discovery


def discover_simple_patches(root: Path) -> list[Path]:
    """Simple patches: root-level ``*.py`` only, no ``_`` prefix (runbook 4).

    Deliberately different from the old ``patchset.discover_modules()``
    recursive glob: a nested ``*.py`` is never a simple patch — it belongs to
    a package or does not exist.
    """
    root = root.resolve()
    if not root.is_dir():
        return []
    found: list[Path] = []
    for candidate in sorted(root.glob("*.py")):
        if _is_reserved(candidate.name):
            continue
        _safe_resolve(root, candidate, what="simple patch module")
        found.append(candidate)
    return found


def discover_packaged_patches(root: Path) -> list[Path]:
    """Packaged patches: every ``patch.toml`` at any depth whose relative
    path has no ``_``-prefixed component (runbook 4/6)."""
    root = root.resolve()
    if not root.is_dir():
        return []
    found: list[Path] = []
    for candidate in sorted(root.rglob("patch.toml")):
        relative = candidate.relative_to(root)
        if any(_is_reserved(part) for part in relative.parts):
            continue
        _safe_resolve(root, candidate, what="patch.toml")
        found.append(candidate)
    return found


# ------------------------------------------------------ constant extraction
#
# The metadata readers for legacy flat modules. patchset.py (RS02) delegates
# to these; they are here so the registry owns ALL metadata parsing and the
# old module keeps a thin compatibility façade (runbook 11).


def _constant(path: Path, name: str, pattern: str) -> str | None:
    """Extract a module-level string constant without importing executable code."""
    try:
        content = path.read_text(encoding="utf-8")
        match = re.search(rf'^{name}\s*=\s*["\']({pattern})["\']', content, re.MULTILINE)
        return match.group(1) if match else None
    except OSError:
        return None


def _literal_constant(path: Path, name: str) -> object | None:
    """Read a literal module constant without importing executable code."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError):
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            try:
                return ast.literal_eval(node.value)
            except (ValueError, TypeError):
                return None
    return None


def _constant_strings(path: Path, name: str) -> tuple[str, ...]:
    value = _literal_constant(path, name)
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, (tuple, list)) and all(
        isinstance(item, str) and item for item in value
    ):
        return tuple(value)
    raise PatchRegistryError(f"{path.name}: {name} must be a string or list/tuple of strings")


def module_state(path: Path) -> str:
    """The state a legacy patch module declares (default when absent)."""
    return _constant(path, "STATE", r"[\w-]+") or "untested"


def module_upstream(path: Path) -> str | None:
    """The upstream commit SHA a legacy patch backports from, if any."""
    return _constant(path, "UPSTREAM", r"[0-9a-fA-F]{7,40}")


def _module_order(stem: str) -> int:
    match = re.match(r"^(\d+)_", stem)
    return int(match.group(1)) if match else 2**31


# ---------------------------------------------------------------- descriptor


@dataclass(frozen=True)
class PatchDescriptor:
    """Normalized, immutable identity + metadata for one patch, regardless of
    representation (runbook section 9). ``representation`` is
    ``"simple"`` or ``"packaged"``; for simple patches ``package_root``,
    ``metadata_path``, ``validation_path``/``validation_digest`` and the
    descriptive fields that legacy keeps in the engine patch catalog are
    ``None``/empty. Path fields are RELATIVE to the registry root (see
    module docstring)."""

    engine: str
    patch_id: str
    order: int

    representation: str
    implementation_path: Path
    package_root: Path | None
    metadata_path: Path | None

    state: str

    kind: str | None
    origin: str | None
    backend: str | None

    upstream: str | None
    external_source: str | None
    plan_ids: tuple[str, ...]

    requires: tuple[str, ...]
    conflicts: tuple[str, ...]

    requires_options: tuple[str, ...]
    forbids_options: tuple[str, ...]

    subsystems: tuple[str, ...]
    hardware: tuple[str, ...]
    validation_architectures: tuple[str, ...]

    # VA09A (VA16): canonical plural authority -- 0, 1, or many contract
    # IDs, sorted+deduped. experiment_contract below is a temporary
    # compatibility property, not a stored field.
    experiment_contracts: tuple[str, ...]

    implementation_digest: str

    validation_path: Path | None
    validation_digest: str | None

    # Catalog fields retained when packaged metadata replaces catalog.toml.
    upstream_ref: str | None = None
    retirement: str | None = None
    plan_item: str | None = None
    backends: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    #: The kernel translation units whose own source this patch edits (RCS19 ownership); empty for a patch that edits none.
    units: tuple[str, ...] = ()
    #: The model architectures (upstream arch/<id> directories) whose plugin source this patch edits; empty for a patch that edits none.
    architectures: tuple[str, ...] = ()

    @property
    def experiment_contract(self) -> str | None:
        """Compatibility shim (VA09A/VA16) for callers not yet updated for
        plural contract bindings. Returns the sole bound contract for a
        0/1-contract patch. Raises for a multi-contract patch rather than
        silently picking one -- an unconverted caller must fail closed, not
        guess which of RD05/RD06/RD07 it meant."""
        if not self.experiment_contracts:
            return None
        if len(self.experiment_contracts) == 1:
            return self.experiment_contracts[0]
        raise PatchRegistryError(
            f"{self.patch_id}: has {len(self.experiment_contracts)} experiment contracts "
            f"({', '.join(self.experiment_contracts)}) -- this caller uses the singular "
            ".experiment_contract compatibility property and must be updated for plural "
            "access (descriptor.experiment_contracts) before it can handle this patch"
        )


# ------------------------------------------------------------------ legacy


def _legacy_descriptor(
    engine: str, root: Path, path: Path, *, validate_state: bool = True
) -> PatchDescriptor:
    patch_id = path.stem
    if not _patch_id_pattern(engine).match(patch_id):
        raise PatchRegistryError(
            f"simple patch filename {patch_id!r} does not match the canonical "
            f"ID pattern <engine-prefix><numeric-order>_<name>"
        )
    state = module_state(path)
    # RV80 follow-up (GPT ruling b): the reporting facade (patchset.describe)
    # must be able to SURFACE a malformed lifecycle state (state_valid=False)
    # rather than crash. validate_state=False preserves the raw state; every
    # strict path (load_registry/catalog/resolve/materialization) keeps the
    # default True and stays fail-closed.
    if state not in STATES and validate_state:
        raise PatchRegistryError(f"{patch_id}: invalid STATE={state!r}")
    return PatchDescriptor(
        engine=engine,
        patch_id=patch_id,
        order=_module_order(patch_id),
        representation=REPRESENTATION_SIMPLE,
        implementation_path=path.relative_to(root),
        package_root=None,
        metadata_path=None,
        state=state,
        kind=None,
        origin=None,
        backend=None,
        upstream=module_upstream(path),
        upstream_ref=None,
        retirement=None,
        plan_item=None,
        external_source=None,
        plan_ids=(),
        backends=(),
        requires=_constant_strings(path, "REQUIRES"),
        conflicts=_constant_strings(path, "CONFLICTS"),
        requires_options=(),
        forbids_options=(),
        subsystems=(),
        hardware=(),
        validation_architectures=(),
        experiment_contracts=(),
        implementation_digest=_sha256_bytes(path.read_bytes()),
        validation_path=None,
        validation_digest=None,
    )


# ------------------------------------------------------------ patch.toml


def _string_list(record: dict, key: str, *, patch_id: str, label: str) -> tuple[str, ...]:
    value = record.get(key)
    if value is None:
        return ()
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item for item in value
    ):
        raise PatchRegistryError(
            f"{patch_id}: {label} {key!r} must be a list of non-empty strings"
        )
    if len(set(value)) != len(value):
        raise PatchRegistryError(f"{patch_id}: {label} {key!r} contains duplicates")
    return tuple(value)


def _parse_patch_toml(
    engine: str, root: Path, toml_path: Path, *, validate_state: bool = True
) -> dict:
    """Parse + schema-validate one ``patch.toml`` (runbook 6/7). Returns the
    validated record. All errors name the file and fail closed. With
    ``validate_state=False`` (reporting facade only) a malformed lifecycle
    ``state`` is preserved rather than rejected; every other schema check is
    unchanged."""
    where = toml_path
    try:
        raw = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise PatchRegistryError(f"{where}: invalid TOML: {exc}") from exc
    if not isinstance(raw, dict):
        raise PatchRegistryError(f"{where}: top level must be a TOML table")

    unknown = sorted(set(raw) - _PATCH_TOML_KNOWN_KEYS)
    if unknown:
        raise PatchRegistryError(f"{where}: unknown key(s): {', '.join(unknown)}")
    missing = sorted(_PATCH_TOML_REQUIRED_KEYS - set(raw))
    if missing:
        raise PatchRegistryError(f"{where}: missing required key(s): {', '.join(missing)}")

    schema = raw["schema"]
    if isinstance(schema, bool) or not isinstance(schema, int) or schema != PATCH_TOML_SCHEMA:
        raise PatchRegistryError(
            f"{where}: unsupported schema {schema!r} (want {PATCH_TOML_SCHEMA})"
        )

    patch_id = raw["id"]
    id_match = _patch_id_pattern(engine).match(patch_id) if isinstance(patch_id, str) else None
    if not id_match:
        raise PatchRegistryError(
            f"{where}: id {patch_id!r} does not match the canonical ID pattern "
            f"<engine-prefix><numeric-order>_<name> for engine {engine!r}"
        )

    # Directory basename == patch ID (runbook 6: mandatory).
    if toml_path.parent.name != patch_id:
        raise PatchRegistryError(
            f"{where}: directory name {toml_path.parent.name!r} must equal id "
            f"{patch_id!r}"
        )

    order = raw["order"]
    if isinstance(order, bool) or not isinstance(order, int):
        raise PatchRegistryError(f"{where}: order must be an integer")
    if order != int(id_match.group(1)):
        raise PatchRegistryError(
            f"{where}: order {order} does not match id order digits "
            f"{id_match.group(1)!r}"
        )

    state = raw["state"]
    if state not in STATES and validate_state:
        raise PatchRegistryError(f"{where}: state must be one of {STATES}, got {state!r}")

    for key, vocabulary in (
        ("kind", PATCH_KINDS), ("origin", PATCH_ORIGINS), ("backend", PATCH_BACKENDS),
    ):
        value = raw.get(key)
        if value is not None and value not in vocabulary:
            raise PatchRegistryError(
                f"{where}: {key} must be one of {vocabulary}, got {value!r}"
            )

    for key in (
        "upstream", "upstream-ref", "retirement", "plan-item",
        "external-source", "experiment-contract",
    ):
        value = raw.get(key)
        if value is not None and (not isinstance(value, str) or not value):
            raise PatchRegistryError(f"{where}: {key} must be a non-empty string when present")
    upstream = raw.get("upstream")
    if upstream is not None and not re.match(r"^[0-9a-fA-F]{7,40}$", upstream):
        raise PatchRegistryError(f"{where}: upstream {upstream!r} is not a commit SHA")

    record = dict(raw)
    for key in _PATCH_TOML_STRING_LIST_KEYS:
        record[key] = _string_list(raw, key, patch_id=patch_id, label="")

    for tag in record["tags"]:
        if tag not in PATCH_TAGS:
            raise PatchRegistryError(
                f"{where}: tags entry {tag!r} is not in the enumerated vocabulary "
                f"PATCH_TAGS (see docs/reference/patches/PATCH_AUTHORING.md#tags)"
            )

    # VA09A (VA16): experiment-contract (singular, legacy) and
    # experiment-contracts (plural) are mutually exclusive authorities --
    # a patch declares its contract binding one way, never both, and an
    # explicit empty plural list is a real error (indistinguishable from
    # "field absent" once parsed, so checked against the raw dict here).
    if "experiment-contract" in raw and "experiment-contracts" in raw:
        raise PatchRegistryError(
            f"{where}: experiment-contract and experiment-contracts must not both be present "
            "-- declare the contract binding one way, not both"
        )
    if "experiment-contracts" in raw and not record["experiment-contracts"]:
        raise PatchRegistryError(
            f"{where}: experiment-contracts must not be an empty list when present -- "
            "omit the key entirely for a patch with no contract binding"
        )
    return record


def _contract_hash(contract_id: str, *, contracts_path: Path | None = None) -> str:
    """The canonical Experiment Contract hash (EC01) for ``contract_id`` —
    ``ExperimentContract.contract_hash``: semantic content, schema-normalized
    (key-order independent, defaults applied), computed by the contract
    module that OWNS the schema (runbook 14.2: "linked Experiment Contract
    hash" = semantic content, not file bytes).

    RV80/A1: this used to be an ad-hoc sha256 over the RAW TOML table read
    with tomllib — a second, divergent hashing authority for the same
    contract (raw-table bytes vs the parsed+defaulted schema object), so a
    schema-level normalization (e.g. defaults, tuple ordering) could change
    ``contract_hash`` while the registry's hash stayed put, or vice versa.
    The registry now defers to the canonical hash. A1 amends the §11 DAG pin:
    the registry may import experiment_contract ONE-WAY (it is a leaf config
    module — stdlib + autotune_schema only — and must never import the
    registry).
    """
    file_path = contracts_path or paths.EXPERIMENT_CONTRACTS
    if not file_path.is_file():
        raise PatchRegistryError(
            f"experiment contract {contract_id!r} referenced but no contract file at {file_path}"
        )
    from bigcherry.experiment import contract as experiment_contract # noqa: PLC0415 (A1: one-way leaf import)

    # every contract-bearing patch asks for its hash: parse the file once per content, not once per patch
    content_key = (file_path.resolve(), _sha256_bytes(file_path.read_bytes()))
    contracts = _CONTRACTS_CACHE.get(content_key)
    if contracts is None:
        try:
            contracts = experiment_contract.load_contracts(file_path)
        except Exception as exc:  # noqa: BLE001 - schema errors become tree errors
            raise PatchRegistryError(
                f"experiment contracts file {file_path.name} failed to load: {exc}"
            ) from exc
        _CONTRACTS_CACHE.clear()
        _CONTRACTS_CACHE[content_key] = contracts
    try:
        return contracts[contract_id].contract_hash
    except KeyError:
        raise PatchRegistryError(
            f"experiment contract {contract_id!r} not found in {file_path.name}"
        ) from None


# Generated tooling residue that must never affect validation identity --
# a package's real validation content is whatever a human/tool actually
# authored, not whichever cache directories happen to exist locally when
# the registry was last loaded (found via VA16's real before/after digest
# investigation on RD08: stale .ruff_cache/__pycache__ files under
# validation/ made the "same" package hash differently depending on
# unrelated local tooling state).
_GENERATED_RESIDUE_DIR_NAMES = frozenset({"__pycache__", ".ruff_cache", ".pytest_cache"})
_GENERATED_RESIDUE_SUFFIXES = frozenset({".pyc", ".pyo"})


def _is_generated_tooling_residue(path: Path) -> bool:
    if path.suffix in _GENERATED_RESIDUE_SUFFIXES:
        return True
    return any(part in _GENERATED_RESIDUE_DIR_NAMES for part in path.parts)


def _validation_identity(
    root: Path,
    package_dir: Path,
    *,
    contract_ids: tuple[str, ...] = (),
    contracts_path: Path | None = None,
) -> tuple[Path | None, str | None]:
    """(validation_path, validation_digest) for a package (runbook 14.2).

    Absent ``validation.toml`` -> (None, None): a packaged patch may ship
    implementation first and add validation later (state promotion is a
    separate concern, runbook 39).

    VA09A (VA16): for 0 or 1 contract_ids, the payload's ``schema`` and
    ``experiment_contract`` key are BYTE-IDENTICAL to the pre-plural
    behavior -- every existing single-contract package's validation_digest
    is unchanged. A genuinely plural (>1) package adds a new
    ``experiment_contracts`` array key (sorted, one {id, sha256} entry per
    bound contract) -- this key never existed before, so introducing it
    cannot change any existing digest; it only applies to a package (like
    1203_rd050607) that had no contract binding, and therefore no stable
    digest to preserve, before this change.
    """
    manifest_toml = package_dir / "validation.toml"
    _safe_resolve(package_dir, manifest_toml, what="validation manifest")
    if not manifest_toml.is_file():
        return None, None

    entries: list[tuple[str, str]] = []
    files: list[Path] = [manifest_toml]
    validation_dir = package_dir / "validation"
    if validation_dir.is_dir():
        for candidate in sorted(validation_dir.rglob("*")):
            if candidate.is_file() and not _is_generated_tooling_residue(candidate):
                _safe_resolve(package_dir, candidate, what="validation file")
                files.append(candidate)
    for file_path in sorted(files, key=lambda p: p.relative_to(package_dir).as_posix()):
        relative = file_path.relative_to(package_dir).as_posix()
        entries.append((relative, _sha256_bytes(file_path.read_bytes())))

    contract = None
    if len(contract_ids) == 1:
        contract = {
            "id": contract_ids[0],
            "sha256": _contract_hash(contract_ids[0], contracts_path=contracts_path),
        }
    payload = {
        "schema": "bigcherry-patch-validation-identity-v1",
        "validation_framework_version": VALIDATION_FRAMEWORK_VERSION,
        "files": entries,  # already sorted by relative path
        "experiment_contract": contract,
    }
    if len(contract_ids) > 1:
        payload["experiment_contracts"] = [
            {"id": cid, "sha256": _contract_hash(cid, contracts_path=contracts_path)}
            for cid in sorted(contract_ids)
        ]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return (
        manifest_toml.relative_to(root),
        _sha256_bytes(encoded.encode("utf-8")),
    )


def _packaged_descriptor(
    engine: str,
    root: Path,
    toml_path: Path,
    *,
    contracts_path: Path | None = None,
    validate_state: bool = True,
) -> PatchDescriptor:
    record = _parse_patch_toml(engine, root, toml_path, validate_state=validate_state)
    package_dir = toml_path.parent
    patch_id = record["id"]
    implementation = package_dir / "patch.py"
    if not implementation.is_file():
        raise PatchRegistryError(f"{patch_id}: package is missing patch.py at {implementation}")
    _safe_resolve(package_dir, implementation, what="patch.py")

    # VA09A (VA16): experiment-contracts (plural, sorted+deduped) is the
    # canonical binding; legacy singular experiment-contract normalizes to
    # a one-element tuple. _parse_patch_toml() already rejected both keys
    # present together and an explicit empty plural list.
    contract_ids_raw = record.get("experiment-contracts") or (
        (record["experiment-contract"],) if record.get("experiment-contract") is not None else ()
    )
    contract_ids = tuple(sorted(contract_ids_raw))
    # A packaged patch referencing a contract that does not exist is a tree
    # error at DISCOVERY time (fail-closed), regardless of whether this
    # package ships validation yet -- the reference is metadata authority.
    # Resolving every bound contract here (not just the first) means a
    # multi-contract patch with one bad ID fails discovery immediately.
    for contract_id in contract_ids:
        _contract_hash(contract_id, contracts_path=contracts_path)
    validation_path, validation_digest = _validation_identity(
        root, package_dir, contract_ids=contract_ids, contracts_path=contracts_path,
    )
    return PatchDescriptor(
        engine=engine,
        patch_id=patch_id,
        order=record["order"],
        representation=REPRESENTATION_PACKAGED,
        implementation_path=implementation.relative_to(root),
        package_root=package_dir.relative_to(root),
        metadata_path=toml_path.relative_to(root),
        state=record["state"],
        kind=record.get("kind"),
        origin=record.get("origin"),
        backend=record.get("backend"),
        upstream=record.get("upstream"),
        upstream_ref=record.get("upstream-ref"),
        retirement=record.get("retirement"),
        plan_item=record.get("plan-item"),
        external_source=record.get("external-source"),
        plan_ids=record["plan-ids"],
        backends=record["backends"],
        tags=record["tags"],
        units=record["units"],
        architectures=record["architectures"],
        requires=record["requires"],
        conflicts=record["conflicts"],
        requires_options=record["requires-options"],
        forbids_options=record["forbids-options"],
        subsystems=record["subsystems"],
        hardware=record["hardware"],
        validation_architectures=record["validation-architectures"],
        experiment_contracts=contract_ids,
        implementation_digest=_sha256_bytes(implementation.read_bytes()),
        validation_path=validation_path,
        validation_digest=validation_digest,
    )


# ----------------------------------------------------------------- registry


@dataclass(frozen=True)
class PatchRegistry:
    """The complete, validated, deterministically ordered set of patches in
    one root (runbook 10). Built by :func:`load_registry` — construct
    descriptors through it so duplicate detection always applies."""

    engine: str
    root: Path
    descriptors: tuple[PatchDescriptor, ...]

    @property
    def by_id(self) -> dict[str, PatchDescriptor]:
        return {d.patch_id: d for d in self.descriptors}

    def get(self, patch_id: str) -> PatchDescriptor:
        known = self.by_id
        if patch_id not in known:
            raise PatchRegistryError(f"unknown patch: {patch_id!r}")
        return known[patch_id]


def load_registry(
    engine: str,
    root: Path,
    *,
    contracts_path: Path | None = None,
) -> PatchRegistry:
    """Discover + validate every patch under ``root`` (the explicit engine registry root). Fails closed on: unknown ``patch.toml`` keys, bad
    state, directory/ID mismatch, missing ``patch.py``, non-canonical ID
    pattern, duplicate IDs across ANY representation (runbook 5), and
    path/symlink escape.

    ``contracts_path`` is a test seam for the experiment-contracts file;
    production callers pass nothing and ``paths.EXPERIMENT_CONTRACTS`` is
    used.
    """
    resolved_root = root.resolve()
    if not resolved_root.is_dir():
        return PatchRegistry(engine=engine, root=resolved_root, descriptors=())

    # One composition asks for the registry once per patch (rebase._load_module_patches) and an offline check
    # composes dozens of selections: an unchanged tree is read once. The key is every file's (path, mtime, size)
    # under the root plus the contracts file's, and the framework version that enters the validation digest; the patch bytes that are executed are
    # digest-checked again by load_implementation whatever this returns.
    cache_key = (engine, resolved_root, contracts_path)
    fingerprint = (VALIDATION_FRAMEWORK_VERSION,
                   _tree_fingerprint(resolved_root, contracts_path or paths.EXPERIMENT_CONTRACTS))
    cached = _REGISTRY_CACHE.get(cache_key)
    if cached is not None and cached[0] == fingerprint:
        return cached[1]

    descriptors: list[PatchDescriptor] = []
    seen: dict[str, str] = {}

    def _add(descriptor: PatchDescriptor) -> None:
        if descriptor.patch_id in seen:
            raise PatchRegistryError(
                f"duplicate patch ID {descriptor.patch_id!r}: "
                f"{seen[descriptor.patch_id]} and "
                f"{descriptor.representation} at {descriptor.implementation_path}"
            )
        seen[descriptor.patch_id] = (
            f"{descriptor.representation} at {descriptor.implementation_path}"
        )
        descriptors.append(descriptor)

    for toml_path in discover_packaged_patches(resolved_root):
        _add(_packaged_descriptor(engine, resolved_root, toml_path, contracts_path=contracts_path))
    for py_path in discover_simple_patches(resolved_root):
        _add(_legacy_descriptor(engine, resolved_root, py_path))

    ordered = tuple(sorted(descriptors, key=lambda d: (d.order, d.patch_id)))
    registry = PatchRegistry(engine=engine, root=resolved_root, descriptors=ordered)
    _REGISTRY_CACHE[cache_key] = (fingerprint, registry)
    return registry


def describe_all(
    engine: str,
    root: Path,
    *,
    contracts_path: Path | None = None,
) -> tuple[PatchDescriptor, ...]:
    """Report-only variant of :func:`load_registry` (runbook compatibility
    facade; RV80 follow-up / GPT ruling b).

    Identical discovery and structural validation (ID pattern, path/symlink
    escape, duplicate IDs, TOML schema) EXCEPT it does not fail closed on an
    invalid lifecycle ``state``: the raw state is preserved so the reporting
    facade (:func:`bigcherry.patch.patchset.describe`) can surface it
    (``state_valid=False``) instead of crashing on a typo'd ``STATE``.

    Every strict path -- ``load_registry``, ``catalog``, ``resolve_exact``,
    source materialization -- keeps failing closed; this function is only for
    observational/reporting use and must never feed a resolution or a build.
    """
    resolved_root = root.resolve()
    if not resolved_root.is_dir():
        return ()
    descriptors: list[PatchDescriptor] = []
    seen: dict[str, str] = {}

    def _add(descriptor: PatchDescriptor) -> None:
        if descriptor.patch_id in seen:
            raise PatchRegistryError(
                f"duplicate patch ID {descriptor.patch_id!r}: "
                f"{seen[descriptor.patch_id]} and "
                f"{descriptor.representation} at {descriptor.implementation_path}"
            )
        seen[descriptor.patch_id] = (
            f"{descriptor.representation} at {descriptor.implementation_path}"
        )
        descriptors.append(descriptor)

    for toml_path in discover_packaged_patches(resolved_root):
        _add(_packaged_descriptor(
            engine, resolved_root, toml_path, contracts_path=contracts_path,
            validate_state=False,
        ))
    for py_path in discover_simple_patches(resolved_root):
        _add(_legacy_descriptor(engine, resolved_root, py_path, validate_state=False))

    return tuple(sorted(descriptors, key=lambda d: (d.order, d.patch_id)))


# ------------------------------------------------------------------- loader


# RV80/B5: frozen v1 rule — a packaged ``patch.py`` may import ONLY the
# Python stdlib and the BigCherry public patch API (``bigcherry.patcher``).
# Validated statically (AST walk) BEFORE execution: an out-of-scope import is
# a load-time tree error with a structured message, not an ImportError (or
# worse, an executed side effect) discovered mid-execution.
_PACKAGED_ALLOWED_MODULE = "bigcherry.patcher"


def _import_disallowed(module_name: str) -> bool:
    """True when a packaged patch.py import of ``module_name`` is outside the
    frozen v1 scope (stdlib + exactly ``bigcherry.patcher``). Deliberately
    strict: ``import bigcherry`` / ``from bigcherry import patcher`` expose
    the whole package surface and are NOT the public patch API — patches must
    spell ``bigcherry.patcher`` explicitly (the form every flat patch uses).
    """
    if module_name == _PACKAGED_ALLOWED_MODULE:
        return False
    return module_name.split(".")[0] not in sys.stdlib_module_names


def _validate_packaged_imports(source: str, descriptor: PatchDescriptor) -> None:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise PatchRegistryError(
            f"{descriptor.patch_id}: patch.py failed to parse: {exc}"
        ) from exc
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _import_disallowed(alias.name):
                    raise PatchRegistryError(
                        f"{descriptor.patch_id}: packaged patch.py may import only "
                        f"the Python stdlib and {_PACKAGED_ALLOWED_MODULE!r}; "
                        f"found {alias.name!r} (line {node.lineno})"
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0:
                raise PatchRegistryError(
                    f"{descriptor.patch_id}: relative imports are not allowed in "
                    f"packaged patch.py (line {node.lineno})"
                )
            if node.module and _import_disallowed(node.module):
                raise PatchRegistryError(
                    f"{descriptor.patch_id}: packaged patch.py may import only "
                    f"the Python stdlib and {_PACKAGED_ALLOWED_MODULE!r}; "
                    f"found {node.module!r} (line {node.lineno})"
                )


def _exec_implementation(
    engine: str,
    descriptor: PatchDescriptor,
    *,
    root: Path,
    expected_digest: str | None = None,
) -> ModuleType:
    """Digest-check and execute a patch implementation in a synthetic module (see load_implementation)."""
    """Load a patch's production implementation (runbook 12/13), for EITHER
    representation: read current bytes, compile directly, execute in a
    synthetic module, extract ``PATCH``/``PATCHES``.

    Deliberately not ``importlib`` (RV48/RE04 audit fix, inherited from
    the retired ``patchset`` loader): the standard loader's mtime-keyed pycache can
    serve stale bytecode for a file whose on-disk bytes have changed, and a
    patch's applied effect must never diverge from its content hash.

    RV80/B3: the bytes about to be executed are re-hashed against
    ``descriptor.implementation_digest`` and the load FAILS CLOSED on
    mismatch — a file edited between ``load_registry()`` and this call is a
    tree error, never a silently re-hashed patch. RV80/B5: packaged
    implementations additionally pass static import validation before exec.
    """
    if descriptor.engine != engine:
        raise PatchRegistryError(
            f"patch {descriptor.patch_id!r} belongs to engine {descriptor.engine!r}, not {engine!r}"
        )
    resolved_root = root.resolve()
    path = resolved_root / descriptor.implementation_path
    if not _contains(resolved_root, path):
        raise PatchRegistryError(
            f"{descriptor.patch_id}: implementation path escapes registry root"
        )
    raw = path.read_bytes()
    actual_digest = _sha256_bytes(raw)
    expected = expected_digest or descriptor.implementation_digest
    if actual_digest != expected or descriptor.implementation_digest != expected:
        raise PatchRegistryError(
            f"{descriptor.patch_id}: implementation bytes at "
            f"{descriptor.implementation_path} no longer match the descriptor "
            f"digest (descriptor {descriptor.implementation_digest[:16]}…, "
            f"actual {actual_digest[:16]}…) — the file changed after the registry "
            "was loaded; reload the registry from this tree rather than "
            "executing a patch whose content identity moved"
        )
    source = raw.decode("utf-8")
    if descriptor.representation == REPRESENTATION_PACKAGED:
        _validate_packaged_imports(source, descriptor)
    code = compile(source, str(path), "exec")
    name = f"bigcherry._patches.{descriptor.engine}.{descriptor.patch_id}"
    module = ModuleType(name)
    module.__file__ = str(path)
    # Register before exec so a legacy patch module may import its siblings.
    sys.modules[name] = module
    exec(code, module.__dict__)
    return module


def load_env_docs(engine: str, descriptor: PatchDescriptor, *, root: Path) -> tuple:
    """The patch\'s documented runtime flags, or an empty tuple.

    PA44-E merged packages may expose DOCUMENTED_ENV_DOCS while materializing
    historical env-doc rows explicitly inside PATCHES. This preserves exact
    emitted source without making tooling lose the runtime-flag inventory.
    """
    module = _exec_implementation(engine, descriptor, root=root)
    return tuple(
        getattr(module, "DOCUMENTED_ENV_DOCS", None)
        or getattr(module, "ENV_DOCS", None)
        or ()
    )


def load_implementation(
    engine: str,
    descriptor: PatchDescriptor,
    *,
    root: Path,
    expected_digest: str | None = None,
) -> list[FilePatch]:
    """Load a patch's production implementation (runbook 12/13), for EITHER
    representation: read current bytes, compile directly, execute in a
    synthetic module, extract ``PATCH``/``PATCHES`` (plus ENV_DOCS help rows).
    Execution and its fail-closed digest/import checks live in _exec_implementation."""
    module = _exec_implementation(engine, descriptor, root=root, expected_digest=expected_digest)
    found = getattr(module, "PATCHES", None)
    if found is None:
        single = getattr(module, "PATCH", None)
        found = [single] if single is not None else []
    if not found:
        raise PatchRegistryError(
            f"{descriptor.patch_id} defines neither PATCH nor PATCHES"
        )
    # ENV_DOCS: runtime flags the patch reads, compiled into the 0910 help table of the build that includes it.
    # Added here (not in PATCHES) so per-file mechanics tests and rebase checks see only the patch's own edits.
    env = getattr(module, "ENV_DOCS", None)
    if env:
        if ENV_DOCS_PATCH_ID not in descriptor.requires:
            raise PatchRegistryError(
                f"{descriptor.patch_id} defines ENV_DOCS but does not require {ENV_DOCS_PATCH_ID!r}"
            )
        from bigcherry.patch.apply import env_docs
        return [*found, env_docs(descriptor.patch_id, tuple(env))]
    return list(found)
