"""MRC04 platform calibration record contract and offline operator store.

The native engine owns production TOML updates; this package validates and
queries them without importing Python into the engine. New platform-native
JSON records use atomic, locked replace under a content-addressed key.
"""

from __future__ import annotations

import fcntl
import hashlib
import datetime
import json
import os
import re
import tempfile
import tomllib
from pathlib import Path
from typing import Any

from .run_records import RecordError, _check_schema

SCHEMA_DIR = Path(__file__).parent / "schemas"
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_KIND = re.compile(r"[a-z][a-z0-9_.-]+\Z")
_MISSING = object()


class CalibrationError(ValueError):
    """Invalid calibration record, key, provenance or unsafe store operation."""


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def key_declaration(kind: str) -> dict[str, Any]:
    """The versioned per-kind allowlist: never infer the key from provenance."""
    declarations = _load(SCHEMA_DIR / "calibration-kinds-v1.json")["kinds"]
    if kind not in declarations:
        raise CalibrationError(f"unknown calibration kind: {kind}")
    return declarations[kind]


def _bytes(obj: object) -> bytes:
    # This is the nlohmann::json object-dump SHA-256 convention already used by
    # Radiance policy_calibration_key: lexicographically sorted, no spaces.
    try:
        return json.dumps(
            obj,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise CalibrationError("calibration key: unsupported JSON input") from exc


def key_of(kind: str, inputs: dict[str, Any]) -> dict[str, Any]:
    declaration = key_declaration(kind)
    fields = declaration["key_fields"]
    if not isinstance(inputs, dict) or any(f not in inputs for f in fields):
        raise CalibrationError("calibration key: missing declared inputs")
    selected = {field: inputs[field] for field in fields}

    # Floats are not part of the v2 Radiance scope; refuse cross-language
    # ambiguous representations (including negative zero and exponent forms).
    def check(value: Any) -> None:
        if isinstance(value, float):
            raise CalibrationError("calibration key: floating-point inputs unsupported")
        if isinstance(value, list):
            for item in value:
                check(item)
        elif isinstance(value, dict):
            for item in value.values():
                check(item)

    check(selected)
    return {
        "version": declaration["key_version"],
        "fields": list(fields),
        "inputs": selected,
        "sha256": hashlib.sha256(_bytes(selected)).hexdigest(),
    }


def new_record(
    kind: str,
    inputs: dict[str, Any],
    quantities: dict[str, Any],
    provenance: dict[str, Any],
) -> dict[str, Any]:
    record = {
        "schema_version": 1,
        "kind": kind,
        "key": key_of(kind, inputs),
        "quantities": quantities,
        "provenance": provenance,
    }
    return validate_record(record)


def _validate_quantities(kind: str, quantities: dict[str, Any]) -> None:
    """Check the kind's declared measurement/absent partition.

    This preserves Radiance's native parser semantics without importing the
    engine into the platform: the allowed quantity names live in the registry.
    """
    declaration = key_declaration(kind)
    names = set(declaration.get("quantity_fields", []))
    measured = quantities["measurements"]
    absent = quantities["absent"]
    if names:
        used = set(measured) | set(absent)
        if used != names or set(measured) & set(absent):
            raise CalibrationError(
                f"calibration quantities: missing, duplicate or undeclared fields "
                f"{sorted(names ^ used)}"
            )
        zero_allowed = set(declaration.get("zero_allowed", []))
        for key, value in measured.items():
            if key == "effect_window_noise_ladder":
                if not isinstance(value, list) or len(value) < 3:
                    raise CalibrationError(
                        "effect_window_noise_ladder: needs at least three observations"
                    )
                previous = 0
                for pair in value:
                    if (
                        not isinstance(pair, list)
                        or len(pair) != 2
                        or any(
                            type(x) is not int or x < 0 or x > (1 << 53) - 1
                            for x in pair
                        )
                        or pair[0] <= previous
                    ):
                        raise CalibrationError(
                            "effect_window_noise_ladder: invalid rows/noise"
                        )
                    previous = pair[0]
            elif (
                type(value) is not int
                or value < (0 if key in zero_allowed else 1)
                or value > (1 << 53) - 1
            ):
                raise CalibrationError(f"calibration quantity: invalid {key}")
        if measured.get("heat_watermarked", 0) > 1:
            raise CalibrationError(
                "calibration quantity: heat_watermarked must be 0 or 1"
            )
        if (
            measured.get("marginal_error_ppm", 0) >= 1_000_000
            or measured.get("tail_share_gain_ppm", 0) >= 1_000_000
        ):
            raise CalibrationError("calibration quantity: invalid fractional reading")
        if (
            "txn_p50_ns" in measured
            and "txn_p95_ns" in measured
            and measured["txn_p50_ns"] > measured["txn_p95_ns"]
        ):
            raise CalibrationError(
                "calibration quantity: txn_p50_ns exceeds txn_p95_ns"
            )


def validate_record(record: Any) -> dict[str, Any]:
    """Validate structure, declared key scope and the hash, not just JSON shape."""
    schema = _load(SCHEMA_DIR / "calibration-record-v1.schema.json")
    try:
        _check_schema(record, schema, schema, "calibration")
    except (RecordError, KeyError) as exc:
        raise CalibrationError(str(exc)) from exc
    key = record["key"]
    expected = key_of(record["kind"], key["inputs"])
    if key != expected:
        raise CalibrationError(
            "calibration key: declared fields/version/digest mismatch"
        )
    _validate_quantities(record["kind"], record["quantities"])
    try:
        from datetime import date

        date.fromisoformat(record["provenance"]["recorded_at"])
    except ValueError as exc:
        raise CalibrationError("calibration provenance: invalid date") from exc
    return record


def _nonduplicate(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise CalibrationError(f"duplicate JSON input key: {key}")
        value[key] = item
    return value


def identity_text(identity: dict[str, Any]) -> str:
    """The readable form of a record's identity, as the native ``policy_identity_text`` writes it."""
    if "unresolved" in identity:
        return f"unresolved {identity['unresolved']}"
    engines, helpers = (
        ",".join(card["arch"] for card in identity[role])
        for role in ("engine_cards", "helper_cards")
    )
    return f"{engines} / {helpers} / {identity['model']}"


_NATIVE_FIELDS = {
    "kind", "layout", "objective", "seeded", "evidence", "identity", "measured_under", "provenance",
    "costs", "costs_absent", "priors", "priors_absent", "history",
}


# What native serving requires of a row (live_policy.cpp parse_record; the names are live_policy_migrate.cpp's). A test
# holds the names to the C++ sets.
_NATIVE_COSTS = {"txn_p50_ns", "txn_p95_ns", "copy_bytes_per_s", "lane_lost_ns", "abort_quiescent_ns"}
_NATIVE_PRIORS = {
    "heat_gap_max_ns", "heat_watermarked", "hot_set_k", "marginal_error_ppm", "marginal_observations",
    "drift_half_life_observations", "observation_rate_per_s", "observations_per_heat_delta", "tail_share_gain_ppm",
    "tail_lane_service_ns_per_s", "tail_lane_row_ns", "effect_rows_per_s", "effect_noise_max_ns", "effect_row_noise_ns",
    "effect_window_noise_ladder",
}
_NATIVE_OPTIONAL = {"abort_quiescent_ns", "observations_per_heat_delta"}
_NATIVE_MAX_INTEGER = (1 << 53) - 1


def _check_native_row(entry: dict[str, Any]) -> None:
    """Refuse a row that a serving start would refuse."""
    for name in ("layout", "objective", "seeded", "evidence"):
        value = entry.get(name)
        # a bare TOML date reads as a string natively
        if not isinstance(value, (str, datetime.date)) or not str(value):
            raise CalibrationError(f"{name} must be a nonempty string")
    identity = entry["identity"]
    if not isinstance(identity.get("model"), str) or not identity["model"]:
        raise CalibrationError("identity must be engine_cards, helper_cards and model")
    for role in ("engine_cards", "helper_cards"):
        cards = identity.get(role)
        if not isinstance(cards, list) or not all(
            isinstance(card, dict) and set(card) == {"arch"} and isinstance(card["arch"], str) for card in cards
        ):
            raise CalibrationError(f"identity.{role} holds {{arch}} entries")
    for part in ("measured_under", "provenance"):
        if not isinstance(entry.get(part, {}), dict):
            raise CalibrationError(f"{part} must be a table")
    measured: dict[str, Any] = {}
    for part, allowed in (("costs", _NATIVE_COSTS), ("priors", _NATIVE_PRIORS)):
        values = entry.get(part, {})
        if not isinstance(values, dict):
            raise CalibrationError(f"{part} must be a table")
        for name, value in values.items():
            if name not in allowed:
                raise CalibrationError(f"{part} does not hold {name}")
            if name == "effect_window_noise_ladder":
                rows = [pair[0] for pair in value if isinstance(pair, list) and len(pair) == 2
                        and all(type(x) is int and 0 <= x <= _NATIVE_MAX_INTEGER for x in pair)] \
                    if isinstance(value, list) else []
                if not isinstance(value, list) or len(value) < 3 or len(rows) != len(value) \
                        or any(b <= a for a, b in zip([0] + rows, rows)):
                    raise CalibrationError("invalid effect_window_noise_ladder")
            else:
                least = 0 if name in ("lane_lost_ns", "heat_watermarked") else 1
                if type(value) is not int or not least <= value <= _NATIVE_MAX_INTEGER:
                    raise CalibrationError(f"{part}.{name} must be an integer of at least {least}")
            measured[name] = value
    absent: set[str] = set()
    for part in ("costs_absent", "priors_absent"):
        reasons = entry.get(part, {})
        if not isinstance(reasons, dict):
            raise CalibrationError(f"{part} must be a table")
        for name, reason in reasons.items():
            if name not in _NATIVE_COSTS | _NATIVE_PRIORS or not isinstance(reason, str) or not reason or name in measured:
                raise CalibrationError(f"invalid absent field {name}")
            absent.add(name)
    missing = sorted((_NATIVE_COSTS | _NATIVE_PRIORS) - _NATIVE_OPTIONAL - set(measured) - absent)
    if missing:
        raise CalibrationError(f"missing without absent reason: {missing}")
    if measured.get("heat_watermarked", 0) > 1:
        raise CalibrationError("heat_watermarked must be 0 or 1")
    if "txn_p50_ns" in measured and "txn_p95_ns" in measured and measured["txn_p50_ns"] > measured["txn_p95_ns"]:
        raise CalibrationError("txn_p50_ns > txn_p95_ns")
    for name in ("marginal_error_ppm", "tail_share_gain_ppm"):
        if measured.get(name, 0) >= 1_000_000:
            raise CalibrationError(f"invalid measured fraction {name}")


def _native_quantities(entry: dict[str, Any], names: set[str]) -> dict[str, Any]:
    tables = {}
    for part in ("costs", "priors", "costs_absent", "priors_absent"):
        value = entry.get(part, {})
        if not isinstance(value, dict):
            raise CalibrationError(f"{part} must be a table")
        tables[part] = value
    # The platform's declared quantities; a statistic outside them stays in the native row only.
    return {
        "measurements": {k: v for t in ("costs", "priors") for k, v in tables[t].items() if k in names},
        "absent": {k: v for t in ("costs_absent", "priors_absent") for k, v in tables[t].items() if k in names},
    }


def read_native_toml(path: Path) -> list[dict[str, Any]]:
    """Translate the native TOML index to platform records.

    A row is found by its ``identity`` (card architectures in role order and the model's name). A row without one is in
    an old form and the read is refused (``bc-serve calibration-migrate`` converts the store). Malformed rows get an
    invalid verdict rather than activating. No native store is mutated by this read.
    """
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise CalibrationError(f"missing or unsafe calibration file: {path}")
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError, OSError) as exc:
        raise CalibrationError(f"invalid calibration TOML: {exc}") from exc
    if raw.get("schema_version") != 1:
        raise CalibrationError("unsupported native TOML store schema_version")
    entries = raw.get("live_policy_record", [])
    if not isinstance(entries, list):
        raise CalibrationError("live_policy_record must be a list")
    kind = "radiance.live_policy"
    names = set(key_declaration(kind)["quantity_fields"])
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise CalibrationError(f"live_policy_record[{index}]: expected a table")
        identity = entry.get("identity")
        if identity is None:
            raise CalibrationError(
                f"live_policy_record[{index}]: unsupported record format (no identity); convert the store with "
                f"`bc-serve calibration-migrate --store {path} --model-root DIR --layouts-from DIR`"
            )
        try:
            digest_source = json.dumps(identity, sort_keys=True)
            text = identity_text(identity)
        except (KeyError, TypeError) as exc:
            raise CalibrationError(f"live_policy_record[{index}]: invalid identity") from exc
        if digest_source in seen:
            raise CalibrationError(f"live_policy_record[{index}]: a second record of one identity")
        seen.add(digest_source)
        info = {
            "kind": kind,
            "key": text,
            "index": index,
            "status": "invalid",
            "reason": "unchecked",
            "record": None,
            "native": dict(entry),
        }
        try:
            if entry.get("kind") != kind:
                raise CalibrationError("unexpected calibration kind")
            unknown = set(entry) - _NATIVE_FIELDS
            if unknown:
                raise CalibrationError(f"unknown fields: {sorted(unknown)}")
            if "unresolved" in identity:
                raise CalibrationError("the identity was not resolved at conversion")
            if set(identity) != set(key_declaration(kind)["key_fields"]):
                raise CalibrationError("identity differs from the declared fields")
            under = entry.get("measured_under", {})
            period = under.get("histogram_period_s", 1) if isinstance(under, dict) else None
            if type(period) is not int or period <= 0:
                raise CalibrationError("measured_under must be a table; its histogram_period_s positive")
            _check_native_row(entry)
            source = entry.get("provenance", {})
            provenance = {
                "build_id": source.get("source_engine_build"),
                "plan_key": source.get("source_plan_key"),
                "source_revision": source.get("source_revision"),
                "run_id": source.get("run_id"),
                "host_facts_digest": source.get("host_facts_digest_text"),
                "recorded_at": entry.get("seeded"),
            }
            missing = sorted(name for name, value in provenance.items() if not value)
            # Serving uses the row from here on; only making a platform record from it can still fail.
            try:
                if missing:
                    raise CalibrationError(f"provenance lacks {missing}")
                quantities = _native_quantities(entry, names)
                _validate_quantities(kind, quantities)
                info.update(status="current", reason=None, record=new_record(kind, identity, quantities, provenance))
            except CalibrationError as exc:
                info.update(status="current", reason=f"no platform record: {exc}")
        except (CalibrationError, KeyError, ValueError, TypeError) as exc:
            info.update(status="invalid", reason=str(exc))
        rows.append(info)
    return rows


def _json_records(root: Path) -> list[dict[str, Any]]:
    if root.is_symlink():
        raise CalibrationError("unsafe calibration store directory")
    return CalibrationStore(root).list()


class CalibrationStore:
    """Engine-agnostic JSON index with locked atomic append or explicit replace.

    Source provenance is never part of lookup key. Both keys and selected
    filenames are checked before use; no symlinks are followed for records.
    """

    def __init__(self, root: Path):
        self.root = Path(root)

    def _path(self, kind: str, digest: str) -> Path:
        key_declaration(kind)
        if not _KIND.fullmatch(kind) or not _SHA.fullmatch(digest):
            raise CalibrationError("unsafe calibration store kind/key")
        return self.root / "records" / kind / f"{digest}.json"

    def get(self, kind: str, digest: str) -> dict[str, Any] | None:
        path = self._path(kind, digest)
        if (
            self.root.is_symlink()
            or (self.root / "records").is_symlink()
            or path.parent.is_symlink()
        ):
            raise CalibrationError("unsafe calibration store directory")
        if not path.exists():
            return None
        if path.is_symlink() or not path.is_file():
            raise CalibrationError(f"unsafe calibration file: {path}")
        try:
            data = json.loads(
                path.read_text(encoding="utf-8"), object_pairs_hook=_nonduplicate
            )
            validate_record(data)
        except (OSError, ValueError, TypeError) as exc:
            raise CalibrationError(f"invalid stored calibration {path}: {exc}") from exc
        if data["kind"] != kind or data["key"]["sha256"] != digest:
            raise CalibrationError(
                "stored calibration path does not match record identity"
            )
        return data

    def list(self) -> list[dict[str, Any]]:
        folder = self.root / "records"
        if not folder.exists():
            return []
        if folder.is_symlink() or not folder.is_dir():
            raise CalibrationError("unsafe calibration records directory")
        rows = []
        for kind_dir in sorted(folder.iterdir()):
            if kind_dir.is_symlink() or not kind_dir.is_dir():
                raise CalibrationError(f"unsafe calibration kind directory: {kind_dir}")
            for path in sorted(kind_dir.iterdir()):
                if path.suffix != ".json":
                    raise CalibrationError(f"unexpected calibration entry: {path}")
                row = self.get(kind_dir.name, path.stem)
                if row:
                    rows.append(row)
        return rows

    def put(self, record: dict[str, Any], *, replace: bool = False) -> Path:
        validate_record(record)
        path = self._path(record["kind"], record["key"]["sha256"])
        path.parent.mkdir(parents=True, exist_ok=True)
        if (
            path.parent.is_symlink()
            or self.root.is_symlink()
            or (self.root / "records").is_symlink()
        ):
            raise CalibrationError("unsafe calibration store directory")
        flags = os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW
        lock_fd = os.open(self.root / ".lock", flags, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            if path.exists() and not replace:
                raise CalibrationError(
                    "calibration record already exists (use replace=True)"
                )
            if path.is_symlink():
                raise CalibrationError("unsafe calibration record symlink")
            payload = _bytes(record) + b"\n"
            fd, name = tempfile.mkstemp(prefix=".calibration-", dir=path.parent)
            try:
                with os.fdopen(fd, "wb") as out:
                    out.write(payload)
                    out.flush()
                    os.fsync(out.fileno())
                os.replace(name, path)
                parent_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(parent_fd)
                finally:
                    os.close(parent_fd)
            finally:
                if os.path.exists(name):
                    os.unlink(name)
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)
        return path
