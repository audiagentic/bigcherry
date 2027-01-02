"""Typed, provider-agnostic validation and projection for recorder snapshot v1.

A snapshot is a non-atomic observation of process-cumulative provider totals.
Invalid provider payloads are isolated; envelope and namespace identity errors
cannot safely be isolated and are rejected.
"""

from __future__ import annotations

import copy
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

from . import run_records

SCHEMA_PATH = Path(__file__).parent / "schemas" / "recorder-snapshot-v1.schema.json"
_U64_MAX = (1 << 64) - 1
_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1
_NAME = re.compile(r"[a-z][a-z0-9_]*\Z")
_NAMESPACE = re.compile(r"[a-z][a-z0-9_.-]*\Z")
_STATUSES = ("ok", "unavailable", "error", "oversize", "not_reached")
_REASONS = (
    "snapshot_error", "not_ready", "not_registered", "process_exited",
    "timeout", "over_budget", "invalid_payload", "invalid_declaration",
    "counter_reset", "capture_incomplete",
)


class RecorderError(ValueError):
    """Malformed recorder envelope or incompatible benchmark window."""


class _JSONObject(dict):
    """Retain duplicate-key evidence without dropping unaffected providers."""

    def __init__(self, pairs: list[tuple[str, Any]]) -> None:
        super().__init__()
        self.duplicates: set[str] = set()
        for key, value in pairs:
            if key in self:
                self.duplicates.add(key)
            self[key] = value


def _has_duplicate(value: Any) -> bool:
    if isinstance(value, _JSONObject) and value.duplicates:
        return True
    if isinstance(value, dict):
        return any(_has_duplicate(v) for v in value.values())
    if isinstance(value, list):
        return any(_has_duplicate(v) for v in value)
    return False


def load_schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _check(value: Any, spec: dict, schema: dict, where: str) -> None:
    try:
        run_records._check_schema(value, spec, schema, where)
    except (run_records.RecordError, TypeError, ValueError) as exc:
        raise RecorderError(str(exc)) from exc


def _uint(value: Any, where: str) -> int:
    if type(value) is not int or not (0 <= value <= _U64_MAX):
        raise RecorderError(f"{where}: expected unsigned 64-bit integer")
    return value


def _decode(raw: bytes | str | dict) -> dict:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, (bytes, str)):
        raise RecorderError("snapshot must be JSON bytes, text or object")
    try:
        result = json.loads(raw, object_pairs_hook=_JSONObject)
    except (UnicodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise RecorderError(f"invalid snapshot JSON: {exc}") from exc
    if not isinstance(result, dict):
        raise RecorderError("snapshot must be an object")
    return result


def _provider(provider: dict, schema: dict) -> dict:
    """Return a validated copy; never return a partial provider's values."""
    if _has_duplicate(provider):
        raise RecorderError("duplicate provider JSON key")
    values = provider.get("values")
    # The schema checks the declaration/status; the runtime must check each
    # value against its declared type, not just generic JSON 'number'.
    declared = dict(provider)
    declared["values"] = {}
    _check(declared, schema["$defs"]["provider"], schema, "provider")
    version = provider["data_version"]
    if version < 1 or version > _U64_MAX:
        raise RecorderError("invalid provider data_version")
    fields = provider["fields"]
    names = [field["name"] for field in fields]
    if len(names) != len(set(names)):
        raise RecorderError("duplicate declared field")
    if any(f["kind"] == "counter" and f["type"] == "bool" for f in fields):
        raise RecorderError("boolean counter is not meaningful")
    if any((f["type"] == "bins1p") != ("max_items" in f) for f in fields):
        raise RecorderError("histogram max_items required only for bins1p")
    if not isinstance(values, dict):
        raise RecorderError("provider values must be an object")
    if provider["status"] == "ok":
        if "reason" in provider:
            raise RecorderError("ok provider cannot have failure reason")
    elif values:
        raise RecorderError("failed provider must not publish partial values")
    decls = {f["name"]: f for f in fields}
    clean_values = {}
    for name, value in values.items():
        if not isinstance(name, str) or not _NAME.fullmatch(name) or name not in decls:
            raise RecorderError("value absent from field declarations")
        field_type = decls[name]["type"]
        if field_type == "bins1p":
            max_items = decls[name].get("max_items")
            valid = (type(max_items) is int and max_items > 0 and type(value) is list
                     and len(value) == max_items and all(type(n) is int and 0 <= n <= _U64_MAX
                                                         for n in value))
        elif field_type == "bool":
            valid = type(value) is bool
        elif field_type == "i64":
            valid = type(value) is int and _I64_MIN <= value <= _I64_MAX
        elif field_type == "u64":
            valid = type(value) is int and 0 <= value <= _U64_MAX
        else:
            # Allow integral JSON numbers when exactly representable as f64;
            # never accept bool, overflow or a lossy integer conversion.
            valid = (type(value) is float and math.isfinite(value)) or (
                type(value) is int and abs(value) <= (1 << sys.float_info.mant_dig)
            )
        if not valid:
            raise RecorderError(f"{name}: invalid {field_type} scalar")
        clean_values[name] = float(value) if field_type == "f64" else value
    clean = {
        "namespace": provider["namespace"],
        "data_version": version,
        "status": provider["status"],
        "fields": [dict(f) for f in fields],
        "values": clean_values,
    }
    if "reason" in provider:
        clean["reason"] = provider["reason"]
    return clean


def _invalid_provider(provider: dict, schema: dict) -> dict:
    # Preserve a valid identity, status and declaration, but never any
    # potentially partial values or untrusted dynamic error strings.
    version = provider.get("data_version")
    if type(version) is not int or not 0 <= version <= _U64_MAX:
        version = 0  # unknown version, permissible only with error status
    fields = provider.get("fields", [])
    if _has_duplicate(fields):
        fields = []
    try:
        _check(fields, {"type": "array", "items": {"$ref": "#/$defs/field"}},
               schema, "provider.fields")
        names = [f["name"] for f in fields]
        if len(names) != len(set(names)):
            fields = []
    except RecorderError:
        fields = []
    return {
        "namespace": provider["namespace"], "data_version": version,
        "status": "error", "reason": "invalid_payload",
        "fields": copy.deepcopy(fields), "values": {},
    }


def validate_snapshot(raw: bytes | str | dict) -> dict:
    """Validate a snapshot, converting each invalid provider into an error.

    Duplicate or malformed namespaces and invalid process identity reject the
    entire snapshot; no last-wins behavior is allowed. Complete cannot become
    true when a provider fails validation.
    """
    snapshot = _decode(raw)
    schema = load_schema()
    # The root's own repeated keys (a second "providers" too) are on the parsed object, not on a copy of it.
    if getattr(snapshot, "duplicates", None) or _has_duplicate({k: v for k, v in snapshot.items() if k != "providers"}):
        raise RecorderError("duplicate envelope JSON key")
    if type(snapshot.get("providers")) is not list:
        raise RecorderError("providers must be an array")
    envelope = dict(snapshot)
    envelope["providers"] = []
    _check(envelope, schema, schema, "snapshot")
    _uint(snapshot["engine_instance"], "engine_instance")
    _uint(snapshot["process"]["start_mono_ns"], "process.start_mono_ns")
    _uint(snapshot["process"]["generation"], "process.generation")
    for name in ("sequence", "start_mono_ns", "end_mono_ns"):
        _uint(snapshot["capture"][name], f"capture.{name}")
    if snapshot["capture"]["end_mono_ns"] < snapshot["capture"]["start_mono_ns"]:
        raise RecorderError("capture end precedes start")
    if snapshot["capture"]["start_mono_ns"] < snapshot["process"]["start_mono_ns"]:
        raise RecorderError("capture precedes process start")
    seen: set[str] = set()
    providers: list[dict] = []
    for entry in snapshot["providers"]:
        if not isinstance(entry, dict):
            raise RecorderError("provider must have a namespace identity")
        ns = entry.get("namespace")
        if not isinstance(ns, str) or not _NAMESPACE.fullmatch(ns):
            raise RecorderError("invalid or absent provider namespace")
        if ns in seen:
            raise RecorderError(f"duplicate provider namespace: {ns}")
        seen.add(ns)
        try:
            providers.append(_provider(entry, schema))
        except (RecorderError, TypeError, KeyError, ValueError, OverflowError):
            providers.append(_invalid_provider(entry, schema))
    result = {
        "recorder_schema": 1,
        "engine_instance": snapshot["engine_instance"],
        "process": dict(snapshot["process"]),
        "capture": dict(snapshot["capture"]),
        "providers": providers,
        "complete": snapshot["complete"] and all(p["status"] == "ok" for p in providers),
    }
    # All returned results are canonical-JSON safe, even if an input provider
    # contained NaN or other non-JSON values.
    try:
        json.dumps(result, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise RecorderError(f"invalid snapshot envelope: {exc}") from exc
    return result


def worst_case_serialized_size(raw: bytes | str | dict) -> int:
    """Upper bound for compact, ASCII-escaped JSON from this declaration set.

    There is no arbitrary HTTP or owner write cap here: callers compare this
    computed upper bound with their real transport/persistence budget.
    Numeric widths derive from the declared bit widths and IEEE-754 f64.
    """
    snapshot = validate_snapshot(raw)
    maximum = copy.deepcopy(snapshot)
    maximum["engine_instance"] = _U64_MAX
    maximum["process"]["start_mono_ns"] = _U64_MAX
    maximum["process"]["generation"] = _U64_MAX
    for key in ("sequence", "start_mono_ns", "end_mono_ns"):
        maximum["capture"][key] = _U64_MAX
    maximum["capture"]["final"] = False  # longer JSON literal
    maximum["complete"] = False
    longest_status = max(_STATUSES, key=len)
    longest_reason = max(_REASONS, key=len)
    extra_float_bytes = 0
    # IEEE-754's maximum needed shortest-roundtrip significant digits, plus
    # a sign, decimal point, exponent marker/sign, and exponent digits.
    significant = math.ceil(sys.float_info.mant_dig * math.log10(2)) + 1
    exponent_digits = len(str(max(
        abs(sys.float_info.max_10_exp),
        abs(sys.float_info.min_10_exp - sys.float_info.dig - 1),
    )))
    float_width = 1 + significant + 1 + 1 + 1 + exponent_digits
    for provider in maximum["providers"]:
        provider["data_version"] = _U64_MAX
        provider["status"] = longest_status
        provider["reason"] = longest_reason
        provider["values"] = {}
        for field in provider["fields"]:
            kind = field["type"]
            if kind == "i64":
                value = _I64_MIN
            elif kind == "u64":
                value = _U64_MAX
            elif kind == "bool":
                value = False
            elif kind == "bins1p":
                value = [_U64_MAX] * field["max_items"]
            else:
                value = -sys.float_info.max
                extra_float_bytes += max(0, float_width - len(json.dumps(value)))
            provider["values"][field["name"]] = value
    encoded = json.dumps(maximum, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True, allow_nan=False).encode("ascii")
    return len(encoded) + extra_float_bytes


def read_owner_snapshot(
    run_dir: Path, session: dict, *, required: tuple[str, ...] = (),
) -> tuple[dict, bytes | None, dict, dict]:
    """Ingest the exact bounded native owner file, without an engine-specific key map.

    The owner records an explicit unavailable status even on failed starts.
    No missing file, invalid payload or required-provider failure becomes zero.
    Bytes returned here are passed through the ordinary MRC01 blob writer.
    """
    if not isinstance(session, dict) or not isinstance(session.get("recorder"), dict):
        raise RecorderError("native session lacks recorder status")
    receipt = session["recorder"]
    status = receipt.get("status")
    if not isinstance(required, tuple) or any(
        not isinstance(ns, str) or not _NAMESPACE.fullmatch(ns) for ns in required
    ):
        raise RecorderError("invalid required recorder provider declarations")
    if status == "unavailable":
        if set(receipt) != {"status", "reason"} or receipt["reason"] not in _REASONS:
            raise RecorderError("invalid unavailable recorder receipt")
        if required:
            raise RecorderError("required recorder snapshot unavailable: " + receipt["reason"])
        return ({"schema_version": 1, "data": dict(receipt)}, None, {}, {})
    if status != "available":
        raise RecorderError("unknown recorder receipt status")
    if set(receipt) != {
        "status", "file", "size_bytes", "complete", "providers",
        "captured_before_stop"
    } or receipt["file"] != "recorder.snapshot.v1.json":
        raise RecorderError("invalid recorder file receipt")
    if type(receipt["size_bytes"]) is not int or receipt["size_bytes"] <= 0:
        raise RecorderError("invalid recorder file size")
    if type(receipt["complete"]) is not bool or receipt["captured_before_stop"] is not True:
        raise RecorderError("recorder final capture status invalid")
    run_dir = Path(run_dir).resolve(strict=True)
    source = run_dir / receipt["file"]
    if source.is_symlink() or not source.is_file():
        raise RecorderError("recorder file is missing or unsafe")
    if source.stat().st_size != receipt["size_bytes"]:
        raise RecorderError("recorder file size differs from owner receipt")
    raw = source.read_bytes()
    snap = validate_snapshot(raw)
    if len(raw) > worst_case_serialized_size(snap):
        raise RecorderError("recorder exceeded registered provider size bound")
    statuses = [
        {k: p[k] for k in ("namespace", "status", "reason") if k in p}
        for p in snap["providers"]
    ]
    if (snap["complete"] != receipt["complete"]
            or statuses != receipt["providers"]):
        raise RecorderError("recorder file differs from native owner receipt")
    by_namespace = {p["namespace"]: p for p in snap["providers"]}
    for ns in required:
        if ns not in by_namespace or by_namespace[ns]["status"] != "ok":
            raise RecorderError(f"required recorder provider unavailable: {ns}")
    metrics, specs = project_metrics(snap)
    metadata = {
        "status": "available", "complete": snap["complete"],
        "providers": statuses, "capture": dict(snap["capture"]),
        "process": dict(snap["process"]),
    }
    return ({"schema_version": 1, "data": metadata}, raw, metrics, specs)


def window_delta(start: bytes | str | dict, end: bytes | str | dict) -> dict:
    """Produce counter differences and end gauges for one process window.

    Mismatched identity/declarations, sequence rewind and counter resets refuse
    the window; missing fields remain absent, never silently become zero.
    """
    first, last = validate_snapshot(start), validate_snapshot(end)
    if (first["engine_instance"], first["process"]) != (last["engine_instance"], last["process"]):
        raise RecorderError("different process identity")
    if (last["capture"]["sequence"] <= first["capture"]["sequence"]
            or last["capture"]["end_mono_ns"] < first["capture"]["end_mono_ns"]):
        raise RecorderError("capture sequence or monotonic time went backwards")
    before = {p["namespace"]: p for p in first["providers"]}
    after = {p["namespace"]: p for p in last["providers"]}
    if before.keys() != after.keys():
        raise RecorderError("registered provider set changed")
    providers = []
    for namespace, current in after.items():
        previous = before[namespace]
        if previous["data_version"] != current["data_version"]:
            raise RecorderError(f"{namespace}: data version changed")
        if previous["fields"] != current["fields"]:
            raise RecorderError(f"{namespace}: field declaration/unit changed")
        derived = copy.deepcopy(current)
        derived["values"] = {}
        if previous["status"] == current["status"] == "ok":
            declarations = {field["name"]: field for field in current["fields"]}
            for name, finish in current["values"].items():
                field = declarations[name]
                if field["kind"] == "gauge":
                    derived["values"][name] = finish
                elif name in previous["values"]:
                    delta = finish - previous["values"][name]
                    if delta < 0:
                        raise RecorderError(f"{namespace}.{name}: counter went backwards")
                    max_delta = _I64_MAX if field["type"] == "i64" else _U64_MAX
                    if delta > max_delta:
                        raise RecorderError(f"{namespace}.{name}: counter delta overflow")
                    derived["values"][name] = delta
        else:
            derived["status"] = "unavailable"
            derived["reason"] = "capture_incomplete"
        providers.append(derived)
    last["providers"] = providers
    last["complete"] = first["complete"] and last["complete"] and all(
        p["status"] == "ok" for p in providers
    )
    return last


def _metric_name(namespace: str, name: str) -> str:
    # Injective, schema-safe encoding (including literal underscores) avoids
    # collisions between e.g. "a.b", "a-b" and "a_b" namespaces.
    return "".join(c if c.isalnum() else f"_x{ord(c):02x}_"
                   for c in namespace + "." + name)


def project_metrics(
    raw: bytes | str | dict, *, counter_aggregation: str = "process_total"
) -> tuple[dict[str, dict[str, int | float]], dict[str, dict[str, dict]]]:
    """Project declared directional numeric outcomes, never per namespace.

    Neutral diagnostics and bool gauges remain in raw provenance because MRC01
    directions are higher/lower only. All projected values are informational
    (ungated); an outcome-specific gate needs a separately specified workload.
    Call with counter_aggregation='window_delta' for a window_delta result.
    """
    if counter_aggregation not in ("process_total", "window_delta"):
        raise RecorderError("unsupported counter aggregation")
    snapshot = validate_snapshot(raw)
    metrics: dict[str, dict[str, int | float]] = {
        "decode": {}, "prefill": {}, "ttft": {},
    }
    specs: dict[str, dict[str, dict]] = {
        "decode": {}, "prefill": {}, "ttft": {},
    }
    for provider in snapshot["providers"]:
        if provider["status"] != "ok":
            continue
        for field in provider["fields"]:
            name = field["name"]
            if (not field["comparable"] or field["better"] == "neutral"
                    or field["type"] == "bool" or name not in provider["values"]):
                continue
            group = field["phase"]
            metrics.setdefault(group, {})
            specs.setdefault(group, {})
            key = _metric_name(provider["namespace"], name)
            metrics[group][key] = provider["values"][name]
            aggregation = counter_aggregation if field["kind"] == "counter" else "end_value"
            specs[group][key] = {
                "direction": field["better"], "gated": False,
                "unit": field["unit"], "aggregation": aggregation,
                "definition": f"recorder:{provider['namespace']}.{name}:v{provider['data_version']}:{field['kind']}",
            }
    return metrics, specs
