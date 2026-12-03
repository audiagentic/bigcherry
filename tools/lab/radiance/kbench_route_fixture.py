#!/usr/bin/env python3
"""Card-free v3 request-capture decoder, typed fixture manifest and checks (harness ladder H04).

Decodes the worker's v3 request captures as written by capture_request and read by
load_replay (engines/radiance/components/moe-remote/worker_harness.h:17-40, :88-109):

  CaptureHeader   9 x uint32  magic, version, layer, rows, route_count, hidden,
                              experts, top_k, act_group            (worker_harness.h:11-15)
  slot map        experts x int32   the layer's runtime slots, -1 = absent (:32)
  routes          route_count x Route: int32 token, int32 expert,
                  uint16 weight_bf16, uint16 slot (moe_remote_shm.h:83-87)  (:33)
  activation q    rows x hidden bytes (E4M3 codes)                 (:36)
  activation s    rows x hidden/act_group x float32                (:37)

Explicit little-endian throughout (the capture host's native order on x86/ARM). The
decoder mirrors load_replay's header bounds exactly and checks every length for
overflow and against a maximum allocation before reading a section. No pickle, no
path in any output: the fixture manifest (schema 1) binds the decoded content to
frozen model metadata by digest only. The digests are content hashes for
determinism only -- there is no tamper machinery.

The v3 capture is a de-identified real route/activation record: it stores the exact
route pattern (order, repeated experts, per-expert runs, weights, tails, the
zero-route tokens) and the quantised activation planes; it never stores request
text or model weights, and the bf16 activation plane is absent by design
(worker_harness.h:34-35).

Semantic validation. decode_capture is the raw-byte, structural decoder: it proves
the bytes are a v3 capture of this layout, nothing more. validate_capture adds the
semantic checks a decoder cannot make from lengths alone (route token/expert/slot
ranges, duplicate (token, slot), non-finite bf16 weights, slot-map values, and the
activation contract below); the fixture export (the CLI `decode` command and
build_manifest) refuses a capture with any named problem instead of summarising it.

Activation contract, derived from the capture producer's quant_act_fp8 /
had_quant_act_fp8 (libr4d/r4d_quant_act_fp8.hip), with the matching gated
encoder in engines/radiance/components/moe-remote/moe_lane_quant.h:99-113
and libr4d q8_top<false>() == 448:
  E4M3 codes  the value is clamped to [-448, 448] before encoding, so the signed
              NaN codes 0x7f/0xff are unreachable and +-448 saturates to 0x7e/0xfe;
              every other code is a legal finite encoding (subnormals included).
  f32 scales  sc = m > 0 ? m * (1/448) : 1.0. Eligible fixtures require
              finite, strictly positive scales; nonfinite input and floating
              point underflow can violate that contract and are refused.
Legality is derived from that encoder; no ordinary finite encoding is refused for
looking unusual.

Manifest portability. The committed-bound manifest carries no paths and no host
names: build_manifest checks every metadata value (portable identifiers, 64
lowercase hex digests) BEFORE serializing and raises ManifestError on a refusal.
An eligible fixture carries all six frozen metadata fields; without them the
manifest is still emitted, with status "incomplete" and the missing fields named
in status_reasons. validate_manifest enforces the exact schema 1 contract and
refuses malformed manifests by name, never by an attribute error.

CLI exit codes: 0 ok; 1 semantic capture refusal (problems named on stderr);
2 structural refusal (not a v3 capture); 3 metadata input refusal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import sys
from pathlib import Path

# The capture bounds, from the source (no hand-picked values):
CAPTURE_MAGIC = 0x52335243            # "CR3R" (worker_harness.h:15)
CAPTURE_VERSION = 3                   # (worker_harness.h:14)
K_MAX_HIDDEN = 16384                  # load_replay's capture bound (worker_harness.h:92)
K_MAX_EXPERTS = 4096                  # (worker_harness.h:92)
K_MAX_TOP_K = 16                      # kMaxTopK (moe_remote_shm.h:37)
K_MAX_ROWS = 4096                     # kMaxRows (moe_remote_shm.h:41)
K_MAX_LAYERS = 128                    # kMaxLayers (moe_remote_shm.h:42)
ROUTE_BYTES = 12                      # struct Route (moe_remote_shm.h:83-87)
HEADER_FORMAT = "<9I"
HEADER_BYTES = struct.calcsize(HEADER_FORMAT)   # 36
ROUTE_FORMAT = "<iiHH"
MANIFEST_SCHEMA = 1
ORIGIN = "v3 capture"
STATUS_ELIGIBLE = "eligible"
STATUS_INCOMPLETE = "incomplete"
# The forbidden E4M3 codes: the signed NaNs the encoder cannot produce
# (moe_lane_quant.h:18-19,107-108, q8_top<false>() == 448).
FORBIDDEN_E4M3 = (0x7F, 0xFF)
# Diagnostic display budget only (not an admission threshold): keep a bad
# plane from producing an unbounded log while still reporting the total.
MAX_PLANE_PROBLEMS = 16
# The manifest's frozen metadata, in canonical order. Digest fields must be 64
# lowercase hex; identifier fields must be portable (no path separators, drive/URI colon, or control characters).
METADATA_FIELDS = ("model_pin", "model_sha256", "container_sha256",
                   "rank_role", "graph_receipt", "issue_receipt")
DIGEST_FIELDS = frozenset(("model_sha256", "container_sha256"))
# The exact plane contract (schema 1): what the planes are and what is legal in
# them, from the encoder above.
PLANES_ACTIVATION = {
    "encoding": "e4m3",
    "scale": "f32 per act_group",
    "contract": ("worker-quantised planes; the bf16 plane is empty in v3; the E4M3 NaN "
                 "codes 0x7f/0xff are forbidden (the encoder clamps to +-448) and the "
                 "f32 scale per act_group is strictly finite and positive "
                 "(moe_lane_quant.h:100-108, q8_top<false>() = 448)"),
}

# The exact schema 1 key sets (no more, no less, at each level).
_TOP_KEYS = ("schema", "origin", "status", "status_reasons", "capture",
             "route_pattern", "planes", "provenance")
_CAPTURE_KEYS = ("version", "layer", "rows", "route_count", "hidden", "experts",
                 "top_k", "act_group", "byte_order", "section_bytes", "section_sha256", "offsets",
                 "content_sha256", "fixture_id")
_GEOMETRY_KEYS = ("version", "layer", "rows", "route_count", "hidden", "experts",
                  "top_k", "act_group")
_SECTION_NAMES = ("header", "slots", "routes", "actq", "acts")
_OFFSET_NAMES = ("slots", "routes", "actq", "acts", "end")
_PATTERN_KEYS = ("per_expert", "experts_routed", "max_run", "tokens_routed",
                 "tokens_unrouted", "zero_routes")
_PROVENANCE_KEYS = ("capture_source_sha256", "capture_source_version") + METADATA_FIELDS
_ACTIVATION_KEYS = ("encoding", "scale", "contract")
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")


class CaptureError(ValueError):
    """A structural refusal: the bytes are not a v3 capture of this format."""


class ManifestError(ValueError):
    """A pre-serialization refusal: the capture or its metadata cannot be bound
    into a committed-bound manifest as given (the named problem is in the text)."""


def max_capture_bytes() -> int:
    """The largest byte count any capture whose header passes the bounds can have:
    act_group = 1 makes the scale plane as wide (in elements) as the code plane."""
    return (HEADER_BYTES
            + 4 * K_MAX_EXPERTS
            + ROUTE_BYTES * K_MAX_ROWS * K_MAX_TOP_K
            + K_MAX_ROWS * K_MAX_HIDDEN
            + 4 * K_MAX_ROWS * K_MAX_HIDDEN)


class Capture:
    """The decoded, typed capture. Planes stay raw bytes (canonical little-endian)."""

    __slots__ = ("magic", "version", "layer", "rows", "route_count", "hidden",
                 "experts", "top_k", "act_group", "slots", "routes", "actq", "acts")

    def __init__(self, header, slots, routes, actq, acts):
        (self.magic, self.version, self.layer, self.rows, self.route_count,
         self.hidden, self.experts, self.top_k, self.act_group) = header
        self.slots = slots          # [int] experts entries, -1 = absent
        self.routes = routes        # [(token, expert, weight_bf16, slot)]
        self.actq = actq            # bytes, rows * hidden E4M3 codes
        self.acts = acts            # bytes, rows * hidden/act_group float32

    @property
    def scale_rows(self) -> int:
        return self.rows * (self.hidden // self.act_group)

    def section_bytes(self):
        return {"header": HEADER_BYTES,
                "slots": 4 * self.experts,
                "routes": ROUTE_BYTES * self.route_count,
                "actq": self.rows * self.hidden,
                "acts": 4 * self.scale_rows}

    def plane_offsets(self):
        """The deterministic plane offsets, derived cumulatively from the header
        and section sizes: the header is at 0, each plane follows the previous,
        and "end" is the capture length."""
        sizes = self.section_bytes()
        out, off = {}, HEADER_BYTES
        for name in ("slots", "routes", "actq", "acts"):
            out[name] = off
            off += sizes[name]
        out["end"] = off
        return out


def _check(cond, why):
    if not cond:
        raise CaptureError(why)


def decode_capture(path, max_bytes: int | None = None) -> Capture:
    """Decode one v3 capture file. Raises CaptureError with the named refusal.

    max_bytes caps every allocation; the default is max_capture_bytes(), the
    derived ceiling above, so an impossible header is refused before its planes
    would be read. Structural only: the semantic problems (invalid routes,
    duplicate slots, contract-violating planes) are named by validate_capture,
    which the export boundary must apply before summarizing or manifesting."""
    if max_bytes is None:
        max_bytes = max_capture_bytes()
    _check(_is_int(max_bytes) and max_bytes >= HEADER_BYTES,
           "maximum allocation must be an integer at least the header size")
    # The cap is enforced on the size before any allocation: no valid capture
    # can exceed max_capture_bytes(), so an oversized file is refused unread.
    if Path(path).stat().st_size > max_bytes:
        raise CaptureError(
            f"file is {Path(path).stat().st_size} bytes, above the {max_bytes}-byte maximum allocation")
    with Path(path).open("rb") as source:
        return _decode_stream(source, max_bytes)


def _decode_stream(source, max_bytes: int) -> Capture:
    # Read geometry first, then only the derived payload plus one trailing-byte
    # probe. Neither a growing file nor an impossible header triggers an
    # unbounded read. The same descriptor supplies header and payload.
    data = source.read(HEADER_BYTES)
    if len(data) < HEADER_BYTES:
        raise CaptureError(f"truncated: header needs {HEADER_BYTES} bytes, file has {len(data)}")
    header = struct.unpack_from(HEADER_FORMAT, data, 0)
    (magic, version, layer, rows, route_count, hidden, experts, top_k, act_group) = header
    # The header bounds, load_replay's (worker_harness.h:91-94), each named.
    _check(magic == CAPTURE_MAGIC, f"bad magic 0x{magic:08x}, want 0x{CAPTURE_MAGIC:08x}")
    _check(version == CAPTURE_VERSION, f"unsupported capture version {version}, want {CAPTURE_VERSION}")
    _check(0 < hidden <= K_MAX_HIDDEN, f"hidden {hidden} outside 1..{K_MAX_HIDDEN}")
    _check(0 < experts <= K_MAX_EXPERTS, f"experts {experts} outside 1..{K_MAX_EXPERTS}")
    _check(0 < top_k <= K_MAX_TOP_K, f"top_k {top_k} outside 1..{K_MAX_TOP_K}")
    _check(act_group > 0 and hidden % act_group == 0,
           f"act_group {act_group} does not divide hidden {hidden}")
    _check(layer < K_MAX_LAYERS, f"layer {layer} >= {K_MAX_LAYERS}")
    _check(0 < rows <= K_MAX_ROWS, f"rows {rows} outside 1..{K_MAX_ROWS}")
    _check(route_count <= K_MAX_ROWS * top_k,
           f"route_count {route_count} above {K_MAX_ROWS} * top_k {top_k}")
    probe = Capture(header, [], [], b"", b"")
    sizes = probe.section_bytes()
    total = sum(sizes.values())
    if total > max_bytes:
        raise CaptureError(f"planes need {total} bytes, above the {max_bytes}-byte maximum allocation")
    data += source.read(total - HEADER_BYTES + 1)
    if len(data) < total:
        offset, missing = HEADER_BYTES, None
        for name, size in sizes.items():
            if name == "header":
                continue
            if len(data) < offset + size:
                missing = name
                break
            offset += size
        raise CaptureError(f"truncated: the {missing} section is incomplete")
    if len(data) > total:
        raise CaptureError(f"trailing: {len(data) - total} bytes after the scale plane")
    off = HEADER_BYTES
    slots = list(struct.unpack_from(f"<{experts}i", data, off))
    off += sizes["slots"]
    routes = [struct.unpack_from(ROUTE_FORMAT, data, off + ROUTE_BYTES * i)
              for i in range(route_count)]
    off += sizes["routes"]
    actq = data[off:off + sizes["actq"]]
    off += sizes["actq"]
    acts = data[off:off + sizes["acts"]]
    return Capture(header, slots, routes, actq, acts)


def _bf16_finite(bits: int) -> bool:
    """True unless the bf16 bits are NaN or infinity (the sign bit is irrelevant):
    exponent 0xFF is the non-finite range whether or not the mantissa is zero."""
    return ((bits >> 7) & 0xFF) != 0xFF


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_hex64(v) -> bool:
    return isinstance(v, str) and _HEX64.match(v) is not None


def _is_portable(v) -> bool:
    """A portable identifier: a non-empty string with no path separators, drive/URI colon, or control characters, so a
    host path (absolute or relative) cannot enter a committed-bound manifest."""
    return (isinstance(v, str) and bool(v.strip())
            and not any(ch in v for ch in ("/", "\\", ":"))
            and all(ch.isprintable() for ch in v))


def _geometry_problems(geometry) -> list[str]:
    """Shared v3 geometry bounds; uint32 wire fields exclude negative values."""
    problems = []
    bounds = {"version": (CAPTURE_VERSION, CAPTURE_VERSION),
              "layer": (0, K_MAX_LAYERS - 1), "rows": (1, K_MAX_ROWS),
              "hidden": (1, K_MAX_HIDDEN), "experts": (1, K_MAX_EXPERTS),
              "top_k": (1, K_MAX_TOP_K), "act_group": (1, K_MAX_HIDDEN),
              "route_count": (0, K_MAX_ROWS * K_MAX_TOP_K)}
    for name, (lo, hi) in bounds.items():
        value = geometry.get(name)
        if not _is_int(value) or not lo <= value <= hi:
            problems.append(f"capture.{name} {value!r} outside {lo}..{hi}")
    if problems:
        return problems
    if geometry["hidden"] % geometry["act_group"]:
        problems.append("capture.act_group does not divide hidden")
    if geometry["route_count"] > geometry["rows"] * geometry["top_k"]:
        problems.append("capture.route_count exceeds rows * top_k")
    return problems


def validate_capture(c: Capture) -> list[str]:
    """The semantic checks a decoder cannot make from lengths alone. Returns the
    named problems (empty when the capture is sound). The route content and the
    activation planes are what the fixture preserves, so these run even though
    the worker's load_replay trusts them: a fixture built from a corrupt capture
    is worse than none. Planes are checked against the activation contract in
    the module docstring, derived from moe_lane_quant.h."""
    geometry = {name: getattr(c, name) for name in _GEOMETRY_KEYS}
    problems = _geometry_problems(geometry)
    # Retain the detailed route-grid diagnostic below.
    problems = [p for p in problems if p != "capture.route_count exceeds rows * top_k"]
    if c.magic != CAPTURE_MAGIC:
        problems.append("capture.magic does not match v3")
    if problems:
        return problems
    expected = c.section_bytes()
    for name, values, count in (("slots", c.slots, c.experts),
                                 ("routes", c.routes, c.route_count),
                                 ("actq", c.actq, expected["actq"]),
                                 ("acts", c.acts, expected["acts"])):
        if not isinstance(values, (list, tuple) if name in ("slots", "routes") else bytes):
            problems.append(f"capture.{name} has the wrong type")
        elif len(values) != count:
            problems.append(f"capture.{name} length {len(values)} != {count}")
    if problems:
        return problems
    for i, route in enumerate(c.routes):
        if (not isinstance(route, (list, tuple)) or len(route) != 4
                or not all(_is_int(v) for v in route)):
            problems.append(f"route {i}: expected four integers")
        elif not (0 <= route[2] <= 0xFFFF and 0 <= route[3] <= 0xFFFF):
            problems.append(f"route {i}: weight/slot outside uint16 wire range")
    for i, slot in enumerate(c.slots):
        if not _is_int(slot) or not -1 <= slot < (1 << 31):
            problems.append(f"slot map {i}: value {slot!r} below -1 or outside int32")
    if problems:
        return problems
    if c.route_count > c.rows * c.top_k:
        problems.append(f"route_count {c.route_count} exceeds rows {c.rows} * top_k {c.top_k}")
    seen = set()
    for i, (token, expert, weight, slot) in enumerate(c.routes):
        where = f"route {i}"
        if not 0 <= token < c.rows:
            problems.append(f"{where}: token {token} outside 0..{c.rows - 1}")
        if not 0 <= expert < c.experts:
            problems.append(f"{where}: expert {expert} outside 0..{c.experts - 1}")
        if not 0 <= slot < c.top_k:
            problems.append(f"{where}: slot {slot} outside 0..{c.top_k - 1}")
        if not _bf16_finite(weight):
            problems.append(f"{where}: non-finite bf16 weight 0x{weight:04x}")
        key = (token, slot)
        if key in seen:
            problems.append(f"{where}: duplicate (token, slot) {key}")
        seen.add(key)
    for e, s in enumerate(c.slots):
        if s < -1:
            problems.append(f"slot map {e}: value {s} below -1")
    forbidden = 0
    for i, code in enumerate(c.actq):
        if code in FORBIDDEN_E4M3:
            forbidden += 1
            if forbidden <= MAX_PLANE_PROBLEMS:
                problems.append(f"activation code {i}: forbidden E4M3 NaN 0x{code:02x}")
    if forbidden > MAX_PLANE_PROBLEMS:
        problems.append(f"activation: {forbidden} forbidden E4M3 codes in total, "
                        f"{MAX_PLANE_PROBLEMS} listed")
    bad_scales = 0
    for i, (scale,) in enumerate(struct.iter_unpack("<f", c.acts)):
        if math.isfinite(scale):
            if scale <= 0.0:
                bad_scales += 1
                if bad_scales <= MAX_PLANE_PROBLEMS:
                    problems.append(f"activation scale {i}: non-positive {scale!r}")
        else:
            bad_scales += 1
            if bad_scales <= MAX_PLANE_PROBLEMS:
                bits = struct.unpack("<I", struct.pack("<f", scale))[0]
                problems.append(f"activation scale {i}: non-finite f32 0x{bits:08x}")
    if bad_scales > MAX_PLANE_PROBLEMS:
        problems.append(f"activation: {bad_scales} contract-violating scales in total, "
                        f"{MAX_PLANE_PROBLEMS} listed")
    return problems


def _canonical(c: Capture, planes: bool) -> bytes:
    out = struct.pack(HEADER_FORMAT, c.magic, c.version, c.layer, c.rows, c.route_count,
                      c.hidden, c.experts, c.top_k, c.act_group)
    out += struct.pack(f"<{c.experts}i", *c.slots)
    for token, expert, weight, slot in c.routes:
        out += struct.pack(ROUTE_FORMAT, token, expert, weight, slot)
    if planes:
        out += c.actq + c.acts
    return out


def capture_digest(c: Capture) -> str:
    """sha256 of the full typed content (header, slot map, routes, both planes) in
    canonical section order: the exact-bytes identity, for determinism only."""
    return hashlib.sha256(_canonical(c, planes=True)).hexdigest()


def section_digests(c: Capture) -> dict[str, str]:
    """Deterministic section identities, including each raw activation plane."""
    data = _canonical(c, planes=True)
    offset = 0
    result = {}
    for name, length in c.section_bytes().items():
        result[name] = hashlib.sha256(memoryview(data)[offset:offset + length]).hexdigest()
        offset += length
    return result


def fixture_id(c: Capture) -> str:
    """sha256 of the logical fixture: geometry, slot map and the de-identified
    route pattern, without the activation planes. The stable logical ID is
    separate from the physical plane content, as the ladder design requires."""
    return hashlib.sha256(_canonical(c, planes=False)).hexdigest()


def route_pattern(c: Capture) -> dict:
    """The de-identified route summary: per-expert counts, runs, tails and the
    zero-route tokens. Order and weights live in the capture itself. Call with a
    sound capture: an out-of-range expert would index this summary wrongly."""
    counts = [0] * c.experts
    routed_tokens = set()
    for token, expert, _weight, _slot in c.routes:
        counts[expert] += 1
        routed_tokens.add(token)
    runs = [n for n in counts if n]
    return {"per_expert": counts,
            "experts_routed": len(runs),
            "max_run": max(runs) if runs else 0,
            "tokens_routed": len(routed_tokens),
            "tokens_unrouted": c.rows - len(routed_tokens),
            "zero_routes": c.route_count == 0}


def build_manifest(c: Capture, file_sha256: str, *, model_pin: str | None = None,
                   model_sha256: str | None = None, container_sha256: str | None = None,
                   rank_role: str | None = None, graph_receipt: str | None = None,
                   issue_receipt: str | None = None) -> dict:
    """Fixture manifest v1: the capture's geometry, canonical section sizes and
    cumulative plane offsets, digests and de-identified route pattern, bound to
    the frozen model metadata the run used.

    Refuses before serializing (ManifestError, named): a capture with any
    semantic problem, a source digest that is not 64 lowercase hex, and any
    metadata value that is not a portable identifier or a 64 lowercase hex
    digest -- so no host path, no malformed field and no invalid capture can
    enter a committed-bound manifest. With all six metadata fields the status
    is "eligible"; with any missing it is "incomplete" and the missing fields
    are named in status_reasons, in canonical order."""
    problems = validate_capture(c)
    if problems:
        raise ManifestError(
            f"capture is not exportable: {problems[0]} ({len(problems)} problem(s) in total)")
    if not _is_hex64(file_sha256):
        raise ManifestError(f"capture source digest {file_sha256!r} is not 64 lowercase hex")
    meta = {"model_pin": model_pin, "model_sha256": model_sha256,
            "container_sha256": container_sha256, "rank_role": rank_role,
            "graph_receipt": graph_receipt, "issue_receipt": issue_receipt}
    for name in METADATA_FIELDS:
        value = meta[name]
        if value is None:
            continue
        if name in DIGEST_FIELDS:
            if not _is_hex64(value):
                raise ManifestError(f"provenance {name} {value!r} is not 64 lowercase hex")
        elif not _is_portable(value):
            raise ManifestError(
                f"provenance {name} {value!r} is not a portable identifier: "
                "no host paths in a committed-bound manifest")
    if file_sha256 != capture_digest(c):
        raise ManifestError("capture source digest does not match the decoded content")
    missing = [name for name in METADATA_FIELDS if meta[name] is None]
    return {
        "schema": MANIFEST_SCHEMA,
        "origin": ORIGIN,
        "status": STATUS_INCOMPLETE if missing else STATUS_ELIGIBLE,
        "status_reasons": missing,
        "capture": {
            "version": c.version,
            "layer": c.layer,
            "rows": c.rows,
            "route_count": c.route_count,
            "hidden": c.hidden,
            "experts": c.experts,
            "top_k": c.top_k,
            "act_group": c.act_group,
            "byte_order": "little",
            "section_bytes": c.section_bytes(),
            "section_sha256": section_digests(c),
            "offsets": c.plane_offsets(),
            "content_sha256": capture_digest(c),
            "fixture_id": fixture_id(c),
        },
        "route_pattern": route_pattern(c),
        "planes": {"activation": dict(PLANES_ACTIVATION)},
        "provenance": {
            "capture_source_sha256": file_sha256,
            "capture_source_version": c.version,
            **meta,
        },
    }


def _exact_keys(obj: dict, keys, where: str, problems: list[str]) -> None:
    """Named refusals for missing or unexpected keys at one level of the schema."""
    for key in obj:
        if key not in keys:
            problems.append(f"{where}: unexpected key {key!r}")
    for key in keys:
        if key not in obj:
            problems.append(f"{where}: missing key {key!r}")


def _section(m: dict, name: str, problems: list[str]):
    """Fetch one dict section of the manifest, naming a missing or wrong-typed
    one. Returns None when the section cannot be checked further."""
    if name not in m:
        problems.append(f"manifest: missing key {name!r}")
        return None
    value = m[name]
    if not isinstance(value, dict):
        problems.append(f"manifest {name} is not an object: {type(value).__name__}")
        return None
    return value


def validate_manifest(m, c: Capture | None = None) -> list[str]:
    """The schema 1 contract as named problems (empty when the manifest is
    sound): the exact allowed keys at every level, integer/boolean/string
    types, 64 lowercase hex digests, portable identifiers, canonical section
    sizes, cumulative plane offsets, the exact plane contract, source version
    identity, and status consistent with the provenance. With c, also the
    capture identity: geometry, digests, section bytes and route pattern must
    re-describe the capture it binds. A malformed manifest is refused by name,
    never by an attribute error."""
    if c is not None:
        capture_problems = validate_capture(c)
        if capture_problems:
            return ["manifest bound capture: " + p for p in capture_problems]
    if not isinstance(m, dict):
        return [f"manifest is not an object: {type(m).__name__}"]
    problems: list[str] = []
    _exact_keys(m, _TOP_KEYS, "manifest", problems)
    if not _is_int(m.get("schema")) or m.get("schema") != MANIFEST_SCHEMA:
        problems.append(f"manifest schema {m.get('schema')!r}, want {MANIFEST_SCHEMA}")
    if not isinstance(m.get("origin"), str) or m.get("origin") != ORIGIN:
        problems.append(f"manifest origin {m.get('origin')!r}, want {ORIGIN!r}")
    status = m.get("status")
    if status not in (STATUS_ELIGIBLE, STATUS_INCOMPLETE):
        problems.append(f"manifest status {status!r}, want {STATUS_ELIGIBLE!r} or {STATUS_INCOMPLETE!r}")
    reasons = m.get("status_reasons")
    if not isinstance(reasons, list) or not all(isinstance(r, str) for r in reasons):
        problems.append(f"manifest status_reasons {reasons!r} is not a list of strings")
    prov = _section(m, "provenance", problems)
    missing_meta = None
    if prov is not None:
        _exact_keys(prov, _PROVENANCE_KEYS, "manifest provenance", problems)
        src = prov.get("capture_source_sha256")
        if not _is_hex64(src):
            problems.append(f"manifest provenance.capture_source_sha256 {src!r} is not 64 lowercase hex")
        srcv = prov.get("capture_source_version")
        if not _is_int(srcv):
            problems.append(f"manifest provenance.capture_source_version {srcv!r} is not an integer")
        for name in METADATA_FIELDS:
            value = prov.get(name)
            if value is None:
                continue
            if name in DIGEST_FIELDS:
                if not _is_hex64(value):
                    problems.append(f"manifest provenance.{name} {value!r} is not 64 lowercase hex")
            elif not _is_portable(value):
                problems.append(
                    f"manifest provenance.{name} {value!r} is not a portable identifier: "
                    "no host paths in a committed-bound manifest")
        missing_meta = [name for name in METADATA_FIELDS if prov.get(name) is None]
        if isinstance(reasons, list) and all(isinstance(r, str) for r in reasons):
            if reasons != missing_meta:
                problems.append(
                    f"manifest status_reasons {reasons!r} != missing provenance fields {missing_meta}")
        if status in (STATUS_ELIGIBLE, STATUS_INCOMPLETE):
            want = STATUS_INCOMPLETE if missing_meta else STATUS_ELIGIBLE
            if status != want:
                problems.append(f"manifest status {status!r}, want {want!r} for this provenance")
    cap = _section(m, "capture", problems)
    if cap is not None:
        _exact_keys(cap, _CAPTURE_KEYS, "manifest capture", problems)
        for name in _GEOMETRY_KEYS:
            value = cap.get(name)
            if not _is_int(value):
                problems.append(f"manifest capture.{name} {value!r} is not an integer")
            elif c is not None and value != getattr(c, name):
                problems.append(f"manifest capture.{name} {value!r} != capture {getattr(c, name)!r}")
        problems.extend("manifest " + p for p in _geometry_problems(cap))
        if (prov is not None and _is_hex64(prov.get("capture_source_sha256"))
                and _is_hex64(cap.get("content_sha256"))
                and prov["capture_source_sha256"] != cap["content_sha256"]):
            problems.append("manifest capture source digest does not match content_sha256")
        if cap.get("byte_order") != "little":
            problems.append("manifest capture.byte_order must be little")
        section_hashes = cap.get("section_sha256")
        if not isinstance(section_hashes, dict):
            problems.append("manifest capture.section_sha256 is not an object")
        else:
            _exact_keys(section_hashes, _SECTION_NAMES, "manifest capture.section_sha256", problems)
            expected_hashes = section_digests(c) if c is not None else None
            for name in _SECTION_NAMES:
                if not _is_hex64(section_hashes.get(name)):
                    problems.append(f"manifest capture.section_sha256.{name} is not 64 lowercase hex")
                elif expected_hashes is not None and section_hashes[name] != expected_hashes[name]:
                    problems.append(f"manifest capture.section_sha256.{name} does not match capture")
        sizes = None
        if "section_bytes" not in cap:
            problems.append("manifest capture: missing key 'section_bytes'")
        elif not isinstance(cap["section_bytes"], dict):
            problems.append(f"manifest capture.section_bytes is not an object: "
                            f"{type(cap['section_bytes']).__name__}")
        else:
            sizes = cap["section_bytes"]
            _exact_keys(sizes, _SECTION_NAMES, "manifest capture.section_bytes", problems)
            for name in _SECTION_NAMES:
                if not _is_int(sizes.get(name)) or sizes.get(name) < 0:
                    problems.append(
                        f"manifest capture.section_bytes.{name} {sizes.get(name)!r} "
                        "is not a non-negative integer")
            if all(_is_int(sizes.get(name)) and sizes.get(name) >= 0 for name in _SECTION_NAMES):
                if (all(_is_int(cap.get(name)) for name in ("rows", "hidden", "experts",
                                                            "route_count", "act_group"))
                        and cap.get("act_group") and cap.get("hidden") % cap.get("act_group") == 0):
                    expect = {"header": HEADER_BYTES,
                              "slots": 4 * cap["experts"],
                              "routes": ROUTE_BYTES * cap["route_count"],
                              "actq": cap["rows"] * cap["hidden"],
                              "acts": 4 * cap["rows"] * (cap["hidden"] // cap["act_group"])}
                    for name, want in expect.items():
                        if sizes.get(name) != want:
                            problems.append(
                                f"manifest capture.section_bytes.{name} {sizes.get(name)!r}, "
                                f"want canonical {want}")
        if "offsets" not in cap:
            problems.append("manifest capture: missing key 'offsets'")
        elif not isinstance(cap["offsets"], dict):
            problems.append(f"manifest capture.offsets is not an object: "
                            f"{type(cap['offsets']).__name__}")
        else:
            offsets = cap["offsets"]
            _exact_keys(offsets, _OFFSET_NAMES, "manifest capture.offsets", problems)
            for name in _OFFSET_NAMES:
                if not _is_int(offsets.get(name)) or offsets[name] < 0:
                    problems.append(f"manifest capture.offsets.{name} is not a non-negative integer")
            if (all(_is_int(offsets.get(name)) for name in _OFFSET_NAMES)
                    and sizes is not None
                    and all(_is_int(sizes.get(name)) and sizes.get(name) >= 0 for name in _SECTION_NAMES)):
                off = HEADER_BYTES
                for name in ("slots", "routes", "actq", "acts"):
                    if offsets.get(name) != off:
                        problems.append(
                            f"manifest capture.offsets.{name} {offsets.get(name)!r}, "
                            f"want cumulative {off}")
                    off += sizes[name]
                if offsets.get("end") != off:
                    problems.append(f"manifest capture.offsets.end {offsets.get('end')!r}, "
                                    f"want cumulative {off}")
        for name in ("content_sha256", "fixture_id"):
            value = cap.get(name)
            if not _is_hex64(value):
                problems.append(f"manifest capture.{name} {value!r} is not 64 lowercase hex")
            elif c is not None:
                want = capture_digest(c) if name == "content_sha256" else fixture_id(c)
                if value != want:
                    problems.append(f"manifest capture.{name} does not match the capture's {name}")
        if prov is not None and _is_int(prov.get("capture_source_version")):
            srcv = prov["capture_source_version"]
            if c is not None and srcv != c.version:
                problems.append(
                    f"manifest provenance.capture_source_version {srcv!r} != capture version {c.version!r}")
            elif _is_int(cap.get("version")) and srcv != cap.get("version"):
                problems.append(
                    f"manifest provenance.capture_source_version {srcv!r} "
                    f"!= manifest capture.version {cap.get('version')!r}")
    pat = _section(m, "route_pattern", problems)
    if pat is not None:
        _exact_keys(pat, _PATTERN_KEYS, "manifest route_pattern", problems)
        per = pat.get("per_expert")
        if not isinstance(per, list) or not all(_is_int(x) for x in per):
            problems.append(f"manifest route_pattern.per_expert {per!r} is not a list of integers")
        elif cap is not None and _is_int(cap.get("experts")) and len(per) != cap.get("experts"):
            problems.append(f"manifest route_pattern.per_expert has {len(per)} entries, "
                            f"want {cap.get('experts')}")
        for name in ("experts_routed", "max_run", "tokens_routed", "tokens_unrouted"):
            if not _is_int(pat.get(name)):
                problems.append(f"manifest route_pattern.{name} {pat.get(name)!r} is not an integer")
        if not isinstance(pat.get("zero_routes"), bool):
            problems.append(f"manifest route_pattern.zero_routes {pat.get('zero_routes')!r} "
                            "is not a boolean")
        if (isinstance(per, list) and all(_is_int(x) and x >= 0 for x in per)
                and cap is not None and not _geometry_problems(cap)
                and all(_is_int(pat.get(k)) for k in
                        ("experts_routed", "max_run", "tokens_routed", "tokens_unrouted"))):
            expected_pattern = {"experts_routed": sum(n > 0 for n in per),
                                "max_run": max(per, default=0),
                                "zero_routes": cap["route_count"] == 0}
            for name, want in expected_pattern.items():
                if pat.get(name) != want:
                    problems.append(f"manifest route_pattern.{name} inconsistent with counts")
            if sum(per) != cap["route_count"]:
                problems.append("manifest route_pattern.per_expert sum != route_count")
            routed = pat["tokens_routed"]
            if (not 0 <= routed <= min(cap["rows"], cap["route_count"])
                    or cap["route_count"] > routed * cap["top_k"]
                    or pat["tokens_unrouted"] != cap["rows"] - routed):
                problems.append("manifest route_pattern token counts inconsistent with geometry")
        elif isinstance(per, list) and any(_is_int(x) and x < 0 for x in per):
            problems.append("manifest route_pattern.per_expert contains negative counts")
        if c is not None and pat != route_pattern(c):
            problems.append("manifest route_pattern does not match the capture's routes")
    planes = _section(m, "planes", problems)
    if planes is not None:
        _exact_keys(planes, ("activation",), "manifest planes", problems)
        act = planes.get("activation")
        if not isinstance(act, dict):
            problems.append(f"manifest planes.activation is not an object: {type(act).__name__}")
        else:
            _exact_keys(act, _ACTIVATION_KEYS, "manifest planes.activation", problems)
            for name in _ACTIVATION_KEYS:
                if act.get(name) != PLANES_ACTIVATION[name]:
                    problems.append(
                        f"manifest planes.activation.{name} {act.get(name)!r}, "
                        f"want {PLANES_ACTIVATION[name]!r}")
    return problems


def load_metadata(path) -> dict:
    """The CLI metadata input: a JSON object whose keys are a subset of
    METADATA_FIELDS (the rest default to null) and whose values are strings
    (portable identifiers or 64 lowercase hex digests) or null. Raises
    ManifestError with the named refusal; the value checks repeat in
    build_manifest, which is the single pre-serialization gate."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise ManifestError(f"metadata: {e.__class__.__name__} while reading the file")
    if not isinstance(data, dict):
        raise ManifestError(f"metadata is not an object: {type(data).__name__}")
    for key in data:
        if key not in METADATA_FIELDS:
            raise ManifestError(f"metadata: unexpected key {key!r}")
    meta = {name: None for name in METADATA_FIELDS}
    meta.update(data)
    return meta


def _sha256_file(path) -> str:
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main(argv=None) -> int:
    """The CLI. `decode` is the fixture export boundary: it validates the
    capture semantically and checks the source digest against the decoded
    content before building the manifest, so an invalid capture never emits one.
    `check` is the raw-byte diagnostic (problems on stdout, exit 1 when any);
    `digest` prints the content digests. Exit codes: 0 ok; 1 semantic capture
    refusal; 2 structural refusal; 3 metadata input refusal."""
    ap = argparse.ArgumentParser(description="Card-free v3 request-capture decoder, typed fixture manifest and checks (harness ladder H04)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("decode")
    p.add_argument("capture")
    p.add_argument(
        "--metadata", metavar="PATH", default=None,
        help="frozen model/rank/issue metadata as a JSON object with keys "
             + ", ".join(METADATA_FIELDS)
             + " (strings or null); without it the manifest is emitted with "
               "status incomplete and the missing fields named")
    for name in ("check", "digest"):
        q = sub.add_parser(name)
        q.add_argument("capture")
    args = ap.parse_args(argv)
    try:
        c = decode_capture(args.capture)
    except (CaptureError, OSError) as e:
        print(f"refused: {e.__class__.__name__}" if isinstance(e, OSError)
              else f"refused: {e}", file=sys.stderr)
        return 2
    if args.cmd == "check":
        problems = validate_capture(c)
        for p in problems:
            print(p)
        return 1 if problems else 0
    problems = validate_capture(c)
    if problems:
        for p in problems:
            print(p, file=sys.stderr)
        print(f"refused: capture has {len(problems)} semantic problem(s)", file=sys.stderr)
        return 1
    if args.cmd == "decode":
        try:
            file_sha256 = _sha256_file(args.capture)
        except OSError as e:
            print(f"refused: {e.__class__.__name__} reading capture source", file=sys.stderr)
            return 2
        if capture_digest(c) != file_sha256:
            print("refused: capture source digest does not match the decoded content",
                  file=sys.stderr)
            return 1
        meta = {}
        if args.metadata is not None:
            try:
                meta = load_metadata(args.metadata)
            except ManifestError as e:
                print(f"refused: {e}", file=sys.stderr)
                return 3
        try:
            m = build_manifest(c, file_sha256, **meta)
        except ManifestError as e:
            print(f"refused: {e}", file=sys.stderr)
            return 3
        print(json.dumps(m, indent=2, sort_keys=True))
        return 0
    print(f"content_sha256 {capture_digest(c)}")
    print(f"fixture_id     {fixture_id(c)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
