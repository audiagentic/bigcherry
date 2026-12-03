"""H11: shared power telemetry adapter for kbench energy evidence.

Pure conversion of timestamped sensor samples into energy receipts: no hardware
access, no clock, no sampler here. The caller owns the lease and collects with
the existing read-only readers — ``bigcherry.hardware.ai_probe.telemetry_sample``
rows (``power1_average`` in ``uW`` carrying a ``time_ns`` from
one ``time.monotonic_ns()`` epoch; that reader currently exposes no energy
counter), the
``power_probe.read_int`` observations that
``lab.radiance.unit_stress.read_telemetry`` feeds — and hands this module the
``(time_ns, value)`` pairs, ``value`` None where a read failed. Settings and
identity state (what the card runs, power cap readback) stay with
``bigcherry.hardware.gpu_power.read_state`` and the stress collectors; this
module only turns sample series into energy.

Counter deltas require caller-validated continuity (no reset and less than
one modulus per adjacent read). A modulus alone cannot distinguish resets from
wraps. Off-edge deltas are interpolated and labelled estimated. Power gaps use
twice the covering-chain median cadence (one missed poll permitted); a single
interval cannot establish cadence and requires surrounding trace observations.
All timestamps must use the boundary clock. Use align_clock for a separately
sampled clock with two synchronization anchors; unobserved nonlinear drift
cannot be inferred from timestamped sensor values alone.

Units are the sensor's own; ``WATT_UNITS``/``JOULE_UNITS`` list the accepted
spellings and ``to_watts``/``to_joules`` are the plain conversion helpers.
"""

from __future__ import annotations

#: accepted power unit spellings (the unit strings the existing readers report) -> factor to watts
WATT_UNITS = {"watts": 1.0, "W": 1.0, "milliwatts": 1e-3, "mW": 1e-3,
              "microwatts": 1e-6, "uW": 1e-6}
#: accepted energy unit spellings -> factor to joules
JOULE_UNITS = {"joules": 1.0, "J": 1.0, "millijoules": 1e-3, "mJ": 1e-3,
               "microjoules": 1e-6, "uJ": 1e-6}

Sample = tuple[int, int | None]
_SAMPLES = "trapezoid_power"
_COUNTER = "energy_counter"


def to_watts(value, unit) -> float:
    """Convert one power reading into watts; an unknown unit raises ValueError."""
    try:
        factor = WATT_UNITS[unit]
    except (KeyError, TypeError):
        raise ValueError(f"unknown power unit: {unit!r}") from None
    return value * factor


def to_joules(value, unit) -> float:
    """Convert one energy reading into joules; an unknown unit raises ValueError."""
    try:
        factor = JOULE_UNITS[unit]
    except (KeyError, TypeError):
        raise ValueError(f"unknown energy unit: {unit!r}") from None
    return value * factor


def samples_from_rows(rows, field: str = "power1_average") -> list[tuple[int, int | None]]:
    """The ``(time_ns, value)`` pairs of ``telemetry_sample`` rows for one field."""
    readings = [row[field] for row in rows]
    if not readings:
        return []
    unit = readings[0]["unit"]
    if any(r["unit"] != unit for r in readings):
        raise ValueError("mixed sensor units")
    return [(r["time_ns"], r["value"] if r["status"] == "supported" else None)
            for r in readings]


def _unavailable(method, start_ns, end_ns, reason, **extra) -> dict:
    receipt = {"status": "unavailable", "method": method, "joules": None,
               "start_ns": start_ns, "end_ns": end_ns, "reason": reason}
    receipt.update(extra)
    return receipt


def _median(values) -> int:
    """Lower median: an even split uses the observed shorter cadence so
    a long gap cannot relax its own acceptance threshold."""
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else ordered[middle - 1]


def _last_at_most(samples, t_ns: int) -> int | None:
    for index in range(len(samples) - 1, -1, -1):
        if samples[index][0] <= t_ns:
            return index
    return None


def _first_at_least(samples, t_ns: int) -> int | None:
    for index, (t, _) in enumerate(samples):
        if t >= t_ns:
            return index
    return None


def _validate(samples, start_ns, end_ns, unit, table, method) -> dict | None:
    """The checks every method shares; an unavailable receipt, or None when clean."""
    if type(start_ns) is not int or type(end_ns) is not int or start_ns >= end_ns:
        return _unavailable(method, start_ns, end_ns, "degenerate_window")
    if not isinstance(unit, str) or unit not in table:
        return _unavailable(method, start_ns, end_ns, "invalid_unit", unit=unit)
    if not isinstance(samples, (list, tuple)) or len(samples) < 2:
        return _unavailable(method, start_ns, end_ns, "empty_trace")
    for index, sample in enumerate(samples):
        if not isinstance(sample, (list, tuple)) or len(sample) != 2:
            return _unavailable(method, start_ns, end_ns, "malformed_sample", index=index)
        t, value = sample
        if type(t) is not int or (value is not None and type(value) is not int):
            return _unavailable(method, start_ns, end_ns, "malformed_sample", index=index)
    for index, ((ta, _), (tb, _)) in enumerate(zip(samples, samples[1:])):
        if tb <= ta:
            return _unavailable(method, start_ns, end_ns, "non_monotone_timestamps", index=index + 1)
    return None


def power_energy(samples, start_ns: int, end_ns: int, *, unit: str = "microwatts") -> dict:
    """Trapezoid-integrate board power over [start_ns, end_ns] with linear
    interpolation at the window edges, only with full window coverage.

    ``samples``: ``(time_ns, value-or-None)`` pairs from one monotonic epoch,
    ``value`` in ``unit``. Returns an ``estimated`` receipt (``joules``, the
    derived ``cadence_ns``, the worst gap) or an ``unavailable`` receipt with a
    stable reason: a missing reading in the covering chain, a gap wider than
    twice the chain's own median interval (a stalled/drifted sampler), a
    non-advancing timestamp, or a window the samples do not bracket."""
    bad = _validate(samples, start_ns, end_ns, unit, WATT_UNITS, _SAMPLES)
    if bad is not None:
        return bad
    s0 = _last_at_most(samples, start_ns)
    e0 = _first_at_least(samples, end_ns)
    if s0 is None:
        return _unavailable(_SAMPLES, start_ns, end_ns, "window_start_uncovered")
    if e0 is None:
        return _unavailable(_SAMPLES, start_ns, end_ns, "window_end_uncovered")
    chain = samples[s0:e0 + 1]
    for index, (_, value) in enumerate(chain):
        if value is None:
            return _unavailable(_SAMPLES, start_ns, end_ns, "missing_sample", index=s0 + index)
        if value < 0:
            return _unavailable(_SAMPLES, start_ns, end_ns, "negative_value", value=value)
    intervals = [b[0] - a[0] for a, b in zip(chain, chain[1:])]
    reference = intervals if len(intervals) > 1 else [
        b[0] - a[0] for a, b in zip(samples, samples[1:])
        if b[0] <= chain[0][0] or a[0] >= chain[-1][0]]
    if not reference:
        return _unavailable(_SAMPLES, start_ns, end_ns, "cadence_unavailable")
    cadence = _median(reference)
    for gap in intervals:
        if gap > 2 * cadence:
            return _unavailable(_SAMPLES, start_ns, end_ns, "gap_exceeds_cadence",
                                gap_ns=gap, cadence_ns=cadence)
    area = 0.0
    for (t0, v0), (t1, v1) in zip(chain, chain[1:]):
        left, right = max(t0, start_ns), min(t1, end_ns)
        if left >= right:
            continue
        p_left = v0 + (v1 - v0) * (left - t0) / (t1 - t0)
        p_right = v0 + (v1 - v0) * (right - t0) / (t1 - t0)
        area += (p_left + p_right) * (right - left) / 2
    return {"status": "estimated", "method": _SAMPLES, "joules": area * WATT_UNITS[unit] * 1e-9,
            "start_ns": start_ns, "end_ns": end_ns, "unit": unit, "samples": len(chain),
            "cadence_ns": cadence, "max_gap_ns": max(intervals)}


def counter_energy(samples, start_ns: int, end_ns: int, *, unit: str = "microjoules",
                   max_range: int | None = None, continuity_validated: bool = False) -> dict:
    """Sum adjacent validated counter increments, interpolating clipped edges.

    Caller must independently establish no reset and < one modulus per read
    interval. Missing reads invalidate that guarantee. Exact boundaries are
    measured; interpolation assumes constant interval power and is estimated.
    """
    bad = _validate(samples, start_ns, end_ns, unit, JOULE_UNITS, _COUNTER)
    if bad is not None:
        return bad
    if max_range is not None and (type(max_range) is not int or max_range <= 0):
        return _unavailable(_COUNTER, start_ns, end_ns, "invalid_max_range")
    if all(v is None for _, v in samples):
        return _unavailable(_COUNTER, start_ns, end_ns, "no_counter_reads")
    s0 = _last_at_most(samples, start_ns)
    e0 = _first_at_least(samples, end_ns)
    if s0 is None:
        return _unavailable(_COUNTER, start_ns, end_ns, "window_start_uncovered")
    if e0 is None:
        return _unavailable(_COUNTER, start_ns, end_ns, "window_end_uncovered")
    chain = samples[s0:e0 + 1]
    for _, value in chain:
        if value is None:
            return _unavailable(_COUNTER, start_ns, end_ns, "missing_sample")
        if value < 0 or (max_range is not None and value >= max_range):
            return _unavailable(_COUNTER, start_ns, end_ns, "counter_out_of_range", value=value)
    wraps = sum(vb < va for (_, va), (_, vb) in zip(chain, chain[1:]))
    if wraps and max_range is None:
        return _unavailable(_COUNTER, start_ns, end_ns, "counter_decrease_without_range", wraps=wraps)
    if continuity_validated is not True:
        return _unavailable(_COUNTER, start_ns, end_ns, "counter_continuity_unverified")
    delta = 0
    for (ta, va), (tb, vb) in zip(chain, chain[1:]):
        increment = vb - va
        if increment < 0:
            increment += max_range
        delta += increment * (min(tb, end_ns) - max(ta, start_ns)) / (tb - ta)
    interpolated = chain[0][0] != start_ns or chain[-1][0] != end_ns
    return {"status": "estimated" if interpolated else "measured", "method": _COUNTER,
            "joules": delta * JOULE_UNITS[unit], "start_ns": start_ns, "end_ns": end_ns,
            "unit": unit, "max_range": max_range, "wraps": wraps,
            "samples": len(chain), "continuity_validated": True,
            "interpolated": interpolated}


def energy_receipt(start_ns: int, end_ns: int, *, power=None, counter=None,
                   power_unit: str = "microwatts", counter_unit: str = "microjoules",
                   counter_max_range: int | None = None,
                   counter_continuity_validated: bool = False) -> dict:
    """One window, whatever the card exposed: prefer the energy counter delta,
    then the power trapezoid, else unavailable with each source's own reason.
    ``power`` and ``counter`` are the sample lists (either may be omitted)."""
    sources = []
    if counter is not None:
        sources.append(counter_energy(counter, start_ns, end_ns,
                                      unit=counter_unit, max_range=counter_max_range,
                                      continuity_validated=counter_continuity_validated))
    if power is not None:
        sources.append(power_energy(power, start_ns, end_ns, unit=power_unit))
    if not sources:
        return _unavailable(None, start_ns, end_ns, "no_samples")
    for source in sources:
        if source["status"] != "unavailable":
            return source
    return _unavailable(None, start_ns, end_ns, "all_sources_unavailable", sources=sources)


def align_clock(samples, anchors):
    """Map a sensor clock to boundary monotonic ns using two paired anchors.

    anchors are (sensor_ns, boundary_ns); linear rate drift and offset are
    corrected with integer arithmetic. Anchors must cover the observations.
    Nonlinear drift/anchor uncertainty require separate acquisition evidence.
    """
    if not isinstance(anchors, (list, tuple)) or len(anchors) != 2:
        raise ValueError("two clock anchors required")
    if any(not isinstance(a, (list, tuple)) or len(a) != 2 or
           any(type(v) is not int for v in a) for a in anchors):
        raise ValueError("invalid clock anchors")
    (s0, b0), (s1, b1) = anchors
    if s1 <= s0 or b1 <= b0:
        raise ValueError("non-advancing clock anchors")
    if any(type(t) is not int or not s0 <= t <= s1 for t, _ in samples):
        raise ValueError("clock anchors must cover samples")
    return [(b0 + (t - s0) * (b1 - b0) // (s1 - s0), v) for t, v in samples]


def telemetry_energy(rows, start_ns, end_ns, *, clock_anchors=None, **counter_options):
    """Adapt existing unit_stress.read_telemetry records, without new sampling.

    Controls/identity and power_state come from the existing approved readers.
    Mixed identities or changed settings refuse the window. Sensor statuses
    and units are authoritative; an unavailable read is never a numeric zero.
    """
    if not rows:
        return _unavailable(None, start_ns, end_ns, "no_samples")
    try:
        identity = rows[0]["device_identity"]
        controls = rows[0]["controls"]
        power_state = rows[0].get("power_state")
        if not identity or not controls:
            raise ValueError("missing context")
        if any(r["device_identity"] != identity or r["controls"] != controls or
               r.get("power_state") != power_state for r in rows):
            return _unavailable(None, start_ns, end_ns, "telemetry_context_changed")
        sources = {}
        units = {}
        for field, name, table in (("power1_average", "power", WATT_UNITS),
                                   ("energy1_input", "counter", JOULE_UNITS)):
            readings = [r["sensors"].get(field) for r in rows]
            if all(r is None for r in readings):
                continue
            if any(r is None for r in readings):
                raise ValueError("missing sensor timestamp")
            unit = readings[0]["unit"]
            if not isinstance(unit, str) or unit not in table or any(r["unit"] != unit for r in readings):
                raise ValueError("mixed or invalid units")
            values = [(r["time_ns"], r["value"] if r["status"] == "supported" else None)
                      for r in readings]
            sources[name] = align_clock(values, clock_anchors) if clock_anchors is not None else values
            units[name + "_unit"] = unit
        receipt = energy_receipt(start_ns, end_ns, **sources, **units, **counter_options)
        receipt["clock_alignment"] = "paired_anchors" if clock_anchors is not None else "shared_monotonic"
        return receipt
    except (KeyError, TypeError, ValueError):
        return _unavailable(None, start_ns, end_ns, "malformed_telemetry")


def record_energy(evidence_run, raw_path, rows, start_ns, end_ns, *, completed_calls,
                  scope, **options):
    """Feed H10 EvidenceRun's raw artifact and progress APIs with H11 evidence.

    raw_path is the existing collector's JSONL, not a newly sampled trace.
    A gross board J/op requires an explicit scope and completed-call count.
    Idle subtraction is omitted unless a separately matched idle run exists.
    """
    if type(completed_calls) is not int or completed_calls <= 0:
        raise ValueError("positive completed_calls required")
    if not isinstance(scope, str) or not scope:
        raise ValueError("explicit board measurement scope required")
    receipt = telemetry_energy(rows, start_ns, end_ns, **options)
    receipt.update(completed_calls=completed_calls, scope=scope,
                   gross_j_per_op=None if receipt["joules"] is None else receipt["joules"] / completed_calls)
    raw_name = evidence_run.add_raw(raw_path)
    evidence_run.add_progress({"energy": receipt, "raw": raw_name})
    return receipt
