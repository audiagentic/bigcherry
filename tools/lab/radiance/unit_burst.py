"""Validate the optional burst/coverage/DMA transcript (no HIP calls)."""
from __future__ import annotations

import math

COVERAGE_ORDER = (
    "rmsnorm_bf16",
    "gdn_chunk_scan_k128_v128_c64_bf16",
    "kv_store_streamed_i8",
    "gdn_recurrent_update_k128_v128_bf16_fp32state",
    "sample_argmax_f32",
)


def parse_burst_metadata(output: str, row: str, *,
                         burst: bool, duty: float | None,
                         period_ms: float | None, coverage: bool,
                         dma_mib: int | None, checks: int | None) -> tuple[dict, list[str]]:
    records = {}
    errors = []
    fixture_bases = {}
    fixture_failures = []
    for line in output.splitlines():
        parts = line.split()
        if parts and parts[0] == "HAMMERCOVERAGEBASE":
            if (len(parts) != 4 or parts[1] != row or
                    parts[2] not in COVERAGE_ORDER or
                    len(parts[3]) != 16 or
                    any(c not in "0123456789abcdef" for c in parts[3]) or
                    parts[2] in fixture_bases):
                errors.append("invalid/duplicate coverage baseline")
            else:
                fixture_bases[parts[2]] = parts[3]
            continue
        if parts and parts[0] == "HAMMERCOVERAGEFAIL":
            if len(parts) != 6 or parts[1] != row or parts[2] not in COVERAGE_ORDER:
                errors.append("invalid coverage mismatch row")
            else:
                try:
                    stamp = float(parts[3])
                    if not math.isfinite(stamp) or stamp < 0:
                        raise ValueError("invalid timestamp")
                    fixture_failures.append((parts[2], stamp))
                except ValueError:
                    errors.append("invalid coverage mismatch time")
            continue
        if not parts or parts[0] not in {
                "HAMMERBURST", "HAMMERBURSTEND", "HAMMERCOVERAGE", "HAMMERDMA"}:
            continue
        kind = parts[0]
        if kind in records:
            errors.append(f"duplicate {kind}")
            continue
        records[kind] = parts
        if len(parts) < 3 or parts[1] != row:
            errors.append(f"invalid {kind} row")
    if not burst:
        if records or fixture_bases or fixture_failures:
            errors.append("unrequested burst metadata")
        return {}, errors
    for kind in ("HAMMERBURST", "HAMMERBURSTEND"):
        if kind not in records:
            errors.append(f"missing {kind}")
    info = {}
    try:
        parts = records["HAMMERBURST"]
        if len(parts) != 4:
            raise ValueError("field count")
        actual_duty, actual_period = map(float, parts[2:])
        if (not math.isfinite(actual_duty) or not math.isfinite(actual_period) or
                not math.isclose(actual_duty, duty, rel_tol=1e-8) or
                not math.isclose(actual_period, period_ms, rel_tol=1e-8)):
            raise ValueError("rhythm does not match caller")
        info["duty"] = actual_duty
        info["period_ms"] = actual_period
    except (KeyError, ValueError, TypeError) as exc:
        errors.append(f"invalid burst rhythm: {exc}")
    try:
        parts = records["HAMMERBURSTEND"]
        if len(parts) != 4:
            raise ValueError("field count")
        overruns, completed = map(int, parts[2:])
        if overruns < 0 or completed < 0 or overruns > completed or completed != checks:
            raise ValueError("check/overrun count")
        info["overruns"] = overruns
        if overruns:
            errors.append(f"{overruns} bursts exceeded requested period; pacing not achieved")
    except (KeyError, ValueError, TypeError) as exc:
        errors.append(f"invalid burst completion: {exc}")
    if coverage:
        if records.get("HAMMERCOVERAGE") != ["HAMMERCOVERAGE", row, *COVERAGE_ORDER]:
            errors.append("missing/wrong coverage rows or order")
        else:
            info["coverage"] = list(COVERAGE_ORDER)
        if set(fixture_bases) != set(COVERAGE_ORDER):
            errors.append("missing coverage baseline hashes")
        else:
            info["fixture_baselines"] = fixture_bases
        if fixture_failures:
            info["first_fixture_mismatch_seconds"] = min(t for _, t in fixture_failures)
            info["fixture_failures"] = [{"row": n, "elapsed_seconds": t}
                                        for n,t in fixture_failures]
            errors.append("coverage fixture output changed")
    elif "HAMMERCOVERAGE" in records or fixture_bases or fixture_failures:
        errors.append("unrequested coverage")
    if dma_mib is not None:
        if records.get("HAMMERDMA") != ["HAMMERDMA", row, str(dma_mib * 1024 * 1024)]:
            errors.append("missing/wrong DMA byte count")
        else:
            info["dma_mib_each_direction"] = dma_mib
    elif "HAMMERDMA" in records:
        errors.append("unrequested DMA")
    return info, errors
