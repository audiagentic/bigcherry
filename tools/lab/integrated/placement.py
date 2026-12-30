"""Turn a single full-router Qwen4 histogram into immutable per-layer owner labels."""
from pathlib import Path
import struct

LAYERS = 40
EXPERTS = 256
STRIDE = 256


def read_counts(path):
    raw = Path(path).read_bytes()
    if len(raw) != 128 * STRIDE * 4:
        raise ValueError("expected one 128x256 uint32 route histogram")
    rows = list(struct.iter_unpack("<256I", raw))
    if any(any(row) for row in rows[LAYERS:]):
        raise ValueError("unexpected extra routed layers")
    totals = {sum(row) for row in rows[:LAYERS]}
    if len(totals) != 1 or not min(totals):
        raise ValueError("partial or empty layer coverage")
    if any(not sum(row[:128]) or not sum(row[128:]) for row in rows[:LAYERS]):
        raise ValueError("missing half of the expert range")
    return rows[:LAYERS]


def partition(row, capacities, speed):
    """Greedily minimize latest finish under fixed per-rank slot limits."""
    if len(row) != EXPERTS or any(type(v) is not int or v < 0 for v in row):
        raise ValueError("invalid counts")
    if not 1 <= len(capacities) <= 3 or sum(capacities) != EXPERTS or any(
        type(c) is not int or c < 8 or c % 2 for c in capacities
    ):
        raise ValueError("invalid whole-expert split")
    if len(speed) != len(capacities) or any(type(v) is not int or v <= 0 for v in speed):
        raise ValueError("invalid relative throughput")
    slots = [[] for _ in capacities]
    loads = [0] * len(slots)
    for expert in sorted(range(EXPERTS), key=lambda i: -row[i]):
        rank = min(
            (i for i, cap in enumerate(capacities) if len(slots[i]) < cap),
            key=lambda i: ((loads[i] + row[expert]) / speed[i], len(slots[i]), i),
        )
        slots[rank].append(expert)
        loads[rank] += row[expert]
    # Preserve checkpoint order within each rank for stable local tie-breaking.
    return [e for group in slots for e in sorted(group)]


def plan(capacities, speed, histogram=None):
    rows = read_counts(histogram) if histogram else [[0] * EXPERTS] * LAYERS
    orders = [partition(row, capacities, speed) for row in rows]
    if not histogram:
        orders = [list(range(EXPERTS)) for _ in rows]
    return orders
