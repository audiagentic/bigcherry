#!/usr/bin/env python3
"""Lab-only layer-aware placement screen; never a serving latency predictor.

The two whole-expert ranks own disjoint contiguous global expert ranges.
Histogram inputs are model-global counts from each rank. Marginals cannot
reconstruct correlated top-k routes or distinguish prefill from decode.
Costs are in equivalent active experts, NOT microseconds. The parameters
are explicit so a later trace calibration can replace the proxy.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path


def read_heat(paths: list[Path], layers: int, experts: int) -> list[list[int]]:
    # The native mailbox histogram is padded to kMaxLayers (128).
    values = [struct.unpack(f"<{128 * experts}I", p.read_bytes()) for p in paths]
    if any(any(v[layers * experts:]) for v in values):
        raise ValueError("counts beyond model layer domain")
    return [[sum(v[l * experts + e] for v in values) for e in range(experts)]
            for l in range(layers)]


def loads(counts: list[int], rows: int, top_k: int) -> tuple[list[float], list[float]]:
    total = sum(counts)
    if total <= 0:
        raise ValueError("no route observations for a layer")
    p = [c / total for c in counts]
    return p, [-math.expm1(rows * top_k * math.log1p(-x)) if x < 1 else 1.0 for x in p]


def score(counts: list[int], owned: set[int], split: int, rows: int, top_k: int,
          helper_rate: float, remote_overhead: float, active_overhead: float) -> float:
    p, a = loads(counts, rows, top_k)
    local = [sum(x for e, x in enumerate(a) if e not in owned and (e >= split) == rank)
             for rank in (False, True)]
    if not owned:
        return max(local)
    remote_p = min(1.0, sum(p[e] for e in owned))
    touch = 1 - (1 - remote_p) ** (rows * top_k)
    helper = sum(a[e] for e in owned) / helper_rate + remote_overhead * touch
    return max(*local, helper) + active_overhead


def layer_options(counts: list[int], split: int, rows: int, top_k: int,
                  helper_rate: float, remote_overhead: float, active_overhead: float,
                  budget: int) -> list[tuple[float, tuple[int, ...]]]:
    p, a = loads(counts, rows, top_k)
    # Every count split is considered. Within a rank select descending activity.
    rank = [sorted(range(lo, hi), key=lambda e: (-a[e], e))
            for lo, hi in ((0, split), (split, len(counts)))]
    pref = []
    for ids in rank:
        pa, pp = [0.0], [0.0]
        for e in ids:
            pa.append(pa[-1] + a[e])
            pp.append(pp[-1] + p[e])
        pref.append((pa, pp))
    aa, pa = pref[0]
    ab, pb = pref[1]
    n = min(budget, len(counts))
    out = [(float("inf"), ()) for _ in range(n + 1)]
    for i in range(min(n, len(rank[0])) + 1):
        for j in range(min(n - i, len(rank[1])) + 1):
            k = i + j
            local = max(aa[-1] - aa[i], ab[-1] - ab[j])
            remote_p = min(1.0, pa[i] + pb[j])
            touch = 1 - (1 - remote_p) ** (rows * top_k)
            cost = local if not k else max(local, (aa[i] + ab[j]) / helper_rate
                                           + remote_overhead * touch) + active_overhead
            if cost < out[k][0]:
                out[k] = cost, tuple(rank[0][:i] + rank[1][:j])
    return out


def place(heat: list[list[int]], split: int, rows: int, top_k: int, budget: int,
          max_layers: int, helper_rate: float, remote_overhead: float,
          active_overhead: float) -> list[tuple[int, int]]:
    """Exact cardinality DP over candidate prefix placements, with a layer cap."""
    if not (0 < split < len(heat[0]) and 0 < max_layers <= len(heat)
            and 0 <= budget <= max_layers * len(heat[0])
            and rows > 0 and top_k > 0 and helper_rate > 0
            and remote_overhead >= 0 and active_overhead >= 0):
        raise ValueError("invalid placement geometry or costs")
    # State: (experts allocated, active layers) -> (total proxy cost, counts by layer).
    dp: dict[tuple[int, int], tuple[float, tuple[int, ...]]] = {(0, 0): (0.0, ())}
    options = []
    for counts in heat:
        opts = layer_options(counts, split, rows, top_k, helper_rate,
                             remote_overhead, active_overhead, budget)
        options.append(opts)
        new = {}
        for (used, active), (cost, chosen) in dp.items():
            limit = min(budget - used, len(opts) - 1) if active < max_layers else 0
            for k in range(limit + 1):
                key = used + k, active + (k > 0)
                value = cost + opts[k][0]
                if key not in new or value < new[key][0]:
                    new[key] = value, chosen + (k,)
        dp = new
    best = min((v for (used, _), v in dp.items() if used == budget), key=lambda v: v)
    return [(l, e) for l, k in enumerate(best[1]) for e in options[l][k][1]]


def evaluate(heat, ids, split, rows, top_k, helper_rate, remote_overhead, active_overhead):
    by_layer = [set() for _ in heat]
    for l, e in ids:
        by_layer[l].add(e)
    args = (split, rows, top_k, helper_rate, remote_overhead, active_overhead)
    before = sum(score(c, set(), *args) for c in heat)
    after = sum(score(c, own, *args) for c, own in zip(heat, by_layer))
    total = sum(map(sum, heat))
    return {"proxy_before": before, "proxy_after": after,
            "route_share": sum(heat[l][e] for l, e in ids) / total,
            "layers": {str(l): len(o) for l, o in enumerate(by_layer) if o}}


def write_keys(path: Path, ids, layers: int, experts: int):
    """Existing selector consumes ascending uint32 keys; no new wire or reader."""
    assert len(set(ids)) == len(ids)
    selected = set(ids)
    order = sorted(ids) + [(l, e) for l in range(layers) for e in range(experts)
                           if (l, e) not in selected]
    keys = [0xffffffff] * (128 * experts)
    for k, (l, e) in enumerate(order):
        keys[l * experts + e] = k
    with path.open("xb") as f:
        f.write(struct.pack(f"<{len(keys)}I", *keys))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--heat", type=Path, nargs="+", required=True)
    p.add_argument("--validation-heat", type=Path, nargs="+")
    p.add_argument("--layers", type=int, required=True)
    p.add_argument("--experts", type=int, required=True)
    p.add_argument("--split", type=int, required=True)
    p.add_argument("--rows", type=int, required=True)
    p.add_argument("--top-k", type=int, required=True)
    p.add_argument("--budget-experts", type=int, required=True)
    p.add_argument("--max-layers", type=int, required=True)
    p.add_argument("--helper-rate", type=float, required=True)
    p.add_argument("--remote-overhead", type=float, required=True)
    p.add_argument("--active-overhead", type=float, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    heat = read_heat(a.heat, a.layers, a.experts)
    args = (a.split, a.rows, a.top_k, a.helper_rate, a.remote_overhead, a.active_overhead)
    ids = place(heat, *args[:3], a.budget_experts, a.max_layers, *args[3:])
    write_keys(a.out, ids, a.layers, a.experts)
    receipt = {"inputs": vars(a), "training": evaluate(heat, ids, *args)}
    if a.validation_heat:
        other = read_heat(a.validation_heat, a.layers, a.experts)
        receipt["validation"] = evaluate(other, ids, *args)
    print(json.dumps(receipt, default=str, indent=2))


if __name__ == "__main__":
    main()
