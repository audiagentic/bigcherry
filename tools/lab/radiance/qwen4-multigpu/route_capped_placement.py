#!/usr/bin/env python3
"""Lab-only route-capped expert placement for native prequeued IQ8R.

Keep the reference seed's per-layer cardinalities. Enumerate hot prefixes
of both TP ranks and fill the remaining quota with cold experts. Minimize
the heavier remaining rank's expected route load under a per-layer
remote-route fraction cap. Marginal heat is a proxy, not a latency proof.
"""
from __future__ import annotations

import argparse
import json
import struct
from fractions import Fraction
from pathlib import Path

from layer_placement import read_heat, write_keys


def choose(counts, split, quota, cap):
    if not (0 < split < len(counts) and 0 <= quota <= len(counts)
            and 0 <= cap <= 1 and all(c >= 0 for c in counts)):
        raise ValueError("invalid placement geometry")
    total = sum(counts)
    ranks = [sorted(range(lo, hi), key=lambda e: (-counts[e], e))
             for lo, hi in ((0, split), (split, len(counts)))]
    cold = sorted(range(len(counts)), key=lambda e: (counts[e], e))
    rank_totals = [sum(counts[:split]), sum(counts[split:])]
    best = None
    for i in range(min(quota, split) + 1):
        for j in range(min(quota - i, len(counts) - split) + 1):
            ids = set(ranks[0][:i] + ranks[1][:j])
            removed = [sum(counts[e] for e in ids if e < split),
                       sum(counts[e] for e in ids if e >= split)]
            if sum(removed) > cap * total:
                continue
            for e in cold:
                if len(ids) == quota:
                    break
                if e not in ids:
                    ids.add(e)
                    removed[int(e >= split)] += counts[e]
            if sum(removed) > cap * total:
                continue
            key = (max(a-b for a,b in zip(rank_totals, removed)),
                   -sum(removed), tuple(sorted(ids)))
            if best is None or key < best:
                best = key
    if best is None:
        raise ValueError("route cap infeasible for the required expert count")
    return best[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--heat", nargs="+", type=Path, required=True)
    p.add_argument("--validation-heat", nargs="+", type=Path)
    p.add_argument("--reference-seed", type=Path, required=True)
    p.add_argument("--layers", type=int, required=True)
    p.add_argument("--experts", type=int, required=True)
    p.add_argument("--split", type=int, required=True)
    p.add_argument("--budget", type=int, required=True)
    p.add_argument("--route-cap", type=Fraction, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    heat = read_heat(a.heat, a.layers, a.experts)
    raw = struct.unpack(f"<{128*a.experts}I", a.reference_seed.read_bytes())
    ref = [[e for e in range(a.experts) if raw[l*a.experts+e] < a.budget]
           for l in range(a.layers)]
    if sum(map(len, ref)) != a.budget:
        raise ValueError("reference seed does not encode the required budget")
    chosen = [choose(h, a.split, len(old), a.route_cap) if old else ()
              for h, old in zip(heat, ref)]
    ids = [(l,e) for l, es in enumerate(chosen) for e in es]
    write_keys(a.out, ids, a.layers, a.experts)
    def report(h):
        return {str(l): {"experts": len(es), "share": sum(h[l][e] for e in es)/sum(h[l]),
                          "reference_share": sum(h[l][e] for e in ref[l])/sum(h[l])}
                for l, es in enumerate(chosen) if es}
    receipt = {"inputs": vars(a), "train": report(heat)}
    if a.validation_heat:
        receipt["validation"] = report(read_heat(a.validation_heat, a.layers, a.experts))
    print(json.dumps(receipt, default=str, indent=2))


if __name__ == "__main__":
    main()
