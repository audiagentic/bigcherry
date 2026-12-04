#!/usr/bin/env python3
"""Turn a recorded native route histogram into a hot-first placement file (RHP08).

The raw native-endian uint32[128][experts] snapshot must already have been
authenticated by the serving owner for the intended model/session. This
offline lab tool does not authenticate a launch or permit live owner moves.
"""
import argparse
import array
import hashlib
import json
from pathlib import Path
import sys

LAYERS, EXPERTS = 128, 512

def invert(data, experts=EXPERTS, active_layers=None):
    if experts <= 0 or active_layers is not None and not 1 <= active_layers <= LAYERS:
        raise ValueError("invalid model geometry")
    if len(data) != LAYERS*experts*4:
        raise ValueError(f"histogram holds {len(data)} bytes, want {LAYERS*experts*4}")
    counts = array.array("I")
    if counts.itemsize != 4:
        raise ValueError("native unsigned integer is not uint32")
    counts.frombytes(data)
    totals = [sum(counts[l*experts:(l+1)*experts]) for l in range(LAYERS)]
    if not any(totals):
        raise ValueError("all zeros (no routes recorded)")
    if active_layers is not None:
        if not all(totals[:active_layers]):
            raise ValueError("missing active-layer routes (including draft layer if required)")
        if any(totals[active_layers:]):
            raise ValueError("nonzero inactive padding: wrong geometry or recording")
    maximum = max(counts)
    output = array.array("I",(maximum-v for v in counts)).tobytes()
    return output,dict(experts=experts,physical_layers=LAYERS,required_active_layers=active_layers,
                       layer_totals=totals,route_count=sum(totals),maximum=maximum,
                       source_sha256=hashlib.sha256(data).hexdigest(),
                       output_sha256=hashlib.sha256(output).hexdigest(),
                       status="offline_transform_only_not_launch_attestation")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("histogram",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--experts",type=int,default=EXPERTS)
    p.add_argument("--active-layers",type=int,help="require all active layers nonzero and padding zero")
    p.add_argument("--receipt",type=Path)
    a=p.parse_args()
    try:
        if a.histogram.resolve()==a.out.resolve() or (a.receipt and a.receipt.resolve() in (a.histogram.resolve(),a.out.resolve())):
            raise ValueError("input, output and receipt must be distinct")
        output,receipt=invert(a.histogram.read_bytes(),a.experts,a.active_layers)
        a.out.write_bytes(output)
        if a.receipt:
            a.receipt.write_text(json.dumps(receipt,indent=2)+"\n")
        print(f"heat-invert: {receipt['route_count']} routes, max {receipt['maximum']}, wrote {a.out}")
    except (OSError,ValueError) as exc:
        print(f"heat-invert: {exc}",file=sys.stderr)
        return 1
    return 0

if __name__=="__main__":
    sys.exit(main())
