"""Fail-closed validation of matched rad-convert --sources plans."""
import argparse
import hashlib
import json
import re
from pathlib import Path

EXPERT = re.compile(r"blk\.(\d+)\.ffn_(gate_up|down)_exps\.(\d+)\.weight")
ENC = "i8*bf16[1x128]/fwht128"
SHAPE = {"gate_up": (1024,2048), "down": (2048,512)}

def validate(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    names = {r["name"]: r for r in rows}
    if len(rows) != 22149 or len(names) != len(rows):
        raise ValueError("logical weight count or uniqueness")
    seen = set()
    for name, row in names.items():
        m = EXPERT.fullmatch(name)
        if not m:
            continue
        layer, projection, expert = int(m[1]), m[2], int(m[3])
        if not (0 <= layer <= 40 and 0 <= expert < 256):
            raise ValueError(f"out of bounds: {name}")
        if row["encoding"] != ENC:
            raise ValueError(f"unexpected encoding: {name}: {row['encoding']}")
        if (row["rows"], row["cols"]) != SHAPE[projection]:
            raise ValueError(f"wrong shape: {name}")
        seen.add((layer,projection,expert))
    expected = {(l,p,e) for l in range(41) for p in SHAPE for e in range(256)}
    if seen != expected:
        raise ValueError("missing or duplicate routed expert projections")
    return names

def compare(bf16, i8, receipt):
    a,b = validate(bf16),validate(i8)
    if a != b:
        raise ValueError("logical weight plans differ between KV types")
    result = dict(status="declaration_only_not_inference", logical_weights=len(a),
                  routed_projections=20992, routed_encoding=ENC,
                  bf16_sha256=hashlib.sha256(bf16.read_bytes()).hexdigest(),
                  i8_sha256=hashlib.sha256(i8.read_bytes()).hexdigest())
    receipt.write_text(json.dumps(result,indent=2)+"\n")
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("bf16",type=Path)
    p.add_argument("i8",type=Path)
    p.add_argument("receipt",type=Path)
    a=p.parse_args()
    print(json.dumps(compare(a.bf16,a.i8,a.receipt),indent=2))

if __name__=="__main__":
    main()
