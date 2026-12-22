"""Check explicit gfx1100 LDS waits in the pinned 128-row INT8 prefill symbol.

This is a conservative check of generated code, not a general AMDGPU verifier.
Follow both sides of direct branches. Flag paths on which an LDS store reaches
a workgroup barrier without an explicit LGKM drain.
"""

import argparse
import itertools
import re
import subprocess
from pathlib import Path

SYMBOL = "_ZN12_GLOBAL__N_123gemm_8a8_prefill_kernelILi0ELj128EEEvPKhPKfS2_PKtPtjjjjjj"


def audit(text):
    insns = {}
    for line in text.splitlines():
        match = re.fullmatch(
            r"\s*(\w+)(.*?)//\s*([\da-fA-F]+):\s*([\da-fA-F]{8}).*", line
        )
        if match:
            op, args, address, word = match.groups()
            pc = int(address, 16)
            if pc in insns:
                raise ValueError("duplicate instruction address")
            insns[pc] = op, args, int(word, 16)
    if not insns or text.count(f"<{SYMBOL}>:") != 1:
        raise ValueError("missing or ambiguous INT8 prefill symbol")
    pcs = sorted(insns)
    following = dict(itertools.pairwise(pcs))
    pending = [(pcs[0], False)]
    seen = set()
    stores, barriers, unsafe = set(), set(), set()
    while pending:
        pc, dirty = pending.pop()
        if (pc, dirty) in seen:
            continue
        seen.add((pc, dirty))
        if pc not in insns:
            raise ValueError(f"missing target {pc:#x}")
        op, args, word = insns[pc]
        if op == "s_endpgm":
            continue
        if op in ("s_setpc_b64", "s_swappc_b64", "s_call_b64"):
            raise ValueError("unexpected indirect branch or call")
        if op.startswith("ds_store"):
            stores.add(pc)
            dirty = True
        if op == "s_waitcnt" and ("lgkmcnt(0)" in args or args.strip() == "0"):
            dirty = False
        if op == "s_barrier":
            barriers.add(pc)
            if dirty:
                unsafe.add(pc)
        if op == "s_branch" or op.startswith("s_cbranch_"):
            # SOPP displacement is in dwords relative to the following PC.
            delta = ((word & 0xFFFF) ^ 0x8000) - 0x8000
            pending.append((pc + 4 + delta * 4, dirty))
            if op == "s_branch":
                continue
        if pc not in following:
            raise ValueError("truncated disassembly")
        pending.append((following[pc], dirty))
    if not stores or not barriers:
        raise ValueError("missing reachable LDS stores or barriers")
    return sorted(unsafe)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("object", type=Path)
    parser.add_argument("--objdump", default="llvm-objdump")
    args = parser.parse_args()
    assembly = subprocess.check_output(
        [args.objdump, "-d", "--disassemble-symbols=" + SYMBOL, args.object], text=True
    )
    flagged = audit(assembly)
    print("barriers missing an explicit wait", list(map(hex, flagged)))
    raise SystemExit(int(bool(flagged)))
