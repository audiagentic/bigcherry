"""LDS stores that reach a workgroup barrier with no wait that retires them, in every kernel of a built plugin.

    lds_check.py LIB.so|CODE_OBJECT...      (exit 1 when any is found)

The fault: `lds_barrier()` carries no memory fence, so the wait the compiler places after a store can sit on the fall-through
path only; a conditional back edge then reaches the barrier with the store still in flight and another thread of the group reads
stale LDS. Seen as the same input giving different bytes (gfx1100 INT8 prefill tile, NCK13).

Read from the built code objects of the architectures that wait with `s_waitcnt ... lgkmcnt(N)` (gfx10.3 and gfx11); gfx12's
split counters are not covered. Model: at each point, k = the number of LDS operations issued after the youngest store that no
wait has retired, or None. lgkmcnt(N) retires it when N <= k (DS operations complete in order). Paths join at the smallest k.
An s_barrier with k not None is a finding. SMEM loads are not counted (they complete out of order), which can only report more.
"""
from __future__ import annotations

import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
TARGETS = ("gfx1030", "gfx1100")
FUNCTION = re.compile(r"^([0-9a-f]+) <(\S+)>:")
INSTRUCTION = re.compile(r"^\s+([a-z]\w*)\s*(.*?)\s*//\s*([0-9A-Fa-f]+):")
LABEL = re.compile(r"<\S+?(?:\+0x([0-9a-f]+))?>\s*$")


def llvm_bin() -> Path:
    named = os.environ.get("BC_LLVM_BIN")
    if named:
        return Path(named)
    sdk = os.environ.get("ROCM_PATH")
    if not sdk:
        raise ValueError("Set BC_LLVM_BIN or ROCM_PATH for the LDS check")
    return Path(sdk) / "lib" / "llvm" / "bin"


def retired_count(args: str) -> int | None:
    """The lgkmcnt of an s_waitcnt, or None when it does not wait on LGKM."""
    found = re.search(r"lgkmcnt\((\d+)\)", args)
    if found:
        return int(found.group(1))
    return 0 if args.strip() in ("0", "0x0") else None


def audit(start: int, body: list[tuple[int, str, str, str]]) -> list[int]:
    """Addresses of the barriers of one function that a store can reach unretired. body: (address, op, args, line)."""
    index = {address: i for i, (address, *_) in enumerate(body)}
    target = {}
    for i, (_, op, _, line) in enumerate(body):
        if not op.startswith(("s_branch", "s_cbranch")):
            continue
        label = LABEL.search(line.rstrip())
        address = start + int(label.group(1) or "0", 16) if label else None
        if address not in index:
            raise ValueError(f"unresolved branch: {line.strip()}")
        target[i] = index[address]
    state: dict[int, int | None] = {0: None}
    work, findings = [0], set()

    def push(j: int, k: int | None) -> None:
        if j >= len(body):
            return
        if j not in state:
            state[j] = k
        elif k is not None and (state[j] is None or k < state[j]):
            state[j] = k
        else:
            return
        work.append(j)

    while work:
        i = work.pop()
        k = state[i]
        address, op, args, _ = body[i]
        if op.startswith(("ds_store", "ds_write")):
            k = 0
        elif op.startswith("ds_") and k is not None:
            k = min(k + 1, 63)
        elif op == "s_waitcnt" and k is not None:
            n = retired_count(args)
            if n is not None and n <= k:
                k = None
        elif op == "s_barrier" and k is not None:
            findings.add(address)
        if op == "s_endpgm" or op.startswith("s_setpc"):
            continue
        if i in target:
            push(target[i], k)
            if op == "s_branch":
                continue
        push(i + 1, k)
    return sorted(findings)


def functions(lines):
    """(name, start, body) of each function of an llvm-objdump -d listing."""
    name, start, body = None, 0, []
    for line in lines:
        head = FUNCTION.match(line)
        if head:
            if name and body:
                yield name, start, body
            start, name, body = int(head.group(1), 16), head.group(2), []
            continue
        found = INSTRUCTION.match(line)
        if found:
            body.append((int(found.group(3), 16), found.group(1), found.group(2), line))
    if name and body:
        yield name, start, body


def code_objects(path: Path):
    """The covered code objects of a plugin or object file's .hip_fatbin; a bare code object is itself."""
    data = path.read_bytes()
    sections = subprocess.run([str(llvm_bin() / "llvm-readelf"), "-S", "-W", str(path)], capture_output=True, text=True,
                              check=True).stdout
    fatbin = None
    for line in sections.splitlines():
        parts = line.replace("[ ", "[").split()
        if len(parts) > 5 and parts[1] == ".hip_fatbin":
            fatbin = data[int(parts[4], 16):int(parts[4], 16) + int(parts[5], 16)]
    if fatbin is None:
        yield path.name, data
        return
    if fatbin.startswith(b"CCOB") or MAGIC not in fatbin:
        raise ValueError(f"{path.name}: a compressed or unknown fatbin, nothing was checked")
    for bundle in re.finditer(re.escape(MAGIC), fatbin):
        base = bundle.start()
        count = struct.unpack_from("<Q", fatbin, base + 24)[0]
        at = base + 32
        for _ in range(count):
            offset, size, length = struct.unpack_from("<QQQ", fatbin, at)
            at += 24
            triple = fatbin[at:at + length].decode()
            at += length
            if size and triple.endswith(TARGETS):
                yield triple, fatbin[base + offset:base + offset + size]


def check(path: Path) -> tuple[int, dict[str, list[int]]]:
    """(functions with a barrier, {function: barrier addresses}) over every covered code object of one file."""
    barriers, found = 0, {}
    with tempfile.TemporaryDirectory(prefix="lds-check-") as scratch:
        for number, (_, blob) in enumerate(code_objects(path)):
            obj = Path(scratch) / f"{number}.co"
            obj.write_bytes(blob)
            with subprocess.Popen([str(llvm_bin() / "llvm-objdump"), "-d", str(obj)], stdout=subprocess.PIPE, text=True) as proc:
                for name, start, body in functions(proc.stdout):
                    if not any(op == "s_barrier" for _, op, _, _ in body):
                        continue
                    barriers += 1
                    bad = audit(start, body)
                    if bad:
                        found[name] = bad
            if proc.returncode:
                raise ValueError(f"llvm-objdump failed on {path.name}")
            obj.unlink()
    return barriers, found


def main(argv: list[str]) -> int:
    status = 0
    for name in argv:
        barriers, found = check(Path(name))
        print(f"{name}: {barriers} functions with a barrier, {len(found)} with an unretired LDS store")
        for function, addresses in sorted(found.items()):
            print(f"  {function}: barrier {', '.join(hex(a) for a in addresses)}")
        status = 1 if found else status
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
