#!/usr/bin/env python3
"""Compare the GPU code of two builds of a kernel library, function by function and card by card.

    kernel_code_compare.py OLD.so[,OLD2.so...] NEW.so[,NEW2.so...] [--sdk DIR] [--drop-card gfx1030]

Several libraries on one side are read as one set, so one multi-card library can be compared with its per-card split. A
function counts as unchanged when its instructions are equal except for words that hold an address relative to the program
counter (those move with the layout of the file). Its kernel descriptor (registers, scratch and group memory) must be equal
too, except for the entry offset. Exit 0: nothing changed, added or removed. --drop-card names a card the new side is meant
to lack; any other missing card is a difference. Reads the files only: no card, no HIP runtime.
"""
import argparse
import collections
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def run(*args):
    return subprocess.run([str(a) for a in args], check=True, capture_output=True, text=True).stdout


def code_objects(library, llvm, tmp):
    """(card, ELF path) of every device code object in the library."""
    fat = tmp / "fat"
    run(llvm / "llvm-objcopy", f"--dump-section=.hip_fatbin={fat}", library, tmp / "discard")
    data, pos, index = fat.read_bytes(), 0, 0
    while True:
        hits = [p for p in (data.find(b"CCOB", pos), data.find(b"__CLANG_OFFLOAD_BUNDLE__", pos)) if p >= 0]
        if not hits:
            return
        start = min(hits)
        if data[start:start + 4] == b"CCOB":
            version = struct.unpack_from("<H", data, start + 4)[0]
            if version not in (2, 3):
                raise SystemExit(f"{library}: compressed bundle version {version} is not supported")
            end = start + struct.unpack_from("<I" if version == 2 else "<Q", data, start + 8)[0]
        else:
            count, at, end = struct.unpack_from("<Q", data, start + 24)[0], start + 32, start + 32
            for _ in range(count):
                offset, size, length = struct.unpack_from("<QQQ", data, at)
                at += 24 + length
                end = max(end, at, start + offset + size)
        bundle = tmp / "bundle"
        bundle.write_bytes(data[start:end])
        for target in run(llvm / "clang-offload-bundler", "--type=o", "--list", f"--input={bundle}").split():
            if "amdgcn" in target:
                index += 1
                out = tmp / f"object{index}"
                run(llvm / "clang-offload-bundler", "--type=o", "--unbundle", f"--targets={target}",
                    f"--input={bundle}", f"--output={out}")
                if out.stat().st_size:
                    yield target.split("--")[-1].split(":")[0], out
        pos = end


def symbols(path, llvm):
    data = path.read_bytes()
    sections = {int(m[1]): (int(m[2], 16), int(m[3], 16)) for m in re.finditer(
        r"\[\s*(\d+)\] \S*\s+\S+\s+([0-9a-f]+) ([0-9a-f]+)", run(llvm / "llvm-readelf", "-SW", path))}
    for line in run(llvm / "llvm-readelf", "-sW", path).splitlines():
        f = line.split()
        if len(f) < 8 or not f[6].isdigit() or not (f[3] == "FUNC" or f[7].endswith(".kd")):
            continue
        address, offset = sections[int(f[6])]
        start = int(f[1], 16) - address + offset
        blob = data[start:start + int(f[2], 0)]
        if f[7].endswith(".kd"):
            blob = blob[:16] + bytes(8) + blob[24:]  # the entry offset moves with the layout
        yield f[7], blob


def load(libraries, llvm):
    found = collections.defaultdict(list)
    for library in libraries.split(","):
        with tempfile.TemporaryDirectory() as tmp:
            for card, path in code_objects(Path(library), llvm, Path(tmp)):
                for name, blob in symbols(path, llvm):
                    found[card, name].append(blob)
    return found


def same_code(a, b):
    if a == b:
        return True
    if len(a) != len(b) or len(a) % 4:
        return False
    x, y = (struct.unpack(f"<{len(a) // 4}I", v) for v in (a, b))
    getpc = [(w & 0xFF80FF00) == 0xBE804700 for w in x]  # s_getpc_b64: the next few words hold its relative address
    return all(p == q or any(getpc[max(0, i - 8):i]) for i, (p, q) in enumerate(zip(x, y)))


def changed_symbols(a, b):
    def equal(name, p, q):
        return p == q if name.endswith(".kd") else same_code(p, q)

    # A template instantiated in several units is there several times. Every form must exist on both sides; how many
    # copies there are is reported and is not a difference.
    both = a.keys() & b.keys()
    changed = [n for n in both if not (all(any(equal(n, p, q) for q in b[n]) for p in a[n]) and
                                       all(any(equal(n, p, q) for p in a[n]) for q in b[n]))]
    return changed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("--sdk", default="/opt/rocm-7.2.4")
    parser.add_argument("--drop-card", action="append", default=[])
    args = parser.parse_args(argv)
    llvm = Path(args.sdk) / "llvm/bin"
    old, new = load(args.old, llvm), load(args.new, llvm)
    if not old or not new:
        raise SystemExit("no device code found on one side")
    bad = 0
    for card in sorted({c for c, _ in old} | {c for c, _ in new}):
        a = {n: sorted(v) for (c, n), v in old.items() if c == card}
        b = {n: sorted(v) for (c, n), v in new.items() if c == card}
        if card in args.drop_card and not b:
            print(f"{card}: dropped as named ({len(a)} symbols)")
            continue
        changed = changed_symbols(a, b)
        copies = sum(len(a[n]) != len(b[n]) for n in a.keys() & b.keys())
        gone, added = sorted(a.keys() - b.keys()), sorted(b.keys() - a.keys())
        print(f"{card}: {len(a.keys() & b.keys())} in both, {len(changed)} changed, {len(gone)} removed, {len(added)} added"
              + (f"; {copies} with another number of copies" if copies else ""))
        for label, names in (("changed", sorted(changed)), ("removed", gone), ("added", added)):
            for name in names[:20]:
                print(f"  {label} {name}")
            bad += len(names)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
