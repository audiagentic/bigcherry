#!/usr/bin/env python3
"""Kernels that lose wave slots, or spill more, between two Radiance releases. No card; about a minute.

  wave_scan.py OLD NEW          OLD, NEW: release or build folders (their kernels/*.so are read)
  exit 0: no common kernel lost a wave slot or spills more; 1: some did (listed); 2: a folder could not be read

Every device code object in the libraries is read with llvm-readelf (from the SDK ROCM_PATH names, else the one NEW records it was built with,
else from PATH). A kernel is compared when both folders hold it under
the same library, processor and symbol.

Waves per SIMD come from the vector register count, as LLVM computes them (llvm/lib/Target/AMDGPU/Utils/AMDGPUBaseInfo.cpp:
getVGPRAllocGranule, getNumWavesPerEUWithNumVGPRs; llvm-project main, read 30 December 2026): the count is rounded up to
the allocation granule and divided into the SIMD's registers, at most 16 waves. gfx1100 and gfx1201 carry Feature1536VGPRs
(1536 registers, granule 24 at wave32); gfx1030 has 1024 in granules of 16. Wave64 halves both numbers. Scalar registers,
LDS and scratch also limit occupancy and are not read here.
"""
from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

# EF_AMDGPU_MACH values (llvm/include/llvm/BinaryFormat/ELF.h): (vector registers a SIMD, granule) at wave32
BUDGETS = {0x36: (1024, 16), 0x41: (1536, 24), 0x4E: (1536, 24)}
NAMES = {0x36: "gfx1030", 0x41: "gfx1100", 0x4E: "gfx1201"}


def sdk_of(folder: Path) -> str | None:
    """The SDK a release or build folder records it was built with."""
    try:
        metadata = json.loads((folder / "bigcherry-build-metadata-radiance.json").read_text(encoding="utf-8"))
        return dict(metadata["toolchain"]).get("rocm_root")
    except (OSError, ValueError, KeyError, TypeError):
        return None


def readelf(sdk: str | None = None) -> str:
    """The llvm-readelf of the SDK that ROCM_PATH names, else of `sdk`, else the one on PATH. No SDK is assumed."""
    root = os.environ.get("ROCM_PATH") or sdk
    for sub in ("lib/llvm/bin", "llvm/bin"):
        if root and (Path(root) / sub / "llvm-readelf").is_file():
            return str(Path(root) / sub / "llvm-readelf")
    return "llvm-readelf"


def code_objects(library: bytes):
    """The AMDGPU ELF images inside a host library, as (mach, bytes)."""
    at = 0
    while (at := library.find(b"\x7fELF", at + 1)) >= 0:
        if library[at + 18:at + 20] != struct.pack("<H", 224):  # EM_AMDGPU
            continue
        sections = struct.unpack_from("<Q", library, at + 40)[0]
        entry, count = struct.unpack_from("<HH", library, at + 58)
        yield struct.unpack_from("<I", library, at + 48)[0] & 0xFF, library[at:at + sections + entry * count]


def library_kernels(path: Path, sdk: str | None = None) -> dict:
    """{(mach, symbol): (vector registers, vector spills, wave size)} of one library."""
    found = {}
    with tempfile.TemporaryDirectory() as folder:
        image = Path(folder) / "kernels.co"
        for mach, data in code_objects(path.read_bytes()):
            image.write_bytes(data)
            notes = subprocess.run([readelf(sdk), "--notes", str(image)], capture_output=True, text=True, check=True).stdout
            for block in re.split(r"\n  - (?=\.)", notes):
                symbol = re.search(r"^\s*\.symbol:\s+(\S+)", block, re.M)
                registers = re.search(r"\.vgpr_count:\s+(\d+)", block)
                if symbol and registers:
                    spills = re.search(r"\.vgpr_spill_count:\s+(\d+)", block)
                    size = re.search(r"\.wavefront_size:\s+(\d+)", block)
                    found[mach, symbol[1].strip("'")] = (int(registers[1]), int(spills[1]) if spills else 0,
                                                         int(size[1]) if size else 32)
    return found


def waves(registers: int, mach: int, wave_size: int = 32) -> int:
    total, granule = BUDGETS.get(mach, (1024, 16))
    if wave_size == 64:
        total, granule = total // 2, granule // 2
    return min(16, total // max(granule, -(-registers // granule) * granule))


def folder_kernels(root: Path, sdk: str | None = None) -> dict:
    libraries = {}
    for directory, _, files in os.walk(root, followlinks=True):
        if Path(directory).name != "kernels":
            continue
        for name in sorted(files):
            if name.endswith(".so"):
                libraries.setdefault(name, Path(directory) / name)
    if not libraries:
        raise ValueError(f"no kernels/*.so under {root}")
    return {(name, *key): value for name, path in libraries.items() for key, value in library_kernels(path, sdk).items()}


def losses(old: dict, new: dict) -> list:
    """(library, mach, symbol, old registers, new registers, old waves, new waves, old spills, new spills) for each loss."""
    rows = []
    for key in sorted(old.keys() & new.keys()):
        (a, a_spill, a_size), (b, b_spill, b_size) = old[key], new[key]
        before, after = waves(a, key[1], a_size), waves(b, key[1], b_size)
        if after < before or b_spill > a_spill:
            rows.append((*key, a, b, before, after, a_spill, b_spill))
    return rows


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        sdk = sdk_of(Path(argv[1]))
        old, new = (folder_kernels(Path(item), sdk) for item in argv)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"wave_scan: {error}", file=sys.stderr)
        return 2
    common = len(old.keys() & new.keys())
    if not common:
        print("wave_scan: the two folders hold no kernel in common", file=sys.stderr)
        return 2
    rows = losses(old, new)
    print(f"wave_scan: {common} kernels in both, {len(rows)} lose wave slots or spill more")
    for library, mach, symbol, a, b, before, after, a_spill, b_spill in rows:
        print(f"{library} {NAMES.get(mach, hex(mach))} waves {before}->{after} vgpr {a}->{b} spills {a_spill}->{b_spill} {symbol}")
    return 1 if rows else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
