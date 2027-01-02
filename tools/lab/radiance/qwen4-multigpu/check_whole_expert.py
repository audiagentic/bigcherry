#!/usr/bin/env python3
"""Run the card-free whole-expert declaration contract on a composed experiment."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
EVIDENCE = REPO / "docs/evidence/2026-12-07-qwen4-tp2-collective-contract"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="composed Radiance source (the managed source carries rad0155)")
    parser.add_argument("--scratch", type=Path, required=True,
                        help="existing executable scratch directory")
    parser.add_argument("--cxx", default="clang++")
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    arch = source / "arch/qwen4exp_fp8/qwen4exp_fp8.cpp"
    if b"bc_whole_experts(ctx" not in arch.read_bytes():
        raise ValueError("source must include rad0155")
    print("Architecture SHA256:", hashlib.sha256(arch.read_bytes()).hexdigest(), flush=True)
    with tempfile.TemporaryDirectory(prefix="qwen4-ep-", dir=args.scratch) as tmp:
        d = Path(tmp)
        (d / "arch").symlink_to(source / "arch/common")
        (d / "qwen4exp_fp8.cpp").symlink_to(arch)
        # Use real engine remote-map logic instead of recording builder's remote stubs.
        fake = (source / "tests/arch_fakes.h").read_text()
        remote = REPO / "engines/radiance/components/moe-remote/engine"
        include = '#include "bc_moe_remote_fakes.h"'
        if fake.count(include) != 1:
            raise ValueError("recording builder remote stub anchor changed")
        (d / "arch_fakes.h").write_text(fake.replace(include, '#include "bc_moe_remote.h"'))
        binary = d / "contract"
        includes = (d, arch.parent, remote / "abi", remote / "arch/common", source / "arch/common", source / "abi", source / "tests", source / "kernelcommon", EVIDENCE)
        subprocess.run([args.cxx, "-std=c++17", "-O0",
                        *[f"-I{x}" for x in includes],
                        str(HERE / "whole_expert_contract.cpp"),
                        str(remote / "core/place/bc_moe_remote.cpp"),
                        "-DBC_MOE_REMOTE_DIAG", "-ldl", "-pthread",
                        "-o", str(binary)], check=True)
        subprocess.run([str(binary)], check=True)
        hy4, root = d / "hy4", d / "include"
        root.mkdir()
        (root / "arch").symlink_to(source / "arch/common")
        subprocess.run([args.cxx, "-std=c++17", "-O0", *[f"-I{x}" for x in (
            root, source / "tests", source / "arch/hyv4flash", source / "arch/common", source / "abi",
            source / "kernelcommon", remote / "abi", remote / "arch/common",
            REPO / "engines/radiance/components/moe-remote/engine")],
            str(HERE / "hy4_split_contract.cpp"), "-ldl", "-pthread", "-o", str(hy4)], check=True)
        subprocess.run([str(hy4)], check=True)

if __name__ == "__main__":
    main()
