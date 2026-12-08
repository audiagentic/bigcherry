#!/usr/bin/env python3
"""Compare the device assembly two plugin builds produce for the same libr4d unit (RCS29: a unit libr3d-bc builds through the shim must match the one libr3 builds).

usage: unit_asm_compare.py --baseline-build DIR --baseline-source STEM --new-build DIR --new-source STEM --out DIR

Each build dir is a configured ninja build (libr3's and libr3d-bc's component builds of the SAME radiance pin). The compile command of the named hip source is taken from
`ninja -t commands`, turned into `-S --cuda-device-only` with the output under --out, and run; the two device .s files are compared after the per-translation-unit
`__hip_cuid_*` symbol (and its section name) is normalised (the symbol, the `.bss` section name carrying it, and the `.file` and `.ident` lines are the ONLY differences ignored). Exit 0 if equal, 1 if they differ (the first differences are printed), 2 on a setup error.
This is a lab qualification at one pin, not a CI guarantee: a pin change that touches the unit, the shim headers or the compiler needs the compare re-run.
"""
import argparse
import re
import shlex
import subprocess
import sys
from pathlib import Path


def device_command(build, stem, out):
    cmds = subprocess.run(["ninja", "-C", str(build), "-t", "commands"], capture_output=True, text=True, check=True).stdout.splitlines()
    hits = [c for c in cmds if re.search(r"(^|[ /])" + re.escape(stem) + r"\.hip\b", c) and " -c " in c and any(t.endswith("clang++") for t in shlex.split(c)[:2])]
    if len(hits) != 1:
        raise SystemExit(f"{build}: expected one compile command for {stem}.hip, found {len(hits)}")
    argv, out_argv, skip = shlex.split(hits[0]), [], 0
    if not argv[0].endswith("clang++"):
        argv = argv[1:]          # a compiler launcher (ccache) in front: the device compile is run directly
    for a in argv:
        if skip:
            skip -= 1
        elif a in ("-o", "-MF", "-MT", "-MQ"):
            skip = 1
        elif a in ("-c", "-MD", "-MMD", "--no-offload-compress") or a.startswith(("-MF", "-MT", "-MQ")):
            continue
        else:
            out_argv.append(a)
    argv = out_argv
    src = next(a for a in argv if a.endswith(".hip"))
    argv.remove(src)
    return argv + ["-S", "--cuda-device-only", "-o", str(out), src]


def normalise(text):
    text = re.sub(r"__hip_cuid_[0-9a-f]+", "__hip_cuid_X", text)
    text = re.sub(r"\.section\t\.bss(\.__hip_cuid_X)?,", ".section\t.bss,", text)
    return [l for l in text.splitlines() if not l.lstrip().startswith((".file", ".ident"))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-build", required=True)
    ap.add_argument("--baseline-source", required=True)
    ap.add_argument("--new-build", required=True)
    ap.add_argument("--new-source", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    asm = {}
    for tag, build, stem in (("baseline", a.baseline_build, a.baseline_source), ("new", a.new_build, a.new_source)):
        cmd = device_command(build, stem, out / f"{tag}.s")
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=build)
        if r.returncode:
            print(r.stderr[-2000:], file=sys.stderr)
            return 2
        asm[tag] = normalise((out / f"{tag}.s").read_text(encoding="utf-8"))
    if asm["baseline"] == asm["new"]:
        print(f"device assembly identical ({len(asm['new'])} lines)")
        return 0
    n = 0
    for i, (x, y) in enumerate(zip(asm["baseline"], asm["new"])):
        if x != y:
            print(f"line {i}: baseline {x!r} / new {y!r}")
            n += 1
            if n >= 10:
                break
    print(f"device assembly differs ({len(asm['baseline'])} vs {len(asm['new'])} lines)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
