#!/usr/bin/env python3
"""Compare kernel libraries op by op on real containers, one table per model (RUM34).

  kbench_sweep.py list  --home HOME --kbench KB --model NAME=CONTAINER [...] [--libs libr3,libr3d,libr4d] [--prefix gemm,attn,moe_gemm]
  kbench_sweep.py run   --home HOME --kbench KB --model NAME=CONTAINER [...] --arm LABEL=LIB:LIB [...] --out DIR [--max-ctx N]
  kbench_sweep.py table --out DIR --model NAME [...] --ref LABEL --cand LABEL [...]

`list` needs no card: it reads the ops each container's graph asks for from rad-kbench on the host backend, and the ops each
library has a row for from the library itself (the plugin ABI), then prints, per model and op, which libraries have a row;
an op that only some library has is a gap. `run` benches the chosen ops on the visible card, one rad-kbench run per model
and arm (the report is kept in DIR/<model>-<arm>.md). `table` pairs two arms' reports by op and geometry and prints, per op
and row-count band, the candidate/reference device-time ratio (below 1: the candidate is faster) and the worst rel_l2 of each.
"""
from __future__ import annotations

import argparse
import ctypes
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

BANDS = ((1, 1), (2, 16), (17, 64), (65, 1 << 30))
DEFAULT_PREFIX = "gemm,attn,moe_gemm"


class _Row(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char_p), ("op", ctypes.c_char_p)]


def library_ops(path: Path) -> dict[str, list[str]]:
    """op -> row names the library declares (the plugin ABI's rad_kernel_count / rad_kernel_at)."""
    lib = ctypes.CDLL(str(path), mode=ctypes.RTLD_LOCAL)
    lib.rad_kernel_count.restype = ctypes.c_int
    lib.rad_kernel_at.restype = ctypes.POINTER(_Row)
    lib.rad_kernel_at.argtypes = [ctypes.c_int]
    ops: dict[str, list[str]] = {}
    for i in range(lib.rad_kernel_count()):
        row = lib.rad_kernel_at(i).contents
        ops.setdefault(row.op.decode(), []).append(row.name.decode())
    return ops


def kbench_env(kbench: Path, card_free: bool) -> dict[str, str]:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join(filter(None, [env.get("LD_LIBRARY_PATH"), str(kbench.parent.parent / "lib")]))
    # Radiance 2.6.0 stamps its queue packets only with queue profiling on; without it rad-kbench withholds every timing.
    env["RADIANCE_AQL_PROFILE"] = "1"
    if card_free:
        env["ROCR_VISIBLE_DEVICES"] = env["HIP_VISIBLE_DEVICES"] = ""
    return env


def graph_ops(kbench: Path, home: Path, container: Path) -> set[str]:
    """The ops the container's declared graph asks for (the report's Completeness table, host backend, libref only)."""
    with tempfile.TemporaryDirectory() as cache:   # never under the runtime home, which may be an installed release
        out = subprocess.run([str(kbench), "-m", str(container), "--home", str(home), "--kernels", "libref", "--max-cases", "1",
                              "--report", "/dev/stdout", "--cache-dir", cache],
                             capture_output=True, text=True, env=kbench_env(kbench, True), timeout=300)
    ops, in_table = set(), False
    for line in out.stdout.splitlines():
        if line.startswith("## Completeness"):
            in_table = True
        elif in_table and line.startswith("## "):
            break
        elif in_table:
            c = [x.strip().strip("`") for x in line.split("|")]
            if len(c) > 3 and c[2] == "yes":
                ops.add(c[1])
    return ops


def wanted(op: str, prefixes: list[str]) -> bool:
    return any(op.startswith(p) for p in prefixes)


def cmd_list(args) -> int:
    libs = {name: library_ops(args.home / "kernels" / f"{name}.so") for name in args.libs.split(",")}
    prefixes = args.prefix.split(",")
    for model in args.model:
        name, _, container = model.partition("=")
        ops = sorted(o for o in graph_ops(args.kbench, args.home, Path(container)) if wanted(o, prefixes))
        print(f"\n## {name}: {len(ops)} op(s) the graph reaches\n")
        print("| op | " + " | ".join(libs) + " | gap |\n|---|" + "---|" * (len(libs) + 1))
        for op in ops:
            have = [bool(libs[lib].get(op)) for lib in libs]
            gap = "only " + ",".join(l for l, h in zip(libs, have) if h) if sum(have) == 1 else ("none" if not any(have) else "")
            print(f"| `{op}` | " + " | ".join(str(len(libs[l].get(op, []))) or "0" for l in libs) + f" | {gap} |")
    return 0


def cmd_run(args) -> int:
    args.out.mkdir(parents=True, exist_ok=True)
    rc = 0
    for model in args.model:
        name, _, container = model.partition("=")
        for arm in args.arm:
            label, _, libs = arm.partition("=")
            cmd = [str(args.kbench), "-m", container, "--home", str(args.home), "--kernels", libs, "--bench", "--max-ctx", str(args.max_ctx),
                   "--max-cases", "2", "--report", str(args.out / f"{name}-{label}.md"),
                   "--cache-dir", str(args.out.resolve() / "kbench-cache")]
            for p in args.prefix.split(","):
                cmd += ["--op", p]
            with (args.out / f"{name}-{label}.log").open("w") as log:
                try:
                    done = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=kbench_env(args.kbench, False), timeout=args.timeout)
                    code = done.returncode
                except subprocess.TimeoutExpired:
                    code = 124
            print(f"{name} {label}: rc {code}", flush=True)
            rc = rc or code
    return rc


def parse(path: Path):
    """(device us by (op, geometry), kernel by (op, geometry), worst rel_l2 by op) from one report."""
    us, kernel, worst = {}, {}, {}
    section = ""
    for line in path.read_text().splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
            continue
        c = [x.strip().strip("`") for x in line.split("|")]
        # the oracle's host rows are what an op falls back to where a library has no row: not a candidate, so not paired
        if section == "Speed" and len(c) > 6 and c[1] and c[4] != "geometry" and not c[1].startswith("-") and c[3] != "libref":
            try:
                us[(c[1], c[4])] = float(c[5])
                kernel[(c[1], c[4])] = c[3] + ":" + c[2]
            except ValueError:
                pass
        elif section == "Correctness" and len(c) > 9 and c[8] in ("ok", "pass"):
            try:
                worst[c[1]] = max(worst.get(c[1], 0.0), float(c[9]))
            except ValueError:
                pass
    return us, kernel, worst


def row_count(geometry: str) -> int:
    m = re.search(r"\b(?:M|q|q_len|rows|T)=(\d+)", geometry)
    return int(m.group(1)) if m else 1


def cmd_table(args) -> int:
    for name in args.model:
        ref_us, ref_k, ref_w = parse(args.out / f"{name}-{args.ref}.md")
        print(f"\n## {name}: {args.cand} / {args.ref} (device time, below 1 = {args.cand} faster)\n")
        print("| op | band (rows) | n | ref us | cand us | geomean | rel_l2 ref | rel_l2 cand | verdict |\n|---|---|---|---|---|---|---|---|---|")
        for cand in args.cand:
            cand_us, cand_k, cand_w = parse(args.out / f"{name}-{cand}.md")
            pairs = sorted(set(ref_us) & set(cand_us))
            for op in sorted({p[0] for p in pairs}):
                for lo, hi in BANDS:
                    sel = [p for p in pairs if p[0] == op and lo <= row_count(p[1]) <= hi]
                    if not sel:
                        continue
                    gm = math.exp(sum(math.log(cand_us[p] / ref_us[p]) for p in sel) / len(sel))
                    verdict = "cand wins" if gm < 0.97 else ("ref wins" if gm > 1.03 else "tie")
                    print(f"| `{op}` ({cand}) | {lo}-{hi if hi < 1 << 30 else 'up'} | {len(sel)} | {sum(ref_us[p] for p in sel):.0f} | "
                          f"{sum(cand_us[p] for p in sel):.0f} | {gm:.3f} | {ref_w.get(op, 0):.1e} | {cand_w.get(op, 0):.1e} | {verdict} |")
            only_ref = {p[0] for p in set(ref_us) - set(cand_us)}
            if only_ref:
                print(f"\n{cand}: no device row for {len(set(ref_us) - set(cand_us))} geometry(ies) the reference ran, of: {', '.join(f'`{o}`' for o in sorted(only_ref))}")
    return 0


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("list", "run"):
        s = sub.add_parser(name)
        s.add_argument("--home", required=True, type=Path)
        s.add_argument("--kbench", required=True, type=Path)
        s.add_argument("--model", action="append", required=True, metavar="NAME=CONTAINER")
        s.add_argument("--prefix", default=DEFAULT_PREFIX)
    sub.choices["list"].add_argument("--libs", required=True, help="comma-separated library names under HOME/kernels")
    r = sub.choices["run"]
    r.add_argument("--arm", action="append", required=True, metavar="LABEL=LIB:LIB")
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--max-ctx", type=int, default=4096)
    r.add_argument("--timeout", type=int, default=900, help="seconds for one model and arm")
    t = sub.add_parser("table")
    t.add_argument("--out", required=True, type=Path)
    t.add_argument("--model", action="append", required=True)
    t.add_argument("--ref", required=True)
    t.add_argument("--cand", action="append", required=True)
    args = p.parse_args(argv)
    return {"list": cmd_list, "run": cmd_run, "table": cmd_table}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
