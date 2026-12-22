#!/usr/bin/env python3
"""Does library order select libr4d-bc's row on the R9700, and does the row pass rad-kbench's checks there (RUM32).

  libr4d_bc_selection.py plan --home RADIANCE_HOME --kbench RAD_KBENCH --model CONTAINER
  agent-lease acquire gpu2 --ttl 20m --est 5m --purpose "libr4d-bc selection" -- \\
      python3 tools/lab/radiance/libr4d_bc_selection.py run --home RADIANCE_HOME --kbench RAD_KBENCH --model CONTAINER --out OUT

rad-kbench loads `--kernels libr4d-bc:libr4d:libref` (first wins), checks the container's `had_quant_act_fp8` cases (real
widths and layouts, no recorded fixture holds this op) against the reference library and times them. The report must show: cases checked, all passed; the row
`had_quant_act_fp8_bc` ran; no row of libr4d ran for the op. `plan` needs no card (it checks the files and prints the
command); `run` writes OUT/report.md and OUT/kbench.log and exits 1 on any problem. The command sees only the leased card.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROW = "had_quant_act_fp8_bc"
OP = "had_quant_act_fp8"
KERNELS = "libr4d-bc:libr4d:libref"


def command(kbench: Path, home: Path, model: Path, report: Path) -> list[str]:
    return [str(kbench), "-m", str(model), "--home", str(home), "--kernels", KERNELS, "--op", OP, "--bench", "--report", str(report), "-v",
            "--cache-dir", str(report.parent.resolve() / "kbench-cache")]


def problems(report: str) -> list[str]:
    """What is wrong with a rad-kbench report of OP; empty when libr4d-bc's row served it and passed."""
    found = []
    m = re.search(r"(\d+) case\(s\) checked, (\d+) passed, (\d+) failed", report)
    if not m:
        found.append("the report carries no case summary")
    elif int(m.group(1)) == 0 or m.group(2) != m.group(1) or m.group(3) != "0":
        found.append(f"cases: {m.group(1)} checked, {m.group(2)} passed, {m.group(3)} failed")
    if ROW not in report:
        found.append(f"no case ran {ROW}")
    if re.search(rf"`libr4d`[^\n]*`{OP}`", report):
        found.append(f"a libr4d row of {OP} ran: library order did not select libr4d-bc")
    return found


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("plan", "run"))
    p.add_argument("--home", required=True, type=Path, help="radiance_home holding libr4d-bc, libr4d and libref")
    p.add_argument("--kbench", required=True, type=Path, help="rad-kbench of the same Radiance version")
    p.add_argument("--model", required=True, type=Path, help="the container the R9700 serves")
    p.add_argument("--out", type=Path, help="new output directory (run)")
    args = p.parse_args(argv)
    missing = [str(f) for f in [args.kbench, args.model, *(args.home / "kernels" / f"{n}.so" for n in ("libr4d-bc", "libr4d", "libref"))] if not f.is_file()]
    if missing:
        print("missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    if ROW.encode() not in (args.home / "kernels" / "libr4d-bc.so").read_bytes():
        print(f"{args.home}/kernels/libr4d-bc.so does not carry {ROW}", file=sys.stderr)
        return 1
    if args.mode == "plan":
        print(" ".join(command(args.kbench, args.home, args.model, Path("OUT/report.md"))))
        return 0
    if not args.out:
        p.error("run needs --out")
    args.out.mkdir(parents=True, exist_ok=False)
    proc = subprocess.run(command(args.kbench, args.home, args.model, args.out / "report.md"), capture_output=True, text=True, timeout=900)
    (args.out / "kbench.log").write_text(proc.stdout + proc.stderr)
    found = problems((args.out / "report.md").read_text()) if (args.out / "report.md").is_file() else ["rad-kbench wrote no report"]
    if proc.returncode:
        found.append(f"rad-kbench exit {proc.returncode}")
    print("libr4d-bc selection:", "OK" if not found else "; ".join(found))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
