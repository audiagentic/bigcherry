"""Use the existing rad-kbench link line, including the executable's AQL exports."""

import shlex
import subprocess
import sys
from pathlib import Path

build, out = (Path(arg).resolve() for arg in sys.argv[1:])
commands = subprocess.check_output(
    ["ninja", "-t", "commands", "bin/rad-kbench"], cwd=build, text=True
)
cc, ld = [
    shlex.split(line) for line in commands.splitlines() if "rad_kbench.cpp" in line
]
if ld[:2] != [":", "&&"] or ld[-2:] != ["&&", ":"]:
    raise SystemExit("unexpected link command")
ld = ld[2:-2]
obj = cc[cc.index("-o") + 1]
src = Path(cc[-1]).parent.parent
if (
    ld[ld.index("-o") + 1] != "bin/rad-kbench"
    or not (src / "core/device/aql.h").exists()
):
    raise SystemExit("unexpected rad-kbench build")
out.mkdir(exist_ok=True, parents=True)
compiler = cc.index("-MD")
args = cc[1:compiler] if Path(cc[0]).name == "bc-ccache" else cc[:compiler]
args += [
    f"-I{src}/core",
    "-o",
    str(out / "bench.o"),
    "-c",
    str(Path(__file__).with_name("bench.cpp")),
]
ld[ld.index("-o") + 1] = str(out / "bench")
ld[ld.index(obj)] = str(out / "bench.o")
subprocess.run(args, cwd=build, check=True)
subprocess.run(ld, cwd=build, check=True)
