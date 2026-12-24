"""List the lines of an upstream diff that change how fast kernels launch or run (RUM60 step 3).

    python -m bigcherry.analysis.upstream_speed_scan MIRROR.git OLD_TAG NEW_TAG

It reads the diff only: a finding is a place to measure, not a measured loss.
"""

from __future__ import annotations

import re
import subprocess
import sys

# what cost speed in an earlier bump -> the line pattern that shows it
PATTERNS = {
    "waves per EU": r"waves_per_eu",
    "load hint": r"__builtin_nontemporal|__builtin_prefetch|amdgpu\.(?:non|invariant)|\bvolatile\b.*\bload\b",
    "launch occupancy": r"amdgpu_flat_work_group|occupancy|groups?_per_wave|SetKernelMaxWorkgroup",
    "launch order": r"chain_(?:wait|done|probe)|\bunchained\b|wait_prior|barrier_bit|AQL_BARRIER",
}
KERNEL = re.compile(r"__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s*)?(?!__launch_bounds__)([A-Za-z_]\w*)")
# a named number that decides which path runs
NUMBER = re.compile(r"^\s*(?:static\s+)?(?:inline\s+)?(?:constexpr\s+[\w:]+\s+|#define\s+|(?:const\s+)?int\s+)"
                    r"([A-Za-z_]*(?:MIN|MAX|THRESH|ROWS|CUTOFF|BELOW|ABOVE|[Mm]in|[Mm]ax|[Tt]hresh|[Cc]utoff)\w*)\b\s*=?\s*"
                    r"([0-9][\w.'*+ <-]*)")
SOURCE = (".hip", ".cpp", ".h", ".inc", ".hpp")


def parse(diff: str):
    """(file, sign, line) of every changed source line outside tests and generated pages."""
    path = None
    for raw in diff.splitlines():
        if raw.startswith("+++ "):
            path = raw[6:]
        elif raw.startswith(("--- ", "diff ", "index ", "@@")):
            continue
        elif raw[:1] in "+-" and path and path.endswith(SOURCE):
            if not path.startswith(("tests/", "docs/")) and not path.endswith("dashboard_page.h"):
                yield path, raw[0], raw[1:]


def scan(diff: str) -> dict:
    hits: dict[str, dict[str, list[str]]] = {name: {} for name in PATTERNS}
    kernels = {"+": set(), "-": set()}
    numbers: dict[tuple[str, str], dict[str, list[str]]] = {}
    for path, sign, line in parse(diff):
        code = line.strip()
        if not code or code.startswith("//"):
            continue
        for name, pattern in PATTERNS.items():
            if re.search(pattern, code):
                hits[name].setdefault(path, []).append(sign + code[:160])
        kernels[sign].update((path, name) for name in KERNEL.findall(code))
        if match := NUMBER.match(line):
            numbers.setdefault((path, match[1]), {"+": [], "-": []})[sign].append(match[2].strip())
    changed = {key: (v["-"], v["+"]) for key, v in numbers.items() if v["-"] != v["+"]}
    return {"hits": hits, "new_kernels": sorted(kernels["+"] - kernels["-"]),
            "gone_kernels": sorted(kernels["-"] - kernels["+"]), "numbers": changed}


def report(found: dict) -> str:
    out = []
    for name, files in found["hits"].items():
        out += [f"## {name}: {sum(map(len, files.values()))} lines in {len(files)} files", ""]
        for path, lines in sorted(files.items()):
            out += [f"`{path}`", "", "```", *lines[:12], *([f"... {len(lines) - 12} more"] if len(lines) > 12 else []),
                    "```", ""]
    out += [f"## Named numbers that changed: {len(found['numbers'])}", "", "| File | Name | Before | After |",
            "|---|---|---|---|"]
    out += [f"| {p} | `{n}` | {', '.join(a) or '-'} | {', '.join(b) or '-'} |"
            for (p, n), (a, b) in sorted(found["numbers"].items())]
    for title, key in (("New", "new_kernels"), ("Removed or renamed", "gone_kernels")):
        out += ["", f"## {title} kernels: {len(found[key])}", ""]
        out += [f"- `{name}` ({path})" for path, name in found[key]]
    return "\n".join(out) + "\n"


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    mirror, old, new = argv
    diff = subprocess.run(["git", "-C", mirror, "diff", "-U0", "--no-color", old, new], check=True,
                          capture_output=True, text=True, errors="replace").stdout
    print(f"# Speed-relevant lines, {old} to {new}\n")
    print(report(scan(diff)), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
