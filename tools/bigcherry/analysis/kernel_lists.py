"""Hold the composed kernel list (engines/radiance/archs.yaml engine-plugins, KSR05) against the list each layout states.

The engine takes the first library of the list that has a matching row, and passes over a library without code for the
card. So a card chooses the same row for every shape when, per op and domain, the rows of the two lists come in the same
order. A layout where they do not is named in kernel_lists_keep.txt; an op the composed list newly offers is allowed only when
it is in OPTION_GATED (no start asks for it without the option).

    python -m bigcherry.analysis.kernel_lists <build>/radiance_home

It reads the row tables of the built libraries. No card, model or engine run is needed.
"""
from __future__ import annotations

import argparse
import collections
import ctypes
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from bigcherry import serving_layouts
from bigcherry.core import paths

# Ops of the coupled drafting: the sampler declares them only under --draft-coupling (sample/sampler.cpp).
OPTION_GATED = {"mtp_couple_propose", "mtp_couple_verify", "mtp_trav_verify", "dflash_couple_propose"}
KEEP_FILE = Path(__file__).with_name("kernel_lists_keep.txt")   # the layouts whose stated list differs, and why
NOT_BUILT = {"libr3d-exp"}  # experiment libraries: no release or lane build has them
DOMAIN_DEVICE = 0


class _Row(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char_p), ("op", ctypes.c_char_p), ("family", ctypes.c_char_p), ("computes", ctypes.c_char_p),
                ("shape", ctypes.c_char_p), ("dtypes", ctypes.c_char_p), ("domain", ctypes.c_int)]


def provide_engine_symbols(home: Path, scratch: Path) -> None:
    """The helper host libraries take a few symbols from the engine executable. Reading row tables calls none of them."""
    names: set[str] = set()
    for lib in (home / "helpers").glob("*.so"):
        out = subprocess.run(["nm", "-D", "--undefined-only", str(lib)], capture_output=True, text=True, check=True).stdout
        names.update(line.split()[-1].split("@")[0] for line in out.splitlines() if line.split()[-1].startswith("rad_"))
    if not names:
        return
    source = scratch / "stub.c"
    source.write_text("".join(f"void {name}(void) {{}}\n" for name in sorted(names)), encoding="utf-8")
    subprocess.run([os.environ.get("RADIANCE_HOST_CC") or "cc", "-shared", "-fPIC", "-o", str(scratch / "stub.so"), str(source)], check=True)
    ctypes.CDLL(str(scratch / "stub.so"), mode=ctypes.RTLD_GLOBAL)


def read_library(path: Path) -> tuple[list[tuple[str, str, int]], set[str]]:
    """((op, row name, domain), ...) and the card targets whose code the library carries."""
    lib = ctypes.CDLL(str(path), mode=os.RTLD_LAZY)
    lib.rad_kernel_count.restype = ctypes.c_int
    lib.rad_kernel_at.restype = ctypes.POINTER(_Row)
    lib.rad_kernel_at.argtypes = [ctypes.c_int]
    rows = [(r.op.decode(), r.name.decode(), r.domain) for r in (lib.rad_kernel_at(i)[0] for i in range(lib.rad_kernel_count()))]
    return rows, {m.decode() for m in re.findall(rb"amdhsa--(gfx[0-9a-f]+)", path.read_bytes())}


def card_rows(kernels: list[str], card: str, libraries: dict) -> dict:
    """(op, domain) -> the rows one card would try, in order. A host row is its reference name: every library that
    registers it registers the same twin."""
    out: dict = collections.defaultdict(list)
    for stem in kernels:
        rows, targets = libraries[stem]
        for op, name, domain in rows:
            if domain != DOMAIN_DEVICE:
                if name not in out[(op, domain)]:
                    out[(op, domain)].append(name)
            elif card in targets:
                out[(op, domain)].append((stem, name))
    return dict(out)


def composed_list(layout: dict, archs: dict) -> list[str]:
    """The list bc-serve composes for a layout without server.kernels (serving.cpp, the engine kernel projection)."""
    ranks = layout["x-bigcherry"]["ranks"]
    cards = list(dict.fromkeys(r["arch"] for r in ranks))
    stem = lambda name: name.removesuffix(".so")  # noqa: E731
    out = [stem(archs[c]["exchange"]) for c in cards] if sum(r.get("count", 1) for r in ranks) > 1 else []
    out += [stem(p) for c in cards for p in archs[c]["engine-plugins"]]
    if layout["x-bigcherry"].get("helpers"):
        out += [stem(archs[c]["mailbox"]) for c in cards]
    return list(dict.fromkeys(out + ["libref"]))


def stated_list(layout: dict) -> list[str]:
    """The list the layout states, with the exchange libraries bc-serve puts in front of two or more ranks."""
    stated = layout["server"]["kernels"].split(",")
    exchanges = ["libexchange_gfx11", "libexchange"]
    if sum(r.get("count", 1) for r in layout["x-bigcherry"]["ranks"]) >= 2 and not set(exchanges) & set(stated):
        stated = exchanges + stated
    return stated


def differences(layout: dict, archs: dict, libraries: dict) -> list[str]:
    """What the composed list would change for a layout: "card op", and for a newly offered op "card op (new)"."""
    out = []
    for card in dict.fromkeys(r["arch"] for r in layout["x-bigcherry"]["ranks"]):
        before = card_rows(stated_list(layout), card, libraries)
        after = card_rows(composed_list(layout, archs), card, libraries)
        for op, domain in sorted(set(before) | set(after)):
            if before.get((op, domain)) == after.get((op, domain)):
                continue
            if (op, domain) not in before and op in OPTION_GATED:
                continue
            out.append(f"{card} {op}" + ("" if (op, domain) in before else " (new)"))
    return list(dict.fromkeys(out))


def keeps_its_list() -> set[str]:
    lines = (line.strip() for line in KEEP_FILE.read_text(encoding="utf-8").splitlines())
    return {line for line in lines if line and not line.startswith("#")}


def check(home: Path, root: Path = paths.REPO_ROOT) -> list[str]:
    archs = yaml.safe_load((root / "engines/radiance/archs.yaml").read_text(encoding="utf-8"))["arch"]
    layouts = {p.stem: yaml.safe_load(p.read_text(encoding="utf-8")) for p in serving_layouts.layout_files(root)}
    wanted = {k for d in layouts.values() for k in stated_list(d) + composed_list(d, archs)}
    with tempfile.TemporaryDirectory(dir=home.parent) as scratch:
        provide_engine_symbols(home, Path(scratch))
        missing = sorted(k for k in wanted - NOT_BUILT if not (home / "kernels" / f"{k}.so").is_file())
        if missing:
            return [f"not built: {', '.join(missing)}"]
        libraries = {k: read_library(home / "kernels" / f"{k}.so") if (home / "kernels" / f"{k}.so").is_file() else ([], set())
                     for k in wanted}
    keep, problems = keeps_its_list(), []
    for name, layout in layouts.items():
        diff = differences(layout, archs, libraries)
        if diff and name not in keep:
            problems.append(f"{name}: the composed list differs from server.kernels for {len(diff)} ops: {', '.join(diff[:6])}")
        elif not diff and name in keep:
            problems.append(f"{name}: compares equal now; take it out of {KEEP_FILE.name}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("radiance_home", type=Path)
    problems = check(parser.parse_args(argv).radiance_home.resolve())
    for line in problems:
        print(line, file=sys.stderr)
    if not problems:
        print("kernel lists: every layout not named in kernel_lists_keep.txt chooses the same rows with the composed list")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
