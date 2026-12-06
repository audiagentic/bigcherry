#!/usr/bin/env python3
"""Collect the kernel catalogue's data from rad-kbench sweep reports (RUM34); the document is rendered by
tools/docs/generate_kernel_catalog.py from the JSON this writes.

  kernel_catalog.py collect --out FILE --card ARCH=PROD_ARM:ALT_ARM,... --model LABEL=NAME [...] --reports DIR [--reports-arch ARCH=DIR]

Reports are DIR/<model label>-<arm label>.md as `kbench_sweep.py run` writes them. For each card architecture the production
arm is the library list the release configs use; the alternative arms are libraries that could serve the same ops. Per
model, op, shape class (the geometry without its row count) and row-count band the catalogue records the row each arm's
selection picks and its library, the time ratio of every alternative against production, and a link to nothing but data:
the report itself stays a lab output, so the ratio is the measured result.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbench_sweep as sweep  # noqa: E402

ROWS = re.compile(r"\b(?:M|q|q_len|rows|T)=\d+")
BAND = {(1, 1): "1", (2, 16): "2-16", (17, 64): "17-64", (65, 1 << 30): "65+"}
OURS = ("libr3", "libr2", "libr3d-bc", "libr4d-bc", "libr2d-bc", "libbciqr")


def band_of(geometry: str) -> str:
    n = sweep.row_count(geometry)
    return next(name for (lo, hi), name in BAND.items() if lo <= n <= hi)


def shape_of(geometry: str) -> str:
    return re.sub(r"\s+", " ", ROWS.sub("", geometry)).strip()


def table(report: Path) -> dict:
    """(op, shape, band) -> {"rows": {row: library}, "us": summed device us} for one report's Speed rows."""
    out: dict = defaultdict(lambda: {"rows": {}, "us": 0.0, "n": 0})
    us, kernel, _ = sweep.parse(report)
    for (op, geometry), value in us.items():
        library, _, row = kernel[(op, geometry)].partition(":")
        cell = out[(op, shape_of(geometry), band_of(geometry))]
        cell["rows"][row] = library
        cell["us"] += value
        cell["n"] += 1
    return out


def evidence(report: Path, dest: Path) -> str:
    """Write the report's Speed rows as a small TSV (op, library, row, geometry, device us); returns its repo-relative name."""
    us, kernel, _ = sweep.parse(report)
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines = ["op\tlibrary\trow\tgeometry\tdevice_us"]
    for (op, geometry), value in sorted(us.items()):
        library, _, row = kernel[(op, geometry)].partition(":")
        lines.append(f"{op}\t{library}\t{row}\t{geometry}\t{value}")
    dest.write_text("\n".join(lines) + "\n")
    return dest.name


def collect(args) -> dict:
    models = []
    gaps = []
    for spec in args.model:
        label, _, name = spec.partition("=")
        entry = {"name": name, "cards": {}}
        for card in args.card:
            arch, _, arms = card.partition("=")
            prod, *alts = arms.split(":")
            rep = Path(args.reports[arch]) if arch in args.reports else None
            main = rep / f"{label}-{prod}.md" if rep else None
            if not main or not main.is_file():
                gaps.append({"model": name, "card": arch, "why": f"no report for the production arm {prod}"})
                continue
            base = table(main)
            names = {arm: evidence(rep / f"{label}-{arm}.md", args.evidence / f"{arch}-{label}-{arm}.tsv")
                     for arm in [prod, *alts] if (rep / f"{label}-{arm}.md").is_file()}
            alt_tables = {a: table(rep / f"{label}-{a}.md") for a in alts if (rep / f"{label}-{a}.md").is_file()}
            rows = []
            for key in sorted(base):
                op, shape, band = key
                cell = base[key]
                row = ", ".join(sorted(cell["rows"]))
                library = ", ".join(sorted(set(cell["rows"].values())))
                alt = []
                for arm, t in alt_tables.items():
                    if key in t and t[key]["n"] == cell["n"]:
                        alt.append({"arm": arm, "row": ", ".join(sorted(t[key]["rows"])),
                                    "library": ", ".join(sorted(set(t[key]["rows"].values()))),
                                    "ratio": round(t[key]["us"] / cell["us"], 3) if cell["us"] else None})
                rows.append({"evidence": [names[a] for a in (prod, *alt_tables) if a in names], "op": op, "shape": shape, "band": band, "row": row, "library": library,
                             "origin": "ours" if all(lib in OURS for lib in cell["rows"].values()) else "upstream",
                             "us": round(cell["us"], 1), "alternatives": alt})
            entry["cards"][arch] = rows
        models.append(entry)
    return {"schema": 1, "models": models, "gaps": gaps}


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["collect"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--card", action="append", required=True, metavar="ARCH=PROD:ALT:ALT")
    p.add_argument("--model", action="append", required=True, metavar="LABEL=NAME")
    p.add_argument("--reports-arch", action="append", required=True, metavar="ARCH=DIR")
    p.add_argument("--evidence", required=True, type=Path, help="directory that receives the per-arm TSVs")
    p.add_argument("--extra-gap", action="append", default=[], metavar="MODEL|WHY")
    args = p.parse_args(argv)
    args.reports = dict(s.split("=", 1) for s in args.reports_arch)
    kept = [g for g in json.loads(args.out.read_text())["gaps"] if not g["card"]] if args.out.is_file() else []
    data = collect(args)
    data["gaps"] += kept
    data["gaps"] += [{"model": g.split("|", 1)[0], "card": "", "why": g.split("|", 1)[1]} for g in args.extra_gap]
    args.out.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
