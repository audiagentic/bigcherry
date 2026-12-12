"""RUM32 D3-0: which rows of a libr3d-bc build the shipped graphs can reach, and whether pristine libr3d covers the same bands.

Card-free: both plugins' registered rows are read with their constraints (tools/tests/release/built_rows.py) and checked against the recorded bands of
fixtures/shipped_graph_selections.json and the helper selections. "Covers" means a row CAN serve the band (constraints only, no priority and no library order).
Usage: python tools/lab/radiance/d3_coverage.py LIBR3D_BC_SO LIBR3D_SO [--json OUT]
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from tools.tests.release import built_rows as cov  # noqa: E402
from tools.tests.release import shipped_graph_selections as sel  # noqa: E402


def matrix(bc_so, r3d_so):
    bc, r3d = cov.load_rows(bc_so), cov.load_rows(r3d_so)
    graphs = json.loads(sel.FIXTURE.read_text(encoding="utf-8"))
    helpers = json.loads(cov.HELPERS.read_text(encoding="utf-8"))
    r3d_ops = {op for _, op, _ in r3d}
    rows = {name: {"op": op, "configs": defaultdict(lambda: [0, 0]), "helper_configs": []} for name, op, _ in bc}
    uncovered = defaultdict(set)   # a band that no libr3d row covers: op -> configs
    for config, bands in graphs.items():
        for band in bands:
            mine, theirs = cov.covering_rows(bc, band), cov.covering_rows(r3d, band)
            for name in mine:
                rows[name]["configs"][config][0] += 1
                rows[name]["configs"][config][1] += bool(theirs)
            if not theirs and mine:
                uncovered[band["op"]].add(config)
    for config, names in helpers.items():
        for name, row in rows.items():
            if row["op"] in names or name in names or (name.endswith("_bc") and name[:-3] in names):
                row["helper_configs"].append(config)
    out = []
    for name, row in sorted(rows.items(), key=lambda kv: (kv[1]["op"], kv[0])):
        bands = sum(v[0] for v in row["configs"].values())
        pristine = sum(v[1] for v in row["configs"].values())
        out.append({"row": name, "op": row["op"], "libr3d_has_op": row["op"] in r3d_ops, "graph_bands": bands, "bands_libr3d_also_covers": pristine,
                    "configs": sorted(row["configs"]), "helper_configs": sorted(row["helper_configs"])})
    return {"rows": out, "uncovered_by_libr3d": {op: sorted(c) for op, c in sorted(uncovered.items())}, "bc_rows": len(bc), "libr3d_rows": len(r3d)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bc_so")
    p.add_argument("r3d_so")
    p.add_argument("--json")
    a = p.parse_args()
    m = matrix(a.bc_so, a.r3d_so)
    if a.json:
        Path(a.json).write_text(json.dumps(m, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"libr3d-bc {m['bc_rows']} rows, libr3d {m['libr3d_rows']} rows")
    for r in m["rows"]:
        print(f"{r['row']:52} {r['op']:34} libr3d_op={int(r['libr3d_has_op'])} bands={r['graph_bands']:4} also_libr3d={r['bands_libr3d_also_covers']:4} cfgs={len(r['configs'])} helpers={len(r['helper_configs'])}")


if __name__ == "__main__":
    main()
