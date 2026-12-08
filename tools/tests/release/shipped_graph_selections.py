"""The bands each shipped configuration's graph selects from the gfx1100 dense library, which the reach of libr3d-bc's own rows is derived from.

fixtures/shipped_graph_selections.json holds, per configuration, every op band with its geometry, M span and row, captured from a graph the engine exported
(/graph) while serving it. The checked-in entries were captured from libr3 (before RCS29 removed it), so they name libr3's rows; a refreshed entry names
libr3d-bc's.

  python tools/tests/release/shipped_graph_selections.py --config qwen4-tp2-xtx-iq4r --graph GRAPH.json     # (re)writes that configuration's entry
"""
import argparse
import json
import re
from pathlib import Path

FIXTURE = Path(__file__).parent / "fixtures" / "shipped_graph_selections.json"


def span_bounds(span):
    """(variable, lo, hi) of a band's span over its ranged variable (M, q_len, numel, T ...): 'M <= 8' is ('M', 1, 8), 'q_len in (8, 12]' is ('q_len', 9, 12); None for any other
    form ('any shape': the extractor then uses ('M', 1, 1), a band with no ranged variable)."""
    m = re.fullmatch(r"(\w+) <= (\d+)", span)
    if m:
        return m.group(1), 1, int(m.group(2))
    m = re.fullmatch(r"(\w+) in \((\d+), (\d+)\]", span)
    return (m.group(1), int(m.group(2)) + 1, int(m.group(3))) if m else None


def extract(graph):
    """The libr3d-bc-selected device bands of a graph export, de-duplicated and sorted."""
    seen = set()
    for op in graph["ops"]:
        for band in op["bands"]:
            dev = band.get("device") or {}
            if dev.get("plugin") != "libr3d-bc":
                continue
            bounds = span_bounds(band["span"])
            geometry = op["geometry"] if isinstance(op["geometry"], str) else ""
            seen.add((op["op"], geometry, band["span"], *(bounds or ("M", 1, 1)), dev["kernel"]))
    return [dict(zip(("op", "geometry", "span", "var", "lo", "hi", "kernel"), t)) for t in sorted(seen)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--graph", required=True)
    a = ap.parse_args()
    data = json.loads(FIXTURE.read_text(encoding="utf-8")) if FIXTURE.is_file() else {}
    data[a.config] = extract(json.loads(Path(a.graph).read_text(encoding="utf-8")))
    FIXTURE.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{a.config}: {len(data[a.config])} selected bands")


if __name__ == "__main__":
    main()
