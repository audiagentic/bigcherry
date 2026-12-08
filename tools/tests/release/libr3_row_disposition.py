"""The libr3 row disposition table: every row of libr3's registry is moved, planned, host-pending or dropped.

fixtures/libr3_row_disposition.json is the checked-in table (RCS29); this module loads it and renders
docs/design/radiance-libr3-row-disposition.md from it. `python -m tools.tests.release.libr3_row_disposition` rewrites the document.
"""
import collections
import json
from pathlib import Path

HERE = Path(__file__).parent
FIXTURE = HERE / "fixtures" / "libr3_row_disposition.json"
DOC = HERE.parents[2] / "docs" / "design" / "radiance-libr3-row-disposition.md"
STATES = ("moved", "planned", "host-pending", "dropped")


def load():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def render(table):
    rows, groups = table["rows"], table["groups"]
    by_group = collections.defaultdict(list)
    for name, (state, group) in rows.items():
        by_group[(state, group)].append(name)
    count = collections.Counter(state for state, _ in rows.values())
    out = [
        "# libr3 row disposition (RCS29)",
        "",
        "Generated from `tools/tests/release/fixtures/libr3_row_disposition.json` by",
        "`python -m tools.tests.release.libr3_row_disposition`; `test_libr3_row_disposition` fails when this file is stale, when a",
        "row of the built libr3 is missing from the table, or when the table names a row libr3 does not have.",
        "",
        f"libr3 registers {len(rows)} rows. Every one is exactly one of: moved ({count['moved']}), planned ({count['planned']}),",
        f"host-pending ({count['host-pending']}) or dropped ({count['dropped']}).",
        "",
        "- **moved**: its twin (the name, or the name with `_bc`) is a libr3d-bc row.",
        "- **planned**: a graphed configuration selects it; the named slice moves it.",
        "- **host-pending**: a host collective row a graphed configuration selects; moves with the collectives slice.",
        "- **dropped**: neither a graph of a configuration that loads libr3 (" + str(len(table["configs_checked"])) + " graphed, listed below) nor a recorded gfx1100 helper start selects it.",
        "  The classification is the family's, not the row's: `likely-reuse` (a configuration or model that returns would select it) or `useless` (no served or planned model).",
        "",
        "A row is dropped on that evidence only, never on a reading of formats or names: `fixtures/shipped_graph_selections.json` holds every band each graph selects from",
        "libr3 and `fixtures/shipped_helper_selections.json` what the helpers asked for; `test_libr3_selection_coverage` fails when either names a dropped or uncovered row.",
        "",
        "Graphed: " + ", ".join(f"`{c}`" for c in table["configs_checked"]) + ".",
        "",
        "## Restore point",
        "",
        f"Before libr3 is removed (S14) an annotated tag `{table['restore_tag']}` is put on the last commit that contains libr3.",
        "It is created and pushed as a tag at S14, not before. No archive copy is kept in the tree. To bring a dropped row back: check the tag out into a worktree, build its libr3",
        "component (`engines/radiance/components/libr3`), find the row by name in the libr4d unit that registers it, and move it",
        "into libr3d-bc the way the moved rows were moved (class A: the shim and prelude carry it, no source fork; class B only",
        "for a statement rewrite). Add the row to `EXPECTED_ROWS` and to this table as moved in the same change.",
        "",
    ]
    accepted = table.get("accepted_differences", {})
    if accepted:
        out += ["## Accepted output differences", ""]
        out += [f"- `{name}`: {why}" for name, why in sorted(accepted.items())]
        out += [""]
    order = [k for k in sorted(by_group) if k[0] != "dropped"] + [k for k in sorted(by_group) if k[0] == "dropped"]
    for state, group in order:
        names = sorted(by_group[(state, group)])
        info = groups[group]
        title = f"{state}: {group}" + (f" ({info['class']})" if info["class"] != "-" else "")
        out += [f"## {title}", "", f"{info['reason']}. {len(names)} rows.", ""]
        if state != "moved":
            out += [", ".join(f"`{n}`" for n in names), ""]
    return "\n".join(out)


if __name__ == "__main__":
    DOC.write_text(render(load()), encoding="utf-8")
