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
        "- **planned**: a graphed configuration selects it; the named slice moves it. The three graphs are "
        + ", ".join(f"`{c}`" for c in table["configs_checked"]) + ".",
        "- **host-pending**: a host collective row a graphed configuration selects; moves with the collectives slice.",
        "- **dropped**: no graph of those configurations selects it. The classification is the family's, not the row's:",
        "  `likely-reuse` (a configuration or model that returns would select it) or `useless` (no served or planned model).",
        "",
        "The dropped count is PROVISIONAL until the S13 audit covers every shipped configuration. A dropped row is only dropped for good after the S13 migration audit: every shipped configuration is graphed with libr3d-bc",
        "ahead and libr3 present against libr3 alone, and a configuration that selects a dropped row is a blocker (the row moves).",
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
    order = [k for k in sorted(by_group) if k[0] != "dropped"] + [k for k in sorted(by_group) if k[0] == "dropped"]
    for state, group in order:
        names = sorted(by_group[(state, group)])
        info = groups[group]
        title = f"{state}: {group}" + (f" ({info['class']})" if info["class"] != "-" else "")
        checked = "" if state != "dropped" else " Configs checked so far: " + ", ".join(f"`{c}`" for c in table["configs_checked"]) + " (S13 widens this to every shipped config)."
        out += [f"## {title}", "", f"{info['reason']}. {len(names)} rows.{checked}", ""]
        if state != "moved":
            out += [", ".join(f"`{n}`" for n in names), ""]
    return "\n".join(out)


if __name__ == "__main__":
    DOC.write_text(render(load()), encoding="utf-8")
