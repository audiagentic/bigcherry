"""Shared helpers of the tests that pin a libr3d-bc row table to libr4d's own row descriptors (r4d_rows.cpp): extraction from the pinned libr4d
source into a JSON fixture, comparison of the owned table with the fixture, and the fixture-versus-source drift report."""
import difflib
import json
import os
import re
from pathlib import Path

from bigcherry.core import paths

SRC = Path(os.environ.get("BC_RADIANCE_SRC") or str(paths.REPO_ROOT / "vendor" / "radiance"))
R4D = SRC / "libr4d" / "r4d_rows.cpp"


def squash(text):
    return re.sub(r"\s+", "", text)


def r4d_constraints(src, array):
    """The constraint list of libr4d's `static const RadConstraint <array>[] = { ... };`, macro names unprefixed."""
    m = re.search(r"static const RadConstraint " + array + r"\[\] = \{(.*?)\n\};", src, re.S)
    assert m, array
    return squash(m.group(1)).replace("C_", "")


def bc_constraints(src, array):
    m = re.search(r"const RadConstraint " + array + r"\[\] = \{(.*?)\n\};", src, re.S)
    assert m, array
    return squash(m.group(1)).replace("RAD_C", "")


def r4d_row_tail(src, name):
    """(prio, constraints array, launch, scratch, layout, relayout, unrelayout) of libr4d's row `name`."""
    m = re.search(r'ROW_DEV_NOTUNE\("' + name + r'",.*?(R4D_PRIO_\w+),\s*(\w+),\s*(\w+),\s*(\w+),\s*(\w+),\s*(\w+),\s*nullptr,\s*(\w+)\)', src, re.S)
    assert m, name
    return m.groups()


def bc_row_tail(src, name):
    m = re.search(r'\{"' + name + r'",.*?(R4D_PRIO_\w+),\s*(\w+),\s*\(int\).*?nullptr,\s*0,\s*nullptr,\s*nullptr,\s*nullptr,\s*(\w+),\s*(\w+),\s*(\w+),\s*(\w+),\s*nullptr,\s*(\w+),', src, re.S)
    assert m, name
    prio, arr, launch, scratch, layout, relayout, unrelayout = m.groups()
    return prio, arr, launch, scratch, layout, relayout, unrelayout


def extract(src, array, rows):
    """What an owned table must reproduce, read from libr4d's r4d_rows.cpp text. `rows`: the libr4d row names."""
    stateful = re.search(r"kStateful\[\] = \{(.*?)\};", src, re.S).group(1)
    chained = re.search(r"kChained\[\] = \{(.*?)\};", src, re.S).group(1)
    return {
        "constraints": r4d_constraints(src, array),
        "rows": {n: list(r4d_row_tail(src, n)) for n in rows},
        "stateful_prefixes": re.findall(r'"([a-z0-9_]+)"', re.sub(r"//.*|/\*.*?\*/", "", stateful, flags=re.S)),
        "chained": [n for n in rows if f'"{n}"' in chained],
    }


def table_matches(case, rows_src, fx, bc_array, r4d_array, row_map):
    """Assert (on unittest case `case`) that the owned table `rows_src` reproduces the fixture `fx`; row_map: owned name -> libr4d name."""
    case.assertEqual(bc_constraints(rows_src, bc_array), fx["constraints"])
    for bc_name, r4d_name in row_map.items():
        prio, arr, launch, scratch, layout, relayout, unrelayout = bc_row_tail(rows_src, bc_name)
        r_prio, r_arr, r_launch, r_scratch, r_layout, r_relayout, r_unrelayout = fx["rows"][r4d_name]
        case.assertEqual((prio, launch, scratch, layout, relayout, unrelayout),
                         (r_prio, r_launch, r_scratch, r_layout, r_relayout, r_unrelayout), bc_name)
        case.assertEqual((r_arr, arr), (r4d_array, bc_array))


def drift_failure(want, have, refresh_cmd):
    diff = "\n".join(difflib.unified_diff(json.dumps(want, indent=1).splitlines(), json.dumps(have, indent=1).splitlines(),
                                         "fixture", "pinned libr4d", lineterm=""))
    return (f"libr4d's row descriptors changed: refresh the fixture from the new pin ({refresh_cmd}) and update the owned table to match.\n{diff}")
