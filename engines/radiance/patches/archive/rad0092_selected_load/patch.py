"""RUM14 F2: bounded selected host loading through the core loader."""
import json
from pathlib import Path
import re
from bigcherry.patcher import Edit, FilePatch

DATA = json.loads((Path(__file__).parent / "edits.json").read_text(encoding="utf-8"))

def patches():
    for entry in DATA:
        edits = []
        for index, (before, after) in enumerate(entry["hunks"]):
            edits.append(Edit(
                id=f"f2-{entry['path'].replace('/', '-')}-{index}",
                anchor=re.escape(before) if before else r"\A",
                mode="replace" if before else "insert_after", text=after,
                guard=(r"\A" + re.escape(after) + r"\Z") if entry["create"] else re.escape(after),
                expect_matches=1, max_span_lines=max(1, before.count("\n") + 1),
                rationale="long-anchor: exact pinned loader/test hunk includes the entire replaced block and bounded context to reject internal drift or duplicate source shapes"))
        if entry["path"] == "tests/CMakeLists.txt":
            prefix = "set(RAD_TESTS_WHOLE_CORE shipped_plugins_test generator_lora_engine_test"
            edits.insert(0, Edit(
                id="f2-whole-core", anchor=re.escape(prefix) + r"(?=(?: f1_native_routed_test)?\))",
                mode="insert_after", text=" f2_selected_load_test",
                guard=re.escape(prefix + " f2_selected_load_test") + r"(?: f1_native_routed_test)?\)",
                expect_matches=1, max_span_lines=1,
                rationale="Pinned whole-core list, with or without the independent rad0091 F1 test"))
        yield FilePatch(path=entry["path"], create=entry["create"], language="none",
                        description="RUM14 F2 selected loader and host regression coverage", edits=tuple(edits))

PATCHES = tuple(patches())
