"""KAB06: opt-in exact-byte native fixture replay and guarded frozen timing.

Owns KFB1, native replay callsites, selected-plane helpers and narrow host tests.
Pinned ABI46; selected only by experiment.h13-fixture-bridge. Numerical oracle
admission and hardware qualification remain independent H13 pilot gates.
"""
from pathlib import Path

import re
import json

from bigcherry.patcher import Edit, FilePatch

KFB_H = (Path(__file__).parent / "kfbridge.h.src").read_text(encoding="utf-8")
KFB_CPP = (Path(__file__).parent / "kfbridge.cpp.src").read_text(encoding="utf-8")
KFB_TEST = (Path(__file__).parent / "kfbridge_host_test.cpp.src").read_text(encoding="utf-8")

CMK_LIST_BEFORE = "set(RAD_TESTS_WITH_IFACE tools_test)"
CMK_LIST_AFTER = (
    "set(RAD_TESTS_WITH_IFACE tools_test)\n"
    "\n"
    "# kfbridge_host_test tests tools/kfbridge.cpp (the KFB1 exact-byte bridge payload, KAB06):\n"
    "# the mirrored writer/reader, the section digests, the fixed-cell semantics and the guarded\n"
    "# export. It compiles the module in and links nothing else -- kfbridge.cpp needs only the ABI\n"
    "# headers -- so the case runs wherever a C++ compiler runs. # BC_KAB06_KFBRIDGE_TEST_LIST\n"
    "set(RAD_TESTS_WITH_KFBRIDGE kfbridge_host_test)"
)

CMK_BRANCH_BEFORE = "  elseif(n IN_LIST RAD_TESTS_WITH_R4D_HOST)"
CMK_BRANCH_AFTER = (
    "  elseif(n IN_LIST RAD_TESTS_WITH_KFBRIDGE)\n"
    "    # KAB06: the KFB1 payload links no core, no plugin and no device; the generic block below\n"
    "    # still gives it the core/abi include roots the module's headers walk.\n"
    "    add_executable(${n} ${t} ${CMAKE_SOURCE_DIR}/tools/kfbridge.cpp)\n"
    "    target_include_directories(${n} PRIVATE ${CMAKE_SOURCE_DIR}/tools)\n"
    "  # BC_KAB06_KFBRIDGE_TEST_BUILD\n"
)

# The line's trailing comment is noise in the cmake dialect, so the anchor spans to the line end
# and the replacement restates the whole line.
CMK_BUDGET_ANCHOR = r"set\(RAD_TEST_CPU_BUDGET_museglimmer_test 10\)[^\n]*"
CMK_BUDGET_TEXT = (
    "set(RAD_TEST_CPU_BUDGET_museglimmer_test 10)  # Muse Glimmer's trunk and tower graphs and steps: ~2 s built by GCC 14\n"
    "set(RAD_TEST_CPU_BUDGET_kfbridge_host_test 30)  # ~50 single-field corruptions, each re-validated over the cell's ~17 MiB payload: ~8 s CPU observed # BC_KAB06_KFBRIDGE_TEST_BUDGET"
)


def _create(path: str, source: str, edit_id: str, description: str) -> FilePatch:
    return FilePatch(path=path, create=True, language="none", description=description, edits=(
        Edit(id=edit_id, anchor=r"\A", mode="insert_after", text=source,
             guard=r"\A" + re.escape(source) + r"\Z", expect_matches=1, max_span_lines=1,
             rationale="Dedicated new file; only the complete owned payload is an idempotent match"),
    ))


PATCHES = (
    _create("tools/kfbridge.h", KFB_H, "kfb-h",
            "KAB06: the KFB1 bridge payload's contract (header)"),
    _create("tools/kfbridge.cpp", KFB_CPP, "kfb-cpp",
            "KAB06: the KFB1 bridge payload's mirrored writer/reader and guarded export"),
    _create("tests/kfbridge_host_test.cpp", KFB_TEST, "kfb-test",
            "KAB06: the host behaviour of the KFB1 payload (roundtrip and refusals)"),
    FilePatch(path="tests/CMakeLists.txt", language="cmake",
              description="KAB06: build and register the KFB1 host test", edits=(
        Edit(id="kfb-cmk-list", anchor=re.escape(CMK_LIST_BEFORE), mode="replace",
             text=CMK_LIST_AFTER, guard=re.escape("BC_KAB06_KFBRIDGE_TEST_LIST"),
             expect_matches=1, max_span_lines=1,
             rationale="The unique WITH_IFACE list line: add the KFB1 test's membership beside it"),
        Edit(id="kfb-cmk-branch", anchor=re.escape(CMK_BRANCH_BEFORE), mode="insert_before",
             text=CMK_BRANCH_AFTER, guard=re.escape("BC_KAB06_KFBRIDGE_TEST_BUILD"),
             expect_matches=1, max_span_lines=1,
             rationale="The unique R4D_HOST branch: the KFB1 target compiles before it, linking nothing"),
        Edit(id="kfb-cmk-budget", anchor=CMK_BUDGET_ANCHOR, mode="replace",
             text=CMK_BUDGET_TEXT, guard=re.escape("BC_KAB06_KFBRIDGE_TEST_BUDGET"),
             expect_matches=1, max_span_lines=1,
             rationale="The per-binary CPU budgets: the corruption matrix re-hashes the cell's payload per case"),
    )),
)

# Reviewed native replay/timer callsites, composed from exact pinned source in disposable scratch.
# Keep these edits in the same managed owner as the payload and opt-in experiment.
def _replay_patches():
    records = json.loads((Path(__file__).parent / "replay-edits.json").read_text())
    for record in records:
        yield FilePatch(path=record["path"], language="none",
                        description="KAB06: exact-byte checked replay and guarded frozen timing",
                        edits=tuple(Edit(id=f"kfb-replay-{i}", anchor=re.escape(e["before"]),
                                         mode="replace", text=e["after"], guard=re.escape(e["after"]),
                                         expect_matches=1, max_span_lines=e["before"].count("\n")+1,
                                         rationale="long-anchor: Exact pinned owner callsite; preserve ordinary replay")
                                    for i, e in enumerate(record["edits"])))

PATCHES += (
    _create("tools/kfbridge_replay.h", (Path(__file__).parent / "kfbridge_replay.h.src").read_text(),
            "kfb-replay-h", "KAB06: shared native replay admission and selected-plane helpers"),
    FilePatch(path="tools/CMakeLists.txt", language="cmake",
              description="KAB06: link bridge owner into rad-kbench", edits=(
        Edit(id="kfb-link", anchor=re.escape("target_sources(rad-kbench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/kbench_timer.cpp)"),
             mode="replace", text="target_sources(rad-kbench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/kbench_timer.cpp ${CMAKE_CURRENT_SOURCE_DIR}/kfbridge.cpp)",
             guard=re.escape("${CMAKE_CURRENT_SOURCE_DIR}/kbench_timer.cpp ${CMAKE_CURRENT_SOURCE_DIR}/kfbridge.cpp"),
             expect_matches=1, max_span_lines=1, rationale="The existing native tool owns replay"),
    )),
) + tuple(_replay_patches())
