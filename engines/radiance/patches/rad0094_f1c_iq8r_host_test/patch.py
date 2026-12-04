"""RUM19 F1C: native quantised IQ8R host test, experimental only."""
from pathlib import Path
import re
from bigcherry.patcher import Edit, FilePatch

SOURCE = (Path(__file__).parent / "f1c_iq8r_test.cpp.src").read_text(encoding="utf-8")
BEFORE = "set(RAD_TESTS_WHOLE_CORE shipped_plugins_test generator_lora_engine_test)"
# Keep the original list intact: F2 may already have registered its test
# there. Append the native F1C target through ordinary CMake list composition.
APPEND = "\nlist(APPEND RAD_TESTS_WHOLE_CORE f1c_iq8r_test)"
AFTER = BEFORE + APPEND
ANCHOR = re.escape(BEFORE[:-1]) + r"(?: f2_selected_load_test)?(?: f1_native_routed_test)?\)"
GUARD = ANCHOR + re.escape(APPEND)
PATCHES = (
    FilePatch(path="tests/f1c_iq8r_test.cpp", create=True, language="none",
              description="Bounded real native IQ8R routed host execution", edits=(
        Edit(id="f1c-iq8r-test", anchor=r"\A", mode="insert_after", text=SOURCE,
             guard=r"\A" + re.escape(SOURCE) + r"\Z", expect_matches=1, max_span_lines=1,
             rationale="Dedicated new test; only the complete owned payload is an idempotent match"),
    )),
    FilePatch(path="tests/CMakeLists.txt", language="none",
              description="Use native whole-core test linkage and exports", edits=(
        Edit(id="f1c-whole-core", anchor=ANCHOR, mode="insert_after", text=APPEND,
             guard=GUARD, expect_matches=1, max_span_lines=1,
             rationale="Append to the existing native test list, including independently registered F2/F1 targets; refuse unknown membership"),
    )),
)
