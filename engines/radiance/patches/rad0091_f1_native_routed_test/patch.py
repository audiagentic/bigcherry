"""RUM19 F1: native host routed BF16 test, experimental only."""
from pathlib import Path
import re
from bigcherry.patcher import Edit, FilePatch

SOURCE = (Path(__file__).parent / "f1_native_routed_test.cpp.src").read_text(encoding="utf-8")
BEFORE = "set(RAD_TESTS_WHOLE_CORE shipped_plugins_test generator_lora_engine_test)"
AFTER = "set(RAD_TESTS_WHOLE_CORE shipped_plugins_test generator_lora_engine_test f1_native_routed_test)"
PATCHES = (
    FilePatch(path="tests/f1_native_routed_test.cpp", create=True, language="none",
              description="Bounded real native BF16 routed host execution", edits=(
        Edit(id="f1-native-test", anchor=r"\A", mode="insert_after", text=SOURCE,
             guard=r"\A" + re.escape(SOURCE) + r"\Z", expect_matches=1, max_span_lines=1,
             rationale="Dedicated new test; only the complete owned payload is an idempotent match"),
    )),
    FilePatch(path="tests/CMakeLists.txt", language="none",
              description="Use native whole-core test linkage and exports", edits=(
        Edit(id="f1-whole-core", anchor=re.escape(BEFORE), mode="replace", text=AFTER,
             guard=re.escape(AFTER), expect_matches=1, max_span_lines=1,
             rationale="Exact unique whole-core target list; refuse changed membership"),
    )),
)
