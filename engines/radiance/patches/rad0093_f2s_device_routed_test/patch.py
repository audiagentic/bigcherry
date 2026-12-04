"""RUM19 F2s: native device routed BF16 regression, experimental only."""
from pathlib import Path
import re
from bigcherry.patcher import Edit, FilePatch

SOURCE = (Path(__file__).parent / "f2s_device_routed_test.cpp.src").read_text(encoding="utf-8")
BEFORE = 'file(GLOB RAD_TESTS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*_test.cpp)'
AFTER = 'list(APPEND RAD_TESTS_WHOLE_CORE f2s_device_routed_test)\nfile(GLOB RAD_TESTS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*_test.cpp)'
REGISTRATION = '\n# F2s is a leased device spike, never part of the host fast tier.\nadd_dependencies(f2s_device_routed_test libref libavx)\nif(TARGET libr3d)\n  add_dependencies(f2s_device_routed_test libr3d)\nendif()\nif(TARGET libr4d)\n  add_dependencies(f2s_device_routed_test libr4d)\nendif()\nset_tests_properties(f2s_device_routed_test PROPERTIES\n  LABELS gpu RESOURCE_LOCK card SKIP_RETURN_CODE 77 TIMEOUT 720\n  ENVIRONMENT "RADIANCE_HOME=${RAD_PLUGIN_OUT};OMP_WAIT_POLICY=passive;OMP_NUM_THREADS=2;RAD_TEST_STRICT=1")\n\n'
# Existing experimental F2s composition owns the separate libr3d correction.
# Deployed libr3/libr2 use libr4d's already view-derived M, not this launcher.
GATHER_BEFORE = '''    const long long M = r3d_geti_or(a, "M", 0), n = r3d_geti_or(a, "n", 0),
                    top_k = r3d_geti_or(a, "top_k", 0);
    if (M <= 0 || n <= 0 || top_k <= 0) return R3D_NO(RAD_E_SHAPE);
    if (top_k > kGatherSlots) return R3D_NO(RAD_E_SHAPE);   // the LDS-cached form only
'''
GATHER_AFTER = (Path(__file__).parent / "gather_view_bounds.cpp.src").read_text(encoding="utf-8")
PATCHES = (
    FilePatch(path="libr3d/r3d_moe_gather.hip", language="none",
              description="Bound sorted and inverse gather launches by the sliced output", edits=(
        Edit(id="f2s-gather-view-bounds", anchor=re.escape(GATHER_BEFORE), mode="replace",
             text=GATHER_AFTER, guard=re.escape(GATHER_AFTER), expect_matches=2,
             max_span_lines=5, rationale="Both shared native gather entrypoints use the same band contract"),
    )),
    FilePatch(path="tests/f2s_device_routed_test.cpp", create=True, language="none",
              description="Preserved native device regression", edits=(
        Edit(id="f2s-device-test", anchor=r"\A", mode="insert_after", text=SOURCE,
             guard=r"\A" + re.escape(SOURCE) + r"\Z", expect_matches=1, max_span_lines=1,
             rationale="Dedicated new test; only the complete owned payload is an idempotent match"),
    )),
    FilePatch(path="tests/CMakeLists.txt", language="none",
              description="Use native whole-core test linkage and exports", edits=(
        Edit(id="f2s-whole-core", anchor=re.escape(BEFORE), mode="replace", text=AFTER,
             guard=re.escape(AFTER), expect_matches=1, max_span_lines=1,
             rationale="Unique test glob; append only this whole-core target"),
        Edit(id="f2s-device-registration", anchor=re.escape('if(TARGET quant_ggml_test)'), mode="insert_before",
             text=REGISTRATION, guard=re.escape(REGISTRATION), expect_matches=1,
             max_span_lines=1, rationale="Unique quantizer test block after discovery; GPU registration only"),
    )),
)
