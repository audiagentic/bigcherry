"""Card-free admission checks for the default-off native IQ8R prequeue."""
from pathlib import Path
import tomllib

ROOT = Path(__file__).resolve().parents[5]
MOE = ROOT / "engines/radiance/components/moe-remote"


def test_prequeue_compiles_in_with_the_owned_tables_and_is_a_typed_manifest_field():
    recipes = tomllib.loads((ROOT / "engines/radiance/recipes.toml").read_text())
    assert "qwen4-native-prequeue" not in recipes["build"]
    assert "R3MOE_NATIVE_PREQUEUE" not in recipes["build"]["stock"]["options"]
    assert "native-device-weight-tables" not in recipes["experiment"]
    assert Path(__file__).resolve().parents[1].name in (ROOT / "engines/radiance/recipes.toml").read_text().split("[source.radiance-native]")[0]
    cmake = (MOE / "CMakeLists.txt").read_text()
    assert "option(R3MOE_NATIVE_PREQUEUE" not in cmake
    assert 'file(STRINGS "${RADIANCE_SRC}/core/runtime/ctx.h" _native_claim REGEX "claim_device_weight_tables")' in cmake
    assert "target_compile_definitions(r3_moe_worker PRIVATE R3MOE_NATIVE_PREQUEUE=0)" in cmake
    assert "target_compile_definitions(r3_moe_worker PRIVATE R3MOE_NATIVE_PREQUEUE=1)" in cmake
    contract = (ROOT / "engines/radiance/components/serving/contract/serving.toml").read_text()
    assert 'path = "$defs/helperCommon/runtime/prequeue"' in contract
    assert 'values = ["auto", "off"]' in contract.split('runtime/prequeue"', 1)[1].split("[[field]]", 1)[0]
    worker = (MOE / "r3_moe_worker.cpp").read_text()
    assert "cfg.prequeue_auto" in worker


def test_stock_core_keeps_prequeue_unarmed():
    gpu = (MOE / "moe_remote_gpu.h").read_text()
    assert 'bool native_prequeue(uint32_t lane) const' in gpu
    assert "#if R3MOE_NATIVE_PREQUEUE" in gpu
    assert "return false;" in gpu.split("bool native_prequeue(uint32_t lane) const", 1)[1].split("#endif", 1)[0]
    assert "if (native_prequeue(lane)) return enqueue_prequeue(" in gpu
    worker = (MOE / "r3_moe_worker.cpp").read_text()
    assert "#if R3MOE_NATIVE_PREQUEUE" in worker
    assert "prepare_prequeue(map, lanes_served, prequeued, wanted)" in worker


def test_ctest_registration_is_declared_in_component_manifest():
    target = "r3_native_prequeue_contract_test"
    cmake = (MOE / "CMakeLists.txt").read_text()
    component = tomllib.loads((MOE / "component.toml").read_text())
    assert f"add_test(NAME {target} COMMAND {target})" in cmake
    assert target in component["test"]["targets"]
