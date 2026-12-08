"""Card-free admission checks for the default-off native IQ8R prequeue."""
from pathlib import Path
import tomllib

ROOT = Path(__file__).resolve().parents[3]
MOE = ROOT / "engines/radiance/components/moe-remote"


def test_opt_in_requires_owned_tables_and_build_recipe():
    recipes = tomllib.loads((ROOT / "engines/radiance/recipes.toml").read_text())
    builds = recipes["build"]
    experiment = recipes["experiment"]
    assert "R3MOE_NATIVE_PREQUEUE" not in builds["stock"]["options"]
    assert builds["qwen4-native-prequeue"]["options"] == {"R3MOE_NATIVE_PREQUEUE": "ON"}
    assert experiment["native-device-weight-tables"]["patches"] == [
        "rad0102_native_device_weight_tables"
    ]
    cmake = (MOE / "CMakeLists.txt").read_text()
    assert 'option(R3MOE_NATIVE_PREQUEUE "Enable static-generation IQ8R native prequeue experiment" OFF)' in cmake
    assert 'file(STRINGS "${RADIANCE_SRC}/core/runtime/ctx.h" _native_claim REGEX "claim_device_weight_tables")' in cmake
    assert "target_compile_definitions(r3_moe_worker PRIVATE R3MOE_NATIVE_PREQUEUE=0)" in cmake
    assert "target_compile_definitions(r3_moe_worker PRIVATE R3MOE_NATIVE_PREQUEUE=1)" in cmake


def test_default_native_path_keeps_prequeue_unarmed():
    gpu = (MOE / "moe_remote_gpu.h").read_text()
    assert 'bool native_prequeue(uint32_t lane) const' in gpu
    assert "#if R3MOE_NATIVE_PREQUEUE" in gpu
    assert "return false;" in gpu.split("bool native_prequeue(uint32_t lane) const", 1)[1].split("#endif", 1)[0]
    assert "if (native_prequeue(lane)) return enqueue_prequeue(" in gpu
    worker = (MOE / "r3_moe_worker.cpp").read_text()
    assert "#if R3MOE_NATIVE_PREQUEUE" in worker
    assert "prepare_prequeue(map, lanes_served)" in worker


def test_ctest_registration_is_declared_in_component_manifest():
    target = "r3_native_prequeue_contract_test"
    cmake = (MOE / "CMakeLists.txt").read_text()
    component = tomllib.loads((MOE / "component.toml").read_text())
    assert f"add_test(NAME {target} COMMAND {target})" in cmake
    assert target in component["test"]["targets"]
