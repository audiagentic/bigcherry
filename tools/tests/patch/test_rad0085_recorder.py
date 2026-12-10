"""The MRC09 recorder is an optional, managed native extension."""
from __future__ import annotations

import importlib.util
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PREFIX = ROOT / "engines/radiance"


def test_recorder_is_only_in_tier_offload_experiment():
    recipes = tomllib.loads((PREFIX / "recipes.toml").read_text())
    chosen = recipes["experiment"]["tier-offload"]["patches"]
    assert chosen[-4:-1] == ["rad0084_step_time_histogram", "rad0085_recorder",
                             "rad0086_tier_tail_attribution"]
    assert all(
        "rad0085_recorder" not in block.get("patches", ())
        for category, blocks in recipes.items()
        if category in ("patch-set", "experiment")
        for name, block in blocks.items()
        if (category, name) != ("experiment", "tier-offload")
    )


def test_managed_package_and_native_build_identity_inputs():
    package = PREFIX / "patches/rad0085_recorder"
    manifest = tomllib.loads((package / "patch.toml").read_text())
    assert manifest["order"] == 85
    assert manifest["state"] == "untested"
    assert manifest["requires"] == ["rad0084_step_time_histogram"]
    spec = importlib.util.spec_from_file_location("recorder_rad0085_test", package / "patch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert {f.path for f in module.PATCHES} == {
        "core/CMakeLists.txt", "core/engine_server.cpp", "core/server/server.h",
        "core/server/server.cpp", "core/server/front.cpp",
        "tests/front_test.cpp", "tests/CMakeLists.txt",
    }
    engine = tomllib.loads((PREFIX / "engine.toml").read_text())
    build = engine["build"]
    assert build["repo-paths"]["BC_RECORDER_CMAKE"] == (
        "engines/radiance/components/recorder/CMakeLists.txt"
    )
    component = PREFIX / "components/recorder"
    for rel in ("CMakeLists.txt", "recorder.h", "recorder.cpp", "providers.h",
                "providers.cpp", "session.h", "session.cpp", "recorder_server.h",
                "server.cpp", "tests/recorder_test.cpp",
                "tests/providers_test.cpp", "tests/validate_wire.py",
                "tests/validate_providers_wire.py"):
        path = component / rel
        assert path.is_file()
        assert path.relative_to(ROOT).as_posix() in build["repo-inputs"]
