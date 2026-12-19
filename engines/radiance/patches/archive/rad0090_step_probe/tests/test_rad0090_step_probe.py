"""RSC30: level-1 step probe is managed, lab-only and fail-closed."""
from __future__ import annotations

import importlib.util
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RADIANCE = ROOT / "engines/radiance"
NAME = "rad0090_step_probe"
PACKAGE = RADIANCE / "patches" / NAME


def test_experiment_only_not_production():
    recipes = tomllib.loads((RADIANCE / "recipes.toml").read_text())
    tier = recipes["experiment"]["tier-offload"]["patches"]
    assert tier[-3:] == ["rad0085_recorder", "rad0086_tier_tail_attribution", NAME]
    for kind in ("patch-set", "experiment"):
        for key, block in recipes[kind].items():
            if (kind, key) != ("experiment", "tier-offload"):
                assert NAME not in block.get("patches", ()), (kind, key)


def test_package_native_sources_and_guards():
    data = tomllib.loads((PACKAGE / "patch.toml").read_text())
    assert (data["schema"], data["id"], data["order"], data["state"]) == (
        1, NAME, 90, "untested"
    )
    spec = importlib.util.spec_from_file_location("rad0090_test", PACKAGE / "patch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    expected = {
        "core/step_probe_spec.h", "core/config.cpp", "core/rad_core.h",
        "core/engine_priv.h", "core/engine_bringup.cpp", "core/engine_probe.cpp",
        "core/engine.cpp", "tests/config_test.cpp",
    }
    assert {p.path for p in mod.PATCHES} == expected
    for patch in mod.PATCHES:
        assert all(e.guard for e in patch.edits)
    assert any(p.path == "core/step_probe_spec.h" and p.create for p in mod.PATCHES)
    logic = (PACKAGE / "step_probe_logic.inc.src").read_text()
    assert "RAD_BUF_PERSIST" in (PACKAGE / "step_probe_spec.h.src").read_text()
    assert "if (!step_probe_persistent(selected->decl.kind, selected->decl.domain))" in logic
    assert "rad_memcpy_async" in logic and "rad_event_record" in logic
    assert "rad_event_sync" in logic and "rad_stream_sync(" not in logic
    assert "RADIANCE_" not in logic


def test_serving_native_schema_and_identity():
    contract = (RADIANCE / "components/serving/contract/serving.toml").read_text()
    assert 'path = "/spec/processes/engine/tuning/step_probe"' in contract
    assert 'radiance_option = "--step-probe"' in contract
    serving = (RADIANCE / "components/serving/native_fleet_config.cpp").read_text()
    assert '{"step_probe", stated("--step-probe", authored_step_probe(cfg))}' in serving
    assert '"step_probe"' in (RADIANCE / "components/serving/native_tuning_fields.h").read_text()
    regression = (RADIANCE / "components/serving/manifest_writer_v3_test.cpp").read_text()
    assert 'step-probe enablement / copy bounds did not alter the native plan key' in regression
