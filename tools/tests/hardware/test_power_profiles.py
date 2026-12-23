"""Named power profiles remain card-free and fail closed."""

from __future__ import annotations

from pathlib import Path

import pytest
from bigcherry.hardware.power_profiles import (
    ProfileError,
    get_profile,
    load_profiles,
    resolved_profile_digest,
    validate_settings,
)

ROOT = Path(__file__).resolve().parents[3]


EXAMPLE = ROOT / "engines/radiance/examples/power-profiles.efficient.yaml"


def test_example_default_extends_efficient_and_stock_writes_nothing():
    profiles = load_profiles(EXAMPLE)
    assert set(profiles) == {"stock", "efficient", "default"}
    assert profiles["stock"].rules == () and profiles["stock"].default_mode == "observe"
    assert profiles["default"].rules == profiles["efficient"].rules
    for name in ("efficient", "default"):
        p = profiles[name]
        assert p.default_mode == "apply"
        for role in ("engine", "helper0", "helper1", "helper2"):
            assert p.settings_for(role, "gfx1100") == {"sclk_max_mhz": 2500, "vddgfx_offset_mv": -125}
            assert p.settings_for(role, "gfx1201") == {
                "sclk_offset_mhz": -300, "power_cap_w": 210,
            }
            want = {} if role == "engine" else {"sclk_max_mhz": 2000, "power_cap_w": 272}
            assert p.settings_for(role, "gfx1030") == want


CHAIN = """schema: 1
profiles:
  base:
    default_mode: apply
    rules:
      - {role: engine, arch: gfx1201, evidence: docs/x.md, settings: {sclk_offset_mhz: -300, power_cap_w: 210}}
      - {role: "helper*", arch: gfx1100, evidence: docs/x.md, settings: {vddgfx_offset_mv: -125}}
  mid:
    extends: base
    rules:
      - {role: engine, arch: gfx1201, settings: {power_cap_w: 200}}
      - {role: engine, arch: gfx1100, evidence: docs/y.md, settings: {sclk_max_mhz: 2700}}
  leaf:
    extends: mid
    default_mode: observe
    rules:
      - {role: engine, arch: gfx1201, settings: {power_cap_w: null}}
      - {role: "helper*", arch: gfx1100, settings: {vddgfx_offset_mv: null}}
"""


def test_extends_overrides_by_key_and_null_removes(tmp_path):
    path = tmp_path / "p.yaml"
    path.write_text(CHAIN)
    profiles = load_profiles(path)
    mid, leaf = profiles["mid"], profiles["leaf"]
    assert mid.default_mode == "apply" and leaf.default_mode == "observe"
    assert mid.settings_for("engine", "gfx1201") == {"sclk_offset_mhz": -300, "power_cap_w": 200}
    assert mid.settings_for("engine", "gfx1100") == {"sclk_max_mhz": 2700}
    assert leaf.settings_for("engine", "gfx1201") == {"sclk_offset_mhz": -300}
    assert leaf.settings_for("helper0", "gfx1100") == {}


@pytest.mark.parametrize(
    "profiles,reason",
    [
        ("{a: {extends: b}}", "unknown profile"),
        ("{a: {extends: b}, b: {extends: a}}", "loop"),
        ("{a: {extends: a}}", "loop"),
        ("{b: {}, a: {extends: b, rules: [{role: engine, arch: gfx1201, settings: {power_cap_w: 1}}]}}",
         "needs evidence"),
        ("{a: {rules: [{role: engine, arch: gfx1201, evidence: d, settings: {power_cap_w: null}}]}}",
         "null removes nothing"),
        ("{b: {rules: [{role: engine, arch: gfx1100, evidence: d, settings: {sclk_max_mhz: 2700}}]},"
         " a: {extends: b, rules: [{role: engine, arch: gfx1100, settings: {sclk_offset_mhz: -1}}]}}",
         "mutually exclusive"),
    ],
)
def test_bad_inheritance_refused(tmp_path, profiles, reason):
    path = tmp_path / "p.yaml"
    path.write_text(f"schema: 1\nprofiles: {profiles}\n")
    with pytest.raises(ProfileError, match=reason):
        load_profiles(path)


def test_digest_is_stable_and_sensitive_to_content():
    p = get_profile(load_profiles(EXAMPLE), "efficient")
    assert p.source_digest.startswith("sha256:") and len(p.source_digest) == 71
    a = resolved_profile_digest(
        "xtx-soak-candidate", {"helper0": {"vddgfx_offset_mv": -125}}
    )
    assert a == resolved_profile_digest(
        "xtx-soak-candidate", {"helper0": {"vddgfx_offset_mv": -125}}
    )
    assert a != resolved_profile_digest("xtx-soak-candidate", {"helper0": {}})
    assert a != resolved_profile_digest(
        "stock", {"helper0": {"vddgfx_offset_mv": -125}}
    )


@pytest.mark.parametrize(
    "settings",
    [
        {"vddgfx_offset_mv": True},
        {"vddgfx_offset_mv": -(1 << 53)},
        {"power_cap_w": 0},
        {"mclk_max_mhz": 0},
        {"mclk_max_mhz": 1.5},
        {"new_control": 1},
        {"sclk_max_mhz": 2000, "sclk_offset_mhz": -100},
    ],
)
def test_invalid_power_settings_rejected(settings):
    with pytest.raises(ProfileError):
        validate_settings(settings)


def test_mclk_is_typed_and_changes_profile_digest_without_device_defaults():
    assert validate_settings({"mclk_max_mhz": 1400}) == {"mclk_max_mhz": 1400}
    a = resolved_profile_digest("stock", {"helper0": {}})
    b = resolved_profile_digest("stock", {"helper0": {"mclk_max_mhz": 1400}})
    assert a != b


def test_unknown_profile_refused():
    with pytest.raises(ProfileError, match="unknown power profile"):
        get_profile(
            load_profiles(EXAMPLE), "all-cards-undervolt"
        )


def test_default_mode_and_unknown_keys(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("schema: 1\nprofiles:\n  stock: {}\n  cap: {default_mode: always}\n")
    with pytest.raises(ProfileError, match="observe or apply"):
        load_profiles(path)
    rule = "{role: engine, arch: gfx1201, evidence: docs/x.md, settings: {power_cap_w: 210}}"
    path.write_text(f"schema: 1\nprofiles:\n  stock: {{}}\n  cap: {{default_mode: apply, rules: [{rule}]}}\n")
    assert load_profiles(path)["cap"].default_mode == "apply"
    path.write_text("schema: 1\nprofiles:\n  stock: {not_a_key: 1}\n")
    with pytest.raises(ProfileError, match="unknown keys"):
        load_profiles(path)
