"""Inputs to the card-free Radiance validators."""
from __future__ import annotations

from ci_validation_reuse import Check


WORKFLOW_INPUTS = (
    ".github/workflows/pr-ci.yml",
    ".github/workflows/radiance-build.yml",
    ".github/workflows/radiance-build-image.yml",
    ".github/workflows/radiance-release-bundle.yml",
    ".github/docker/radiance-build/**",
    ".github/scripts/changed_paths.py",
    ".github/scripts/radiance-validation.sh",
    ".github/scripts/ci_validation_reuse.py",
    ".github/scripts/check_catalog.py",
    ".github/scripts/ci_prior_checks.py",
    ".github/scripts/payload_identity.py",
)
LANE_INPUTS = (
    "config/*.toml",
    "engines/radiance/engine.toml",
    "engines/radiance/recipes.toml",
    "tools/bigcherry/**/*.py",
    "tools/bigcherry/**/*.toml",
    "tools/bigcherry/**/*.json",
    "tools/bigcherry/bin/**",
)
STOCK_SOURCE_INPUTS = LANE_INPUTS + (
    "engines/radiance/patches/**",
    "engines/radiance/rewrite/**",
    "engines/radiance/components/**",
    "engines/radiance/shim/**",
    "engines/radiance/archs.yaml",
    "engines/radiance/calibration.yaml",
    "engines/radiance/helper_profile.yaml",
)


def validation(name: str, *inputs: str) -> Check:
    return Check(name, f"radiance / validation ({name})", "Run the validation in the ROCm image",
                 WORKFLOW_INPUTS + STOCK_SOURCE_INPUTS + inputs)


PARALLEL = (
    validation("host-scheduler", "tools/lab/radiance/scheduler_burst.*",
               "tools/lab/radiance/scheduler_defaults.cpp", "layouts/radiance/**",
               "docs/design/serving-manifest-v2/**/*.json"),
    validation("patch-compose", "engines/radiance/gfx11-not-built.toml"),
    validation("serving-session", "layouts/radiance/**", "docs/design/serving-manifest-v2/**/*.json",
               "tools/tests/release/**"),
)
DRIVER = Check("driver-tests", "radiance / driver-tests",
               "Component build driver tests, the concurrent path required",
               WORKFLOW_INPUTS + LANE_INPUTS + ("tools/tests/campaign/test_components_build_in_parallel.py",))
COMPONENTS = Check("components", "radiance / build", "Build in the ROCm image",
                   WORKFLOW_INPUTS + STOCK_SOURCE_INPUTS + ("layouts/radiance/**",
                     "docs/design/serving-manifest-v2/**/*.json", "tools/tests/release/**",
                     "docs/reference/engines/radiance/BIGCHERRY_FEATURES.md"))
