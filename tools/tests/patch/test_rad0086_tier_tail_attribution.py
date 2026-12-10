"""Experimental attribution patch selection, declared scope and recorder typed data."""
from __future__ import annotations
import importlib.util
import tomllib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
PREFIX=ROOT/"engines/radiance"
PATCH=PREFIX/"patches/rad0086_tier_tail_attribution"

def test_tier_tail_only_selected_in_experimental_tier_offload_recipe():
    recipes=tomllib.loads((PREFIX/"recipes.toml").read_text())
    selected=recipes["experiment"]["tier-offload"]["patches"]
    assert selected[-4:-1]==["rad0084_step_time_histogram","rad0085_recorder","rad0086_tier_tail_attribution"]
    for category in ("patch-set","experiment"):
        for name,info in recipes[category].items():
            if (category,name)!=("experiment","tier-offload"):
                assert "rad0086_tier_tail_attribution" not in info.get("patches",())
    manifest=tomllib.loads((PATCH/"patch.toml").read_text())
    assert manifest["order"]==86 and manifest["requires"]==["rad0085_recorder"]
    assert manifest["state"]=="untested"
    
def test_tier_tail_patch_uses_managed_exact_seams_and_no_archive():
    spec=importlib.util.spec_from_file_location("rsc30_tail_patch",PATCH/"patch.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    touched={f.path for f in module.PATCHES}
    assert touched=={
        "core/mem/kvtier.h","core/mem/kvtier.cpp",
        "core/sched/scheduler.h","core/sched/scheduler.cpp",
        "core/engine.h","core/engine.cpp","core/engine_server.cpp",
        "core/runtime/tierexec.h","core/runtime/tierexec.cpp",
        "core/server/iface.h","core/server/bridges.h",
        "core/server/dashboard.cpp","tests/sched_test.cpp","core/CMakeLists.txt"}
    assert all(not x.startswith(("vendor/","archive/")) for x in touched)
    assert (PATCH/"SUMMARY.md").is_file()
