"""Check the opt-in Qwen4 change against the complete serving patch order."""
import subprocess

import pytest

from bigcherry.patch import patchset
from bigcherry.patcher import apply_patch
from _vtp_promotion_support import PATCHES, REPO, load_patch_files, radiance_checkout, recipe, seed_pinned_paths

PATCH_ID = "rad0154_rsc69_short_block"
ARCH = "arch/qwen4exp_fp8/qwen4exp_fp8.cpp"


def test_short_block_is_an_experiment_only(tmp_path):
    checkout = radiance_checkout()
    if checkout is None:
        pytest.skip("requires the pinned Radiance source checkout")
    data = recipe()
    core = data["patch-set"]["serving-core"]["patches"]
    assert PATCH_ID not in core
    names = [*core, *data["experiment"]["rsc69-short-block"]["patches"]]
    resolved = patchset.resolve_exact("radiance", names, directory=PATCHES)
    files = [change for module in resolved.modules for change in load_patch_files(module.patch_id)
             if change.path == ARCH]
    seed_pinned_paths(checkout, tmp_path, files, data["pinned"])
    texts = {ARCH: (tmp_path / ARCH).read_text()}
    focal = next(change for change in load_patch_files(PATCH_ID) if change.path == ARCH)
    for change in files:
        if change == focal:
            before = texts[ARCH]
        result = apply_patch(change, REPO, dry_run=True, texts=texts)
        assert result.ok, result
        if change == focal:
            after = texts[ARCH]
    assert after == before.replace("    o.allow_couple = true;", "    o.allow_couple = true;\n    o.short_block = true;")
    assert after.count("o.short_block = true;") == 1
    complete = texts[ARCH]
    assert apply_patch(focal, REPO, dry_run=True, texts=texts).ok
    assert texts[ARCH] == complete

    def pinned(path):
        return subprocess.check_output(["git", "-C", str(checkout), "show", f"{data['pinned']}:{path}"], text=True)

    # Compile the pinned shape and load decisions. The scheduler sees decoded
    # sequences, including the transition back to a single sequence.
    header = pinned("arch/common/rad_block_dflash2.h")
    decision = header[header.index("const int64_t rows = cfg.short_rows"):]
    decision = decision[:decision.index(";", decision.index("block_lo =")) + 1]
    scheduler = pinned("core/sched/scheduler.h")
    switch = scheduler[scheduler.index("static bool short_block_on("):]
    switch = switch[:switch.index("\n    }") + 6]
    assert "static constexpr int64_t kShortBlock = 4;" in header
    assert "dc.short_block = o.short_block ? 1 : 0;" in header
    assert "rad_drafter_short_block(b, df->block_lo)" in header
    assert "cfg_.draft_short_from : (tree_ ? 2 : 0)" in pinned("core/engine_bringup.cpp")
    source = tmp_path / "short.cpp"
    source.write_text("""#include <cassert>
#include <cstdint>
struct Config { int64_t block, short_rows; bool short_block; };
int64_t shorter(Config cfg) {
    constexpr int64_t kShortBlock = 4;
    int64_t block_lo = 0;
""" + decision + """
    return block_lo;
}
""" + switch + """
int main() {
    assert(shorter({8, 0, true}) - 1 == 3);
    assert(shorter({4, 0, true}) == 0);
    assert(shorter({8, 0, false}) == 0);
    assert(!short_block_on(false, 1, 2));
    assert(short_block_on(false, 2, 2));
    assert(short_block_on(true, 8, 2));
    assert(!short_block_on(true, 1, 2));
}
""")
    exe = tmp_path / "short"
    subprocess.run(["c++", "-std=c++17", str(source), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
