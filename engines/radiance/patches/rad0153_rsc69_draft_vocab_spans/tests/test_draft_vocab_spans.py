"""Compile and check the composed draft vocabulary decision on the pinned source."""
import subprocess

import pytest

from bigcherry.patch import patchset
from bigcherry.patcher import apply_patch
from _vtp_promotion_support import PATCHES, REPO, load_patch_files, radiance_checkout, recipe, seed_pinned_paths

PATCH_ID = "rad0153_rsc69_draft_vocab_spans"
ARCH = "arch/common/rad_arch.h"
MTP = "arch/qwen4exp_fp8/rad_block_mtp_hc.h"


def test_every_rank_agrees_on_the_vocabulary_geometry(tmp_path):
    checkout = radiance_checkout()
    if checkout is None:
        pytest.skip("requires the pinned Radiance source checkout")
    data = recipe()
    focal = load_patch_files(PATCH_ID)
    paths = {change.path for change in focal}
    names = (*data["patch-set"]["serving-core"]["patches"], PATCH_ID)
    names = tuple(dict.fromkeys(names))
    resolved = patchset.resolve_exact("radiance", names, directory=PATCHES)
    files = [change for module in resolved.modules for change in load_patch_files(module.patch_id)
             if change.path in paths]
    seed_pinned_paths(checkout, tmp_path, files, data["pinned"])
    texts = {path: (tmp_path / path).read_text() for path in paths if (tmp_path / path).exists()}
    before = {}
    for change in files:
        if change in focal:
            before[change.path] = texts.get(change.path, "")
        result = apply_patch(change, REPO, dry_run=True, texts=texts)
        assert result.ok, result
    composed = texts.copy()
    for change in focal:
        assert apply_patch(change, REPO, dry_run=True, texts=texts).ok
    assert texts == composed

    arch = composed[ARCH]
    partition = arch[arch.index("inline int64_t vocab_per_rank"):arch.index("/* A rank's contiguous slice")]
    predicate = arch[arch.index("inline bool vocab_head_sharded"):arch.index("/* ================================================================== the KV cache operand")]

    def mtp(text):
        start = text.index("    static bool head_sharded(")
        return text[start:text.index("    static int64_t head_rows(", start)]

    old_arch = before[ARCH]
    old_predicate = old_arch[old_arch.index("inline bool vocab_head_sharded"):
                             old_arch.index("/* Rows of such a head")].replace("vocab_head_sharded", "old_vocab_head_sharded")
    old_mtp = mtp(before[MTP]).replace("vocab_head_sharded", "old_vocab_head_sharded")
    source = tmp_path / "spans.cpp"
    source.write_text(
        """#include <cassert>
#include <cstdint>
#include <initializer_list>
struct Geom {
    int world, rank;
    int64_t n_vocab_all, n_vocab, vocab_off;
    bool tp_owned;
};
""" + partition + predicate + old_predicate
        + "struct NewMtp {\n" + mtp(composed[MTP]) + "};\n"
        + "struct OldMtp {\n" + old_mtp + "};\n"
        + """Geom geom(int64_t rows, int world, int rank, bool owned) {
    return {world, rank, rows, shard_extent(rows, world, rank), shard_begin(rows, world, rank), owned};
}
int main() {
    for (bool owned : {false, true}) {
        for (int rank = 0; rank < 2; ++rank) {
            const auto even = geom(248320, 2, rank, owned);
            assert(vocab_head_sharded(even) && !vocab_head_uneven(even));
            assert(vocab_head_rows(even) == 124160);
        }
        const int64_t widths[] = {82816, 82816, 82688};
        for (int rank = 0; rank < 3; ++rank) {
            auto ragged = geom(248320, 3, rank, owned);
            assert(vocab_head_sharded(ragged) && vocab_head_uneven(ragged));
            assert(vocab_head_rows(ragged) == widths[rank]);
            assert(ragged.vocab_off == 82816 * rank);
            ragged.vocab_off += 16;
            assert(!vocab_head_sharded(ragged));
            assert(!vocab_head_sharded(geom(248321, 3, rank, owned)));
            assert(!vocab_head_sharded(geom(256, 3, rank, owned)));
            assert(!vocab_head_sharded(geom(33, 3, rank, owned)));
        }
        for (int rank = 0; rank < 6; ++rank) {
            const auto six = geom(248320, 6, rank, owned);
            assert(NewMtp::head_sharded(six) == OldMtp::head_sharded(six));
            assert(NewMtp::head_sharded(six));
        }
    }
    assert(!vocab_head_sharded(geom(248320, 1, 0, false)));
}
"""
    )
    exe = tmp_path / "spans"
    subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", str(source), "-o", str(exe)], check=True)
    subprocess.run([exe], check=True)
