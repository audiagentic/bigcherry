"""rad0074: start-up reports the KV capacity per rank and the most one session can hold."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bigcherry.patch import patchset  # noqa: E402
from bigcherry.patcher import apply_all  # noqa: E402
from _vtp_promotion_support import CANDIDATE_COMMIT, PATCHES, load_patch_files, seed_pinned_paths  # noqa: E402
from test_vtp14_n1_rank_code_selection import radiance_checkout  # noqa: E402

PACKAGE = "rad0074_session_beyond_pool"
TARGET = "core/engine_bringup.cpp"


class KvCapacityReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        checkout = radiance_checkout()
        if checkout is None:
            raise unittest.SkipTest("set RADIANCE_SRC to a checkout with the pinned Radiance commit")
        cls.checkout = checkout
        cls.chain = list(patchset.expand_composition("radiance", (PACKAGE,), directory=PATCHES).expanded)
        cls.tmp = tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"))
        cls.root = Path(cls.tmp.name) / "radiance"
        cls.root.mkdir()
        for name in cls.chain:
            cls.files = load_patch_files(name)
            seed_pinned_paths(checkout, cls.root, cls.files, CANDIDATE_COMMIT)
            results = apply_all(cls.files, cls.root)
            assert all(r.ok for r in results), (name, results)
        cls.after = (cls.root / TARGET).read_text()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_applies_once_idempotent_and_fails_closed_on_an_unknown_source(self):
        self.assertEqual({f.path for f in self.files}, {TARGET, "core/place/mover.h", "core/place/mover.cpp",
            "core/engine_priv.h", "core/diag/diag.h", "core/engine_diag.cpp", "core/diag/checks.cpp", "core/diag/report.cpp"})
        self.assertTrue(all(r.ok for r in apply_all(self.files, self.root)))
        self.assertEqual((self.root / TARGET).read_text(), self.after)
        bare = Path(self.tmp.name) / "bare"
        (bare / TARGET).parent.mkdir(parents=True)
        (bare / TARGET).write_text("int main() { return 0; }\n")
        self.assertFalse(all(r.ok for r in apply_all(self.files, bare)))

    def test_the_report_follows_the_engines_own_capacity_line_and_names_both_cases(self):
        self.assertEqual(self.after.count("BC_RSC17_KV_CAPACITY"), 1)
        own = self.after.index('"nothing is lent: it is all the cache\'s");')
        block = self.after[self.after.index("BC_RSC17_KV_CAPACITY"):]
        self.assertLess(own, self.after.index("BC_RSC17_KV_CAPACITY"))
        for line in ('"kv capacity: rank %zu (card %d): %lld tokens in %s of KV cache"',
                     '"kv capacity: one session can hold up to %lld tokens (prompt plus reply), "',
                     '"kv capacity: %lld tokens in all, %.2f sessions of --max-model-len %lld; "'):
            self.assertIn(line, block)

    def test_spill_requires_room_on_every_card(self):
        exe = Path(self.tmp.name) / "rank_test"
        start = self.after.index("        for (const auto& rank : ranks_) {", self.after.index("BC_RSC17_KV_CAPACITY"))
        count_units = self.after[start:self.after.index("        if (bytes > 0 && tokens > 0)", start)]
        subprocess.run(["g++", "-std=c++17", "-I", str(self.root), "-x", "c++", "-", "-o", str(exe)],
                       text=True, check=True, input=r"""
#include "core/diag/diag.h"
#include <cassert>
int main() {
    enum class Tier { VRAM, HostPinned, HostPageable, Mapped };
    struct Unit { int expert, bytes; Tier tier; bool host_forced = false; };
    struct Plan { std::vector<Unit> units; };
    struct Mover { int bc_shadow_slots() const { return 32; } };
    struct Rank { rad::diag::RunFacts::RankMemory bc_memory; Plan plan; Mover mover; } rank;
    rank.plan.units = {{1, 10, Tier::VRAM}, {2, 50, Tier::Mapped}, {3, 17, Tier::HostPinned, true},
                       {-1, 30, Tier::HostPinned}};
    std::vector<Rank*> ranks_{&rank};
""" + count_units + r"""
    assert(rank.bc_memory.experts_owned == 2 && rank.bc_memory.experts_resident == 1);
    assert(rank.bc_memory.host_weight_bytes == 17);
    assert(rank.bc_memory.spill_bytes == 0);
    rad::diag::RunFacts forced;
    rank.bc_memory.claimable = 1000;
    rank.bc_memory.all_weights = 800;
    rank.bc_memory.requested_kv = rank.bc_memory.session_kv = 200;
    forced.rank_memory.push_back(rank.bc_memory);
    forced.classify_spill();
    assert(!forced.avoidable_spill && !forced.stated_cache_spill);
    rank.plan.units.push_back({4, 13, Tier::HostPageable});
""" + count_units + r"""
    assert(rank.bc_memory.host_weight_bytes == 30 && rank.bc_memory.spill_bytes == 13);
    assert(rank.bc_memory.host_experts == 1 && rank.bc_memory.shadow_slots == 32);
    rad::diag::RunFacts run;
    run.rank_memory.resize(3);
    for (auto& card : run.rank_memory) {
        card.experts_owned = card.experts_resident = 10;
        card.claimable = 1000;
        card.all_weights = 800;
        card.requested_kv = card.session_kv = 200;
    }
    run.classify_spill();
    assert(!run.avoidable_spill && !run.stated_cache_spill);
    auto& spilled = run.rank_memory[2];
    spilled.experts_owned = 5687;
    spilled.experts_resident = 5655;
    spilled.host_experts = spilled.shadow_slots = 32;
    spilled.host_weight_bytes = spilled.spill_bytes = 76;
    run.classify_spill();
    assert(!run.avoidable_spill && !run.stated_cache_spill);
    --spilled.experts_resident;
    ++spilled.host_experts;
    spilled.host_weight_bytes = spilled.spill_bytes = 77;
    run.classify_spill();
    assert(run.avoidable_spill);
    run.rank_memory[0].claimable--;
    run.classify_spill();
    assert(!run.avoidable_spill && !run.stated_cache_spill);
    run.rank_memory[0].claimable++;
    spilled.requested_kv++;
    run.classify_spill();
    assert(!run.avoidable_spill && run.stated_cache_spill);
    spilled.session_kv = spilled.requested_kv = -1;
    run.classify_spill();
    assert(!run.avoidable_spill && !run.stated_cache_spill);
}
""")
        subprocess.run([str(exe)], check=True)

    def test_bc_serve_repeats_the_lines_the_engine_prints(self):
        session = (REPO / "engines/radiance/components/serving/session.cpp").read_text()
        self.assertIn('line.find("kv capacity: ")', session)


if __name__ == "__main__":
    unittest.main()
