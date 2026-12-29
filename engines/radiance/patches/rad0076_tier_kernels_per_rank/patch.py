"""RSC21: the KV tiers pick their copy kernels for the rank that launches them."""
from __future__ import annotations

import re

from bigcherry.patcher import Edit, FilePatch


def _edit(id: str, old: str, new: str, guard: str, rationale: str) -> Edit:
    return Edit(id=id, anchor=re.escape(old), mode="replace", text=new, guard=re.escape(guard),
                expect_matches=1, max_span_lines=old.count("\n") + 1, rationale=rationale)


TIEREXEC_H = FilePatch(path="core/runtime/tierexec.h", language="none",
                       description="TierExec::configure takes the rank its kernels run on", edits=(
    _edit("tier-rank-decl",
          "                   int64_t max_chain, bool leader, int device, int64_t slot_off,\n"
          "                   RadStream shared);",
          "                   int64_t max_chain, bool leader, int device, int64_t slot_off,\n"
          "                   RadStream shared, int code_rank); /* BC_RSC21_TIER_RANK_DECL */",
          "BC_RSC21_TIER_RANK_DECL", "configure()'s declaration"),
))

TIEREXEC_CPP = FilePatch(path="core/runtime/tierexec.cpp", language="none",
                         description="resolve gather_rows and scatter_rows for this rank's card", edits=(
    _edit("tier-rank-definition",
          "                        int64_t max_chain, bool leader, int device, int64_t slot_off,\n"
          "                        RadStream shared) {",
          "                        int64_t max_chain, bool leader, int device, int64_t slot_off,\n"
          "                        RadStream shared, int code_rank) { /* BC_RSC21_TIER_RANK_DEF */",
          "BC_RSC21_TIER_RANK_DEF", "configure()'s definition"),
    _edit("tier-rank-resolve",
          '        gi.gather  = reg->resolve("gather_rows",  q, RAD_DOMAIN_DEVICE);\n'
          '        gi.scatter = reg->resolve("scatter_rows", q, RAD_DOMAIN_DEVICE);',
          "        /* BC_RSC21_TIER_RANK_RESOLVE: a question for no rank takes only a row every rank's card runs,\n"
          "         * and a rig of two GPU architectures has none; each rank copies with its own card's row. */\n"
          '        gi.gather  = reg->resolve("gather_rows",  q, RAD_DOMAIN_DEVICE, nullptr, nullptr, true, code_rank);\n'
          '        gi.scatter = reg->resolve("scatter_rows", q, RAD_DOMAIN_DEVICE, nullptr, nullptr, true, code_rank);',
          "BC_RSC21_TIER_RANK_RESOLVE", "the two kernel lookups"),
))

ENGINE = FilePatch(path="core/engine_kv.cpp", language="none",
                   description="each rank's tier executor is configured with its rank number", edits=(
    _edit("tier-rank-caller",
          "                                               : r->mover.transfer_stream())\n"
          "                            != RAD_OK) {",
          "                                               : r->mover.transfer_stream(),\n"
          "                                           /*code_rank, BC_RSC21_TIER_RANK_CALL=*/\n"
          "                                           (int)(&r - &ranks_[0]))\n"
          "                            != RAD_OK) {",
          "BC_RSC21_TIER_RANK_CALL", "the one engine call of TierExec::configure"),
))

MEM_TEST = FilePatch(path="tests/mem_test.cpp", language="none",
                     description="the tiers' transfer test passes each executor's rank", edits=(
    _edit("tier-rank-transfer-test",
          "                                       /*shared=*/nullptr), RAD_OK);",
          "                                       /*shared=*/nullptr, /*code_rank, BC_RSC21_TIER_RANK_TEST=*/r), RAD_OK);",
          "BC_RSC21_TIER_RANK_TEST", "the test's call of TierExec::configure"),
    _edit("tier-rank-empty-follower",
          "leader.configure(&reg, &fx.back()->kv, &t, cg, 3, 64, 64, true, 0, 0, nullptr)",
          "leader.configure(&reg, &fx.back()->kv, &t, cg, 3, 64, 64, true, 0, 0, nullptr, world - 1)",
          "nullptr, world - 1)", "the refused leader uses the last follower's rank"),
    _edit("tier-rank-back-to-back-test",
          "/*slot_off=*/L.own_off[0], /*shared=*/nullptr),",
          "/*slot_off=*/L.own_off[0], /*shared=*/nullptr, /*code_rank=*/0),",
          "/*slot_off=*/L.own_off[0], /*shared=*/nullptr, /*code_rank=*/0),",
          "the back-to-back copy and null-stream restore test owns a single rank"),
    _edit("tier-rank-loan-test",
          "/*slot_off=*/L.own_off[0],\n                           /*shared=*/nullptr), RAD_OK);",
          "/*slot_off=*/L.own_off[0],\n                           /*shared=*/nullptr, /*code_rank=*/0), RAD_OK);",
          "/*shared=*/nullptr, /*code_rank=*/0), RAD_OK);", "the loan test owns a single rank"),
))

# The selection rule this patch relies on, with two device libraries that each run on part of the ranks.
RANK_TEST = FilePatch(path="tests/bc_rank_devices_test.cpp", language="none",
                      description="no rank resolves nothing when no library runs on every card", edits=(
    Edit(id="tier-rank-selection-test",
         anchor=re.escape("TEST(a_library_no_rank_can_run_loses_its_device_rows) {"), mode="insert_before",
         text="""/* BC_RSC21_SPLIT_LIBRARIES: radtest_over runs on the XTX cards only and radtest_base on the R9700 only, as libr3
 * and libr4d do on a mixed rig. */
static bool split_by_card(const Plugin& plugin, int device, std::string* why) {
    const bool runs = (plugin.name == "radtest_over") == (device != 0);
    if (!runs && why) *why = "no code object for this card";
    return runs;
}

TEST(with_one_library_per_card_type_only_a_ranked_question_resolves) {
    Registry r;
    CHECK_OK(r.set_rank_code_devices({ 1, 2, 0 }));   /* XTX, XTX, R9700 */
    r.set_device_code_probe(split_by_card);
    CHECK_OK(r.load_dir(kernels_dir(), { "radtest_over", "radtest_base" }));
    const Geometry g = norm_geom();
    CHECK_EQ(picked(r.resolve("t_norm", g, RAD_DOMAIN_DEVICE).row), "<none>");
    CHECK_EQ(picked(r.resolve("t_norm", g, RAD_DOMAIN_DEVICE, nullptr, nullptr, true, 0).row), "t_over_norm");
    CHECK_EQ(picked(r.resolve("t_norm", g, RAD_DOMAIN_DEVICE, nullptr, nullptr, true, 1).row), "t_over_norm");
    CHECK_EQ(picked(r.resolve("t_norm", g, RAD_DOMAIN_DEVICE, nullptr, nullptr, true, 2).row), "t_norm_specialised");
}

""",
         guard=re.escape("BC_RSC21_SPLIT_LIBRARIES"), expect_matches=1, max_span_lines=1,
         rationale="after rad0016's selection test, whose helpers it reuses"),
))

PATCHES = (TIEREXEC_H, TIEREXEC_CPP, ENGINE, MEM_TEST, RANK_TEST)
