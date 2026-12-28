"""Publish rank zero picks before the cards advance their sequence slots."""
import re

from bigcherry.patcher import Edit, FilePatch


def edit(key, anchor, text, guard):
    return Edit(id="eng22-rank-" + key, mode="replace", anchor=re.escape(anchor), text=text, guard=re.escape(guard),
                expect_matches=1, max_span_lines=anchor.count("\n") + 1, rationale="one place seen whole")


DECL = "    int  advance_all(int mode, int round, bool from_proposal, int rows = -1);"
DEF = "int Engine::advance_all(int mode, int round, bool from_proposal, int rows) {"
ACCEPT = "RAD_TRY(advance_all(ADV_ACCEPT, 0, false));"
STEP = "        RAD_TRY(step_advance(a, rk.ctx.stream()));"

HEADER = FilePatch(path="core/engine.h", language="none", description="per-engine rank choices", edits=(
    edit("forward", "namespace rad {\n", "namespace rad {\nclass RankChoices;\n", "class RankChoices;"),
    edit("owner", DECL, """    std::shared_ptr<RankChoices> rank_choices_;
    int  advance_all(int mode, int round, bool from_proposal, int rows = -1, int sampled = 0);""",
         "std::shared_ptr<RankChoices> rank_choices_;"),
))


def accept(key, prefix):
    return edit(key, prefix + ACCEPT, prefix + "RAD_TRY(advance_all(ADV_ACCEPT, 0, false, -1, so.n_rows));",
                prefix + "RAD_TRY(advance_all(ADV_ACCEPT, 0, false, -1, so.n_rows));")


SOURCE = FilePatch(path="core/engine_draft.cpp", language="none", description="share picks and proposals", edits=(
    edit("include", '#include "engine_priv.h"', '#include "engine_priv.h"\n#include "bc_rank_choices.h"',
         '#include "bc_rank_choices.h"'),
    edit("init", "    if (!slots_host_) return RAD_E_NOMEM;", """    if (!slots_host_) return RAD_E_NOMEM;
    if (ranks_.size() > 1) rank_choices_ = std::make_shared<RankChoices>();""", "std::make_shared<RankChoices>()"),
    edit("end", "void Engine::step_state_fini() {", """void Engine::step_state_fini() {
    rank_choices_.reset();""", "rank_choices_.reset();"),
    edit("rows", DEF, DEF.replace("int rows)", "int rows, int sampled)"), "int rows, int sampled) {"),
    accept("plain", "        if (pipelining_) "),
    accept("serial", "        return RAD_OK;\n    }\n\n    "),
    accept("block", "    if (!block_drafting()) return RAD_OK;\n\n    "),
    edit("advance", STEP, """        if (rank_choices_) {
            RAD_TRY(rad_dev_set(rk.device));
            RAD_TRY(rank_choices_->before(a, sampled, i, ranks_.size(), cfg_.max_seqs, rk.ctx.stream()));
        }
        RAD_TRY(step_advance(a, rk.ctx.stream()));
        if (rank_choices_) {
            RAD_TRY(rank_choices_->after(a, i, cfg_.max_seqs, rk.ctx.stream()));
            RAD_TRY(rad_dev_set(ranks_[0]->device));
        }""", "rank_choices_->before("),
))

PATCHES = [HEADER, SOURCE]
