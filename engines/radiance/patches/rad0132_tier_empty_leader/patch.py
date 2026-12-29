"""The host KV tier with a leading rank that keeps no cache (NemoChonk's 0,0,1 layout)."""
import re

from bigcherry.patcher import Edit, FilePatch

RATIONALE = 'A rank that leads the host tier may keep no KV cache of its own; it still chooses the block ids every rank restores into.'

MEM_TEST_FILE = FilePatch(path="tests/bc_rad0132_mem_test.inc", language="none", create=True, description="the host tier under a leader with no cache", edits=(
    Edit(id="bc-tier-empty-leader-test-file", anchor=r"\A", mode="insert_after", guard=re.escape("/* NemoChonk's layout: rank 0 leads (it owns the ids and reports) and only the last rank holds KV. */"), text=(
    "/* NemoChonk's layout: rank 0 leads (it owns the ids and reports) and only the last rank holds KV. */\n"
    'TEST(host_prefix_reuse_survives_a_leader_with_only_zero_groups) {\n'
    '    for (int world : {2, 3}) {\n'
    '        TransferCase tc;\n'
    '        tc.world = world;\n'
    '        tc.empty_leader = true;\n'
    '        tc.verify = true;\n'
    '        run_transfer(tc);\n'
    '        tc.fragment = true;\n'
    '        run_transfer(tc);\n'
    '    }\n'
    '}\n'
    )),
))

PATCHES = (
    FilePatch(path='core/engine_kv.cpp', language='none', edits=(
        Edit(id='bc-tier-empty-leader-engine_kv-0', mode='replace', expect_matches=1,
             rationale=RATIONALE, max_span_lines=7,
             anchor='\\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ /\\*\\ The\\ mover\\ is\\ off\\ but\\ the\\ bookkeeping\\ stays:\\ close\\(\\)\\ forgets\\ the\\ entry\\ and\\\n\\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\*\\ snapshot\\ sizes\\ that\\ session\\ sizes\\ are\\ computed\\ from,\\ so\\ re\\-configure\\ with\\\n\\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\*\\ zero\\ caps\\.\\ \\*/\\\n\\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ T\\.close\\(\\);\\\n\\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ tc\\.host_cap_bytes\\ =\\ 0;\\\n\\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ RAD_TRY\\(T\\.configure\\(tc\\)\\);\\\n',
             text='                    /* The mover is off but the bookkeeping stays: close() forgets the entry and\n                     * snapshot sizes that session sizes are computed from, so re-configure with\n                     * zero caps. */\n                    RAD_WARN("kv tiers: the host tier was asked for (--prefix-cache-mib %lld) and is OFF: a "\n                             "rank could not set up its transfer. Conversations that leave VRAM are lost.",\n                             (long long)cfg_.prefix_cache_mib);\n                    T.close();\n                    tc.host_cap_bytes = 0;\n                    RAD_TRY(T.configure(tc));\n',
             guard='\\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ RAD_WARN\\("kv\\ tiers:\\ the\\ host\\ tier\\ was\\ asked\\ for\\ \\(\\-\\-prefix\\-cache\\-mib\\ %lld\\)\\ and\\ is\\ OFF:\\ a\\ "'),
    )),
    FilePatch(path='core/engine_server.cpp', language='none', edits=(
        Edit(id='bc-tier-empty-leader-engine_server-0', mode='replace', expect_matches=1,
             rationale=RATIONALE, max_span_lines=8,
             anchor='\\ \\ \\ \\ \\ \\ \\ \\ for\\ \\(const\\ KVGroupInfo\\&\\ kg\\ :\\ ranks_\\[0\\]\\->program\\.kv_groups\\)\\\n\\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ if\\ \\(kg\\.block_size\\ >\\ 0\\)\\ \\{\\ o\\.kv_block_size\\ =\\ kg\\.block_size;\\ break;\\ \\}\\\n\\ \\ \\ \\ \\ \\ \\ \\ o\\.prefix_cache\\ =\\ cfg_\\.prefix_cache;\\\n\\ \\ \\ \\ \\ \\ \\ \\ o\\.prefix_cache_mib\\ =\\ cfg_\\.prefix_cache_mib;\\\n\\ \\ \\ \\ \\}\\\n\\ \\ \\ \\ o\\.model_path\\ =\\ cfg_\\.model;\\\n\\ \\ \\ \\ /\\*\\ An\\ embedding\\ model\\ samples\\ nothing,\\ so\\ it\\ has\\ no\\ logprobs\\ to\\ give\\.\\ \\*/\\\n',
             text='        for (const KVGroupInfo& kg : ranks_[0]->program.kv_groups)\n            if (kg.block_size > 0) { o.kv_block_size = kg.block_size; break; }\n        o.prefix_cache = cfg_.prefix_cache;\n        /* The tier that runs, not the one asked for. */\n        o.prefix_cache_mib = ranks_[0]->tiers.host_on() ? cfg_.prefix_cache_mib : 0;\n    }\n    o.model_path = cfg_.model;\n    /* An embedding model samples nothing, so it has no logprobs to give. */\n',
             guard='\\ \\ \\ \\ \\ \\ \\ \\ o\\.prefix_cache_mib\\ =\\ ranks_\\[0\\]\\->tiers\\.host_on\\(\\)\\ \\?\\ cfg_\\.prefix_cache_mib\\ :\\ 0;'),
    )),
    FilePatch(path='core/runtime/tierexec.cpp', language='none', edits=(
        Edit(id='bc-tier-empty-leader-tierexec-0', mode="replace", expect_matches=1, rationale=RATIONALE,
         max_span_lines=3, anchor=re.escape('    /* Only a follower with an explicit zero declaration for every block can\n     * take part without a local shard. The leader still owns the logical ids.\n'),
         text='    /* A rank with an explicit zero declaration for every block takes part without a local\n     * shard. The leader, shard or not, still chooses the logical ids and reports each job.\n', guard=re.escape('    /* A rank with an explicit zero declaration for every block takes part without a local\n     * shard. The leader, shard or not, still chooses the logical ids and reports each job.')),
    Edit(id='bc-tier-empty-leader-tierexec-0-part2', mode="replace", expect_matches=1, rationale=RATIONALE,
         max_span_lines=2, anchor=re.escape('        if (leader_ || slot_bytes_ <= 0 || gi_.size() != groups.size() ||\n'),
         text='        if (slot_bytes_ <= 0 || gi_.size() != groups.size() ||\n', guard=re.escape('        if (slot_bytes_ <= 0 || gi_.size() != groups.size() ||')),
    Edit(id='bc-tier-empty-leader-tierexec-0-part3', mode="replace", expect_matches=1, rationale=RATIONALE,
         max_span_lines=2, anchor=re.escape('        report_ = "kv tier transfer: no local cache blocks on this follower";\n'),
         text='        report_ = fmt("kv tier transfer: no local cache blocks on this %s", leader_ ? "leader" : "follower");\n', guard=re.escape('        report_ = fmt("kv tier transfer: no local cache blocks on this %s", leader_ ? "leader" : "follower");')),
        Edit(id='bc-tier-empty-leader-tierexec-1', mode="replace", expect_matches=1, rationale=RATIONALE,
         max_span_lines=2, anchor=re.escape('        if (p2p_in || from || slice) return RAD_E_UNSUPPORTED;\n'),
         text='        if (p2p_in || from || slice) return RAD_E_UNSUPPORTED;\n        /* A leader without a shard still chooses the ids the other ranks write into. */\n        if (leader_ && !reserved) reserve_restore(jobs);\n', guard=re.escape('        if (p2p_in || from || slice) return RAD_E_UNSUPPORTED;\n        /* A leader without a shard still chooses the ids the other ranks write into. */\n        if (leader_ && !reserved) reserve_restore(jobs);')),
    Edit(id='bc-tier-empty-leader-tierexec-1-part2', mode="replace", expect_matches=1, rationale=RATIONALE,
         max_span_lines=2, anchor=re.escape('        for (size_t i = 0; i < jobs.size() && jobs[i].blocks.size() == gi_.size(); ++i)\n'),
         text='        for (size_t i = 0; i < jobs.size() && jobs[i].blocks.size() == gi_.size(); ++i) {\n            jobs[i].started = true;\n', guard=re.escape('        for (size_t i = 0; i < jobs.size() && jobs[i].blocks.size() == gi_.size(); ++i) {\n            jobs[i].started = true;')),
    Edit(id='bc-tier-empty-leader-tierexec-1-part3', mode="replace", expect_matches=1, rationale=RATIONALE,
         max_span_lines=4, anchor=re.escape('        return RAD_OK;\n    }\n    if (p2p_in) {\n'),
         text='        }\n        return RAD_OK;\n    }\n    if (p2p_in) {\n', guard=re.escape('        }\n        return RAD_OK;\n    }\n    if (p2p_in) {')),
    )),
    FilePatch(path='tests/mem_test.cpp', language='none', edits=(
        Edit(id='bc-tier-empty-leader-mem_test-0', mode='replace', expect_matches=1,
             rationale=RATIONALE, max_span_lines=7,
             anchor="\\ \\ \\ \\ \\ \\*\\ the\\ slot,\\ the\\ staging\\ entry\\ and\\ the\\ jobs\\ all\\ go\\ by\\ the\\ entry's\\ blocks\\.\\ \\*/\\\n\\ \\ \\ \\ bool\\ mixed\\ =\\ false;\\\n\\ \\ \\ \\ bool\\ empty_follower\\ =\\ false;\\\n\\};\\\nstatic\\ void\\ run_transfer\\(const\\ TransferCase\\&\\ tc\\)\\ \\{\\\n\\ \\ \\ \\ const\\ int\\ world\\ =\\ tc\\.world;\\\n",
             text="     * the slot, the staging entry and the jobs all go by the entry's blocks. */\n    bool mixed = false;\n    bool empty_follower = false;\n    bool empty_leader = false;          /* rank 0 holds no KV; the last rank does */\n};\nstatic void run_transfer(const TransferCase& tc) {\n    const int world = tc.world;\n",
             guard='\\ \\ \\ \\ bool\\ empty_leader\\ =\\ false;\\ \\ \\ \\ \\ \\ \\ \\ \\ \\ /\\*\\ rank\\ 0\\ holds\\ no\\ KV;\\ the\\ last\\ rank\\ does\\ \\*/'),
        Edit(id='bc-tier-empty-leader-mem_test-1', mode='replace', expect_matches=1,
             rationale=RATIONALE, max_span_lines=14,
             anchor="\\ \\ \\ \\ \\ \\ \\ \\ \\ \\*\\ replicated\\ attention\\ group,\\ which\\ leaves\\ that\\ rank's\\ own\\ window\\ empty\\.\\ \\*/\\\n\\ \\ \\ \\ \\ \\ \\ \\ if\\ \\(zero_last\\ \\&\\&\\ r\\ ==\\ world\\ \\-\\ 1\\)\\ groups\\[tc\\.replicated\\ \\?\\ 2\\ :\\ 1\\]\\.zero\\ =\\ true;\\\n\\ \\ \\ \\ \\ \\ \\ \\ if\\ \\(tc\\.empty_follower\\ \\&\\&\\ r\\ ==\\ world\\ \\-\\ 1\\)\\ groups\\[1\\]\\.zero\\ =\\ groups\\[2\\]\\.zero\\ =\\ true;\\\n\\ \\ \\ \\ \\ \\ \\ \\ if\\ \\(tc\\.replicated\\)\\ groups\\[1\\]\\.replicated\\ =\\ true;\\\n\\ \\ \\ \\ \\ \\ \\ \\ if\\ \\(tc\\.mixed\\)\\ groups\\[2\\]\\.block_size\\ =\\ 8;\\\n\\ \\ \\ \\ \\ \\ \\ \\ if\\ \\(tc\\.empty_follower\\ \\&\\&\\ r\\ ==\\ world\\ \\-\\ 1\\)\\ \\{\\\n\\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ //\\ Mirror\\ configure_kv:\\ an\\ empty\\ follower\\ inherits\\ the\\ leader's\\\n\\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ //\\ block\\ count\\ before\\ it\\ carves\\ its\\ logical\\ tables\\.\\\n\\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ auto\\&\\ follower\\ =\\ \\*fx\\.back\\(\\);\\\n\\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ const\\ auto\\*\\ lead\\ =\\ fx\\.front\\(\\)\\->kv\\.plan\\(1\\);\\\n\\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ REQUIRE\\(lead\\ !=\\ nullptr\\);\\\n\\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ REQUIRE_EQ\\(configure_pools\\(follower\\.pools,\\ follower\\.cfg\\),\\ RAD_OK\\);\\\n\\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ REQUIRE_EQ\\(follower\\.kv\\.plan_groups\\(groups,\\ follower\\.cfg\\),\\ RAD_OK\\);\\\n",
             text="         * replicated attention group, which leaves that rank's own window empty. */\n        if (zero_last && r == world - 1) groups[tc.replicated ? 2 : 1].zero = true;\n        if (tc.empty_follower && r == world - 1) groups[1].zero = groups[2].zero = true;\n        if (tc.empty_leader && r < world - 1) groups[1].zero = groups[2].zero = true;\n        if (tc.replicated) groups[1].replicated = true;\n        if (tc.mixed) groups[2].block_size = 8;\n        if ((tc.empty_follower && r == world - 1) || (tc.empty_leader && r < world - 1)) {\n            // Mirror configure_kv: a rank with no cache of its own inherits the\n            // block count of one that keeps it before it carves its logical tables.\n            auto& follower = *fx.back();\n            Fixture owner;              /* a leader with no cache has no earlier rank to ask */\n            if (tc.empty_leader) {\n                owner.cfg.checkpoint_slots = 0;\n                REQUIRE_EQ(owner.build_groups(two_paged_groups()), RAD_OK);\n            }\n            const auto* lead = (tc.empty_leader ? owner : *fx.front()).kv.plan(1);\n            REQUIRE(lead != nullptr);\n            REQUIRE_EQ(configure_pools(follower.pools, follower.cfg), RAD_OK);\n            REQUIRE_EQ(follower.kv.plan_groups(groups, follower.cfg), RAD_OK);\n",
             guard='\\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ Fixture\\ owner;\\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ \\ /\\*\\ a\\ leader\\ with\\ no\\ cache\\ has\\ no\\ earlier\\ rank\\ to\\ ask\\ \\*/'),
        Edit(id="bc-tier-empty-leader-mem_test-2", mode="replace", expect_matches=1, rationale=RATIONALE, max_span_lines=5,
             anchor=r"RAD_E_UNSUPPORTED\);(?=\n    \}\n\n    /\* Skew)", text="RAD_OK);   /* BC: the leader keeps no cache */",
             guard=re.escape("RAD_OK);   /* BC: the leader keeps no cache */")),
        Edit(id="bc-tier-empty-leader-mem_test-4", anchor=r"\Z", mode="insert_after", expect_matches=1,
         text='#include "bc_rad0132_mem_test.inc"\n', guard=re.escape('#include "bc_rad0132_mem_test.inc"'),
         rationale="the empty-leader test: one line at the end, so no upstream change can move it"),
    )), MEM_TEST_FILE)
