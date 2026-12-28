"""Context length and KV cache size defaults (RSC42)."""
from bigcherry.patcher import Edit, FilePatch


def _edit(edit_id, anchor, text, mode="insert_after", guard=None):
    return Edit(
        id=edit_id,
        anchor=anchor,
        mode=mode,
        text=text,
        guard=guard,
        expect_matches=1,
        max_span_lines=3,
        rationale="Anchored on the exact line of the composed source; a drift fails closed.",
    )


_FIELDS = """
    /* RSC42: --kv-cache-tokens states the KV pool in tokens over all sequences (0: the largest that fits). The other
     * three are the engine's own: the length an omitted --max-model-len asks for, why, and that it was derived. */
    int64_t     kv_cache_tokens = 0;
    int64_t     ctx_wanted = 0;
    const char* ctx_why = "model";
    bool        ctx_derived = false;"""

_OPTION = """        opt_int_z("--kv-cache-tokens", "N",
                "the KV cache's size in tokens over all sequences; 0, the largest that fits",
                &Config::kv_cache_tokens, 0, INT64_MAX, "0 (the largest that fits)"),
"""

_WANTED = """
    /* RSC42: the length an omitted --max-model-len asks for, from the engine's own resolved rotary. */
    if (cfg_.max_ctx == 0) {
        const RopeResolved rope = rope_resolve(meta_kv_k_, meta_kv_v_, "");
        const bc::context::Length want =
            bc::context::wanted(meta_.n_ctx_train, rope.type == "yarn", rope.factor, rope.orig);
        cfg_.ctx_wanted = want.tokens;
        cfg_.ctx_why = want.why;
    }"""

_DERIVE = """
    /* RSC42: a generator set its own length in declare() above and derives none. */
    if (cfg_.max_ctx == 0 && cfg_.ctx_wanted > 0) {
        cfg_.max_ctx = cfg_.ctx_wanted;
        cfg_.ctx_derived = true;
    } else if (const bc::context::Fitted len = bc::context::fit_length(cfg_.max_ctx, cfg_.kv_cache_tokens);
               !len.why.empty()) {
        /* RSC55: one session gets the whole stated cache. bc-serve lists every "setting lowered:" line. */
        cfg_.max_ctx = len.tokens;
        RAD_WARN("setting lowered: %s", len.why.c_str());
    }"""

_STATED_POOL = """                /* RSC42: a stated amount is the cache's ceiling, and its floor when it fits. */
                if (cfg_.kv_cache_tokens > 0) {
                    const int64_t all = probe.pool_mib_for_tokens(cfg_.kv_cache_tokens, f.capacity / MiB);
                    if (all >= 0) f.kv_ceiling = f.kv_one = std::max(all * MiB, fixed_up);
                    else f.kv_ceiling = f.capacity;
                }
"""

_SPARE = """
        /* RSC42: what a derived length adds past the trained one comes only from VRAM nothing else wants. */
        if (cfg_.ctx_derived && cfg_.kv_cache_tokens <= 0 && cfg_.max_ctx > ctx && vb.unusable > 0) {
            int64_t ceiling = 0;
            for (const auto& p : bc_kv_probes) ceiling = std::max(ceiling, p->ceiling(cfg_.max_ctx));
            const int64_t add = std::min(vb.unusable, std::max<int64_t>(ceiling - vb.kv, 0)) >> 20;
            vb.kv += add << 20;
            vb.unusable -= add << 20;
            vb.kv_ceiling = std::max(vb.kv_ceiling, ceiling);
            cfg_.vram_kv_mib += add;
        }"""

_LIMIT = """        /* RSC42: the served length, from what the least rank's KV pool holds. */
        {
            bc::context::cap_pools(bc_kv_probes, rank_cfg_, cfg_.kv_cache_tokens);
            const int64_t pool = bc::context::pool_tokens(bc_kv_probes, rank_cfg_, KVManager::kUnboundedTokens);
            /* RSC55: a stated amount that does not fit is lowered; every rank then comes down to the same count. */
            const bc::context::Fitted cache =
                bc::context::fit_pool(pool, cfg_.kv_cache_tokens, bc::context::block_tokens(bc_kv_probes));
            if (cache.refuse) {
                RAD_ERR("%s", cache.why.c_str());
                return RAD_E_NOMEM;
            }
            if (!cache.why.empty()) {
                cfg_.kv_cache_tokens = cache.tokens;
                for (Config& c : rank_cfg_) c.kv_cache_tokens = cache.tokens;
                bc::context::cap_pools(bc_kv_probes, rank_cfg_, cache.tokens);
                RAD_WARN("setting lowered: %s", cache.why.c_str());
            }
            /* The pools are final here: the rank receipt says what they cache (NCK27). */
            bc_plan_memory_note_cache(bc::context::pool_tokens(bc_kv_probes, rank_cfg_, KVManager::kUnboundedTokens));
            /* configure_kv holds a re-sized pool to the common count plan() sized it for: the stated amount now.
             * 0 means there is no common count to hold; it is never raised. */
            if (cfg_.kv_cache_tokens > 0 && kv_planned_tokens_ > 0)
                kv_planned_tokens_ = std::min(kv_planned_tokens_, cfg_.kv_cache_tokens);
            /* Only a length the config states: a model that sets its own during declare keeps it. */
            if (!cfg_.ctx_derived && (cfg_.kv_cache_tokens > 0 || cfg_.given.count("--max-model-len"))) {
                /* Without a stated amount the pool itself bounds a stated length (0: nothing paged bounds it). */
                const bc::context::Fitted len = bc::context::fit_length(
                    cfg_.max_ctx, cfg_.kv_cache_tokens > 0 ? cfg_.kv_cache_tokens : pool);
                if (!len.why.empty()) {
                    cfg_.max_ctx = len.tokens;
                    for (Config& c : rank_cfg_) c.max_ctx = len.tokens;
                    RAD_WARN("setting lowered: %s", len.why.c_str());
                }
            }
            if (cfg_.ctx_derived) {
                const bc::context::Length served =
                    bc::context::limit({cfg_.ctx_wanted, cfg_.ctx_why}, pool, cfg_.kv_cache_tokens);
                cfg_.max_ctx = served.tokens;
                for (Config& c : rank_cfg_) c.max_ctx = served.tokens;
                RAD_INFO("context limit: %lld tokens (%s)", (long long)served.tokens, served.why);
            } else if (cfg_.given.count("--max-model-len")) {
                RAD_INFO("context limit: %lld tokens (explicit)", (long long)cfg_.max_ctx);
            }
            // RSC55. Use each rank's paged planner, including fixed groups and mover spares.
            for (size_t i = 0; i < facts.size(); ++i) {
                auto& m = ranks_[i]->bc_memory;
                const auto& f = facts[i];
                int64_t available = per_card ? vb.per_card[i].claimable : vb.claimable;
                if (!per_card && !broker_ && cfg_.vram_claim <= 0) {
                    // The common budget combines the worst terms across ranks. Price this
                    // rank alone with the same charges as vram_budget_resolve's per_card.
                    const int64_t head = std::max(vram_budget_headroom_mib(cfg_, i) * kMiB, f.host_reserve);
                    const int64_t held = std::max<int64_t>(f.capacity - f.free - f.held_out, 0);
                    const int64_t queues = (int64_t)f.n_queues * f.queue_bytes + f.queue_scratch;
                    available = f.capacity - held - vb.drift - head - f.arena - f.staging -
                                queues - f.prefetch - f.host_pinned;
                }
                // All resident means no off-card experts and therefore no prefill staging ring.
                m.claimable = available;
                m.stated = cfg_.kv_cache_tokens > 0;
                const int64_t weights = f.statics + (cfg_.draft_expert_placement == "host"
                    ? expert_vram_floor_draft_hosted(wfs[i], 0) : expert_vram_floor(wfs[i], 0));
                m.all_weights = ((weights + kMiB - 1) / kMiB) * kMiB;
                const auto price = [&](int64_t tokens) -> int64_t {
                    if (tokens <= 0) return -1;
                    const auto mib = bc_kv_probes[i]->pool_mib_for_tokens(tokens, f.capacity / kMiB);
                    return mib < 0 ? -1 : mib * kMiB;
                };
                m.session_kv = price(cfg_.max_ctx);
                m.requested_kv = cfg_.kv_cache_tokens > 0 ? price(cfg_.kv_cache_tokens) : m.session_kv;
            }
        }
"""

PATCHES = (
    FilePatch(path="tests/config_test.cpp", language="none", description="Inventory value for the token ceiling", edits=(
        _edit("context-test-token-limit", r'^        \{ "--max-num-seqs", \{ "4" \} \},$',
              '\n        { "--kv-cache-tokens", { "8192" } },', guard=r'\{ "--kv-cache-tokens",'),
    )),
    FilePatch(
        path="core/rad_core.h",
        language="none",
        description="Config fields for the derived context length and kv-cache-tokens.",
        edits=(_edit("context-fields",
                     r"^    int64_t max_ctx = 0;               /\* 0 = the model's training context \*/$",
                     _FIELDS, guard=r"int64_t     kv_cache_tokens = 0;"),),
    ),
    FilePatch(
        path="core/config.cpp",
        language="none",
        description="The --kv-cache-tokens option (native YAML key kv-cache-tokens).",
        edits=(_edit("kv-cache-tokens-option", r'^        opt_custom\("--rope-scaling", "SPEC",$',
                     _OPTION, mode="insert_before", guard=r'"--kv-cache-tokens"'),),
    ),
    FilePatch(
        path="core/engine_bringup.cpp",
        language="none",
        description="Derive the context length, size the KV cache by it and report the served limit.",
        edits=(
            _edit("context-include", r'^#include "format/rope_override\.h"$', '\n#include "context_limit.h"',
                  guard=r'#include "context_limit\.h"'),
            _edit("context-build-ctx",
                  r"^    bc\.max_ctx    = cfg_\.max_ctx \? cfg_\.max_ctx : meta_\.n_ctx_train;$",
                  "    bc.max_ctx    = cfg_.max_ctx ? cfg_.max_ctx\n"
                  "                  : cfg_.ctx_wanted ? cfg_.ctx_wanted : meta_.n_ctx_train;",
                  mode="replace", guard=r": cfg_\.ctx_wanted \? cfg_\.ctx_wanted"),
            _edit("context-wanted", r"^    RAD_TRY\(read_metadata\(\)\);$", _WANTED,
                  guard=r"bc::context::wanted\("),
            _edit("context-derive", r"^    RAD_TRY\(declare\(\)\);$", _DERIVE,
                  guard=r"cfg_\.ctx_derived = true;"),
            _edit("context-floor",
                  r"(?<=bc_kv_probes;   /\* rad0011: plan\(\)'s probe of each rank \*/\n)"
                  r"        const int64_t ctx = cfg_\.max_ctx \? cfg_\.max_ctx : meta_\.n_ctx_train;$",
                  "        const int64_t ctx = cfg_.ctx_derived\n"
                  "            ? bc::context::floor_tokens(cfg_.max_ctx, meta_.n_ctx_train, cfg_.kv_cache_tokens)\n"
                  "            : cfg_.max_ctx ? cfg_.max_ctx : meta_.n_ctx_train;",
                  mode="replace", guard=r"bc::context::floor_tokens\("),
            _edit("context-stated-pool", r"^                kv_floor = std::max\(kv_floor, f\.kv_one\);$",
                  _STATED_POOL, mode="insert_before", guard=r"RSC42: a stated amount"),
            _edit("context-spare", r"^        RAD_TRY\(vram_budget_resolve\(cfg_, facts, &vb\)\);$", _SPARE,
                  guard=r"RSC42: what a derived length adds"),
            _edit("context-limit",
                  r"^        /\* Each rank's own ring, above every planned buffer, as the common one is placed above\. \*/$",
                  _LIMIT, mode="insert_before", guard=r"RSC42: the served length"),
        ),
    ),
    FilePatch(
        path="core/bc_plan_memory.cpp",
        language="none",
        description="The rank receipt carries a derived context length (0: the config stated one).",
        edits=(
            _edit("context-receipt-state", r"^std::string g_rank_ngram_placement;$",
                  "\nint64_t g_rank_context = 0;", guard=r"int64_t g_rank_context"),
            _edit("context-receipt-note",
                  r"^    if \(!bc_plan::rank_measure_out\(\)\.empty\(\)\) \{\n        const auto bdfs",
                  "    if (!rank_cfg.empty() && rank_cfg.front().ctx_derived) g_rank_context = rank_cfg.front().max_ctx;\n",
                  mode="insert_before", guard=r"g_rank_context = rank_cfg\.front\(\)\.max_ctx"),
            _edit("context-receipt-write",
                  r'^                              \{"ngram_placement", g_rank_ngram_placement\},$',
                  '\n                              {"context_tokens", g_rank_context},',
                  guard=r'\{"context_tokens", g_rank_context\}'),
        ),
    ),
)
