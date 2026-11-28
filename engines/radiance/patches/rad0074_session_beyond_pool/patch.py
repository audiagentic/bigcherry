"""RSC17 step 3: start-up reports the most the KV cache holds, per rank and for one session."""
from __future__ import annotations
import re
from bigcherry.patcher import Edit, FilePatch

_REPORT_ANCHOR = r"""^                              : "nothing is lent: it is all the cache's"\);$"""

_REPORT = """
        /* BC_RSC17_KV_CAPACITY: the most the cache can really hold, per rank, in tokens: what the
         * ranks carved, with lent blocks. The pool is shared by all sequences, so one sequence
         * alone can reach it. */
        if (bytes > 0 && tokens > 0) {
            for (size_t i = 0; i < ranks_.size(); ++i) {
                const KVManager& rk = ranks_[i]->kv;
                int64_t rank_bytes = 0, rank_tokens = 0;
                for (const KVGroupPlan& p : rk.plans()) {
                    rank_bytes += rk.pool_bytes_carved(p.index);
                    if (!p.paged() || (p.kind == RAD_KV_WINDOW && !p.runtime_win) ||
                        p.block_size <= 0)
                        continue;
                    const int64_t t = p.n_blocks * p.block_size;
                    if (rank_tokens == 0 || t < rank_tokens) rank_tokens = t;
                }
                RAD_INFO("kv capacity: rank %zu (card %d): %lld tokens in %s of KV cache", i,
                         ranks_[i]->device, (long long)rank_tokens, humanb(rank_bytes).c_str());
            }
            if (tokens < mlen)
                RAD_WARN("kv capacity: one session can hold up to %lld tokens (prompt plus reply), "
                         "below --max-model-len %lld: a longer prompt is refused and a longer "
                         "reply fails with kv_exhausted",
                         (long long)tokens, (long long)mlen);
            else
                RAD_INFO("kv capacity: %lld tokens in all, %.2f sessions of --max-model-len %lld; "
                         "one session is limited to --max-model-len",
                         (long long)tokens, (double)tokens / (double)mlen, (long long)mlen);
        }"""

PATCHES = (
    FilePatch(path="core/engine_bringup.cpp", language="none",
              description="report the KV capacity per rank and the largest session it holds", edits=(
        Edit(id="kv-capacity-report", anchor=_REPORT_ANCHOR, mode="insert_after", text=_REPORT,
             guard=re.escape("BC_RSC17_KV_CAPACITY"), expect_matches=1, max_span_lines=1,
             rationale="the end of the whole-pool capacity line, where tokens and the context limit are in scope"),
    )),
)
