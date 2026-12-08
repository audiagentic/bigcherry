"""Opt-in, target-chosen matched-prefix evidence for DFlash2.

Use Radiance's existing query-phase buffer probe to capture candidate IDs
and unary logits at INFO level, without turning on a broad trace. A matched
target draw is logged only for a position on the accepted-prefix path.
"""
import re

from bigcherry.patcher import Edit, FilePatch

BEFORE = '''            so.accepted[i] = acc;
            so.token[i]    = out[acc];
            so.eos[i]      = vocab_ && vocab_->is_eog(so.token[i]) ? 1 : 0;
'''
AFTER = '''            so.accepted[i] = acc;
            so.token[i]    = out[acc];
            so.eos[i]      = vocab_ && vocab_->is_eog(so.token[i]) ? 1 : 0;
            /* BC_ENG14_CANDIDATE_RECALL: target draws only on the matched draft prefix.
             * The existing query-phase RADIANCE_DUMP_BUF provides df_cand and df_unary.
             * This opt-in join is intentionally limited to chain verification. */
            static const bool recall = [] {
                const char* flag = std::getenv("RADIANCE_CANDIDATE_RECALL");
                const char* dump = std::getenv("RADIANCE_DUMP_BUF");
                return flag && std::strcmp(flag, "1") == 0 && dump && *dump;
            }();
            if (recall && !tree) {
                std::string proposed;
                for (int32_t j = 0; j < e.n_spec; ++j)
                    proposed += fmt("%s%d", j ? "," : "", (int)e.draft[j]);
                RAD_INFO("candidate-recall step=%d seq=%llu depth=%d accepted=%d draft=%s",
                         b->step, (unsigned long long)e.seq, (int)e.n_spec,
                         (int)acc, proposed.c_str());
                for (int32_t j = 0; j < e.n_spec && j <= acc; ++j)
                    RAD_INFO("candidate-recall-pos step=%d seq=%llu pos=%d draft=%d target=%d",
                             b->step, (unsigned long long)e.seq, (int)(j + 1),
                             (int)e.draft[j], (int)so.rows[(size_t)so.first_row[i] + j]);
            }
'''
PROBE_BEFORE = '''    if ((int)log_level() < (int)Log::Trace) return;
    static const char* const names = std::getenv("RADIANCE_DUMP_BUF");
'''
PROBE_AFTER = '''    /* BC_ENG14_REUSE_DUMP: the existing dump's binary query rows, without
     * enabling verbose logs (which also include prompt token IDs). */
    const bool trace = (int)log_level() >= (int)Log::Trace;
    static const bool recall = [] {
        const char* flag = std::getenv("RADIANCE_CANDIDATE_RECALL");
        const char* dump = std::getenv("RADIANCE_DUMP_BUF");
        return flag && std::strcmp(flag, "1") == 0 && dump && *dump;
    }();
    if (!trace && (!recall || std::strcmp(phase, "query") != 0)) return;
    static const char* const names = std::getenv("RADIANCE_DUMP_BUF");
'''
ONLY_BEFORE = '''        if (want.empty()) continue;

        /* Weights match the same names, to check that the loader put the right checkpoint tensor
'''
ONLY_AFTER = '''        if (want.empty()) continue;
        /* BC_ENG14_NO_PROMPTS: in non-trace candidate mode only candidate IDs,
         * unary scores and proposal IDs may be written; never activations. */
        if (!trace && want != "df_cand" && want != "df_unary" &&
            want != "dflash_tokens") continue;

        /* Weights match the same names, to check that the loader put the right checkpoint tensor
'''

PATCHES = (
    FilePatch(
        path="core/engine.cpp", language="none",
        description="Matched-prefix target draw and proposal for each speculative sequence",
        edits=(Edit(
            id="eng14-matched-target",
            anchor=re.escape(BEFORE), mode="replace", text=AFTER,
            guard=re.escape("BC_ENG14_CANDIDATE_RECALL"),
            expect_matches=1, max_span_lines=5,
            rationale="Target tokens at reached positions only; no prompt text or device readback while disabled.",
        ),),
    ),
    FilePatch(
        path="core/engine_probe.cpp", language="none",
        description="Reuse existing query dump in INFO logging mode without exposing prompt data",
        edits=(
            Edit(id="eng14-reuse-dump", anchor=re.escape(PROBE_BEFORE), mode="replace",
                 text=PROBE_AFTER, guard=re.escape("BC_ENG14_REUSE_DUMP"),
                 expect_matches=1, max_span_lines=4,
                 rationale="Reuse native buffer reads and file format instead of adding a second device trace path."),
            Edit(id="eng14-no-prompts", anchor=re.escape(ONLY_BEFORE), mode="replace",
                 text=ONLY_AFTER, guard=re.escape("BC_ENG14_NO_PROMPTS"),
                 expect_matches=1, max_span_lines=5,
                 rationale="At INFO level the opt-in path can dump only DFlash2 candidates, unary logits and proposals."),
        ),
    ),
)
