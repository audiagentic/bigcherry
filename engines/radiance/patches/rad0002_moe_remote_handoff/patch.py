"""Radiance 1.7.0: GPU-lane remote whole-expert MoE hand-off, as thin hooks into one BigCherry-owned extension point.

The component's engine/ directory owns the implementation, ABI and test fakes.
The shadow compare and mask-only diagnostics are rad0004.
"""

from bigcherry.patcher import Edit, FilePatch

PATCHES = (
    FilePatch(
        path="arch/common/rad_block_moe_q.h",
        description="Call the remote-MoE extension point from the MoE block: declare, publish, merge, all-reduce.",
        edits=(
            Edit(
                id="bc-remote-adopt-moe",
                anchor=r"^    g = geom; c = src\.cfg; w = wire; layer = l;$",
                text="\n    g.bc_remote = bc_moe_remote_of_build(b);",
                guard=r"^    g\.bc_remote = bc_moe_remote_of_build\(b\);",
                expect_matches=1,
                rationale="MoeQ keeps its own copy of the geometry; this is the line that takes it.",
            ),
            Edit(
                id="include-bc-moe-remote-block",
                anchor=r'^#include "rad_device\.h"$',
                text='\n#include "bc_moe_remote_block.h"',
                guard=r'^#include "bc_moe_remote_block\.h"$',
                expect_matches=1,
                rationale="The device include is unique in this header and sits with architecture dependencies.",
            ),
            Edit(
                id="bc-remote-member",
                anchor=r"^[ \t]*rad_op op_ar = 0, op_add = 0;$",
                text="\n    BcMoeRemote bc_remote;",
                guard=r"^[ \t]*BcMoeRemote bc_remote;$",
                expect_matches=1,
                rationale="The output op declaration is the unique home of the block's per-layer mailbox state.",
            ),
            Edit(
                id="bc-remote-declare",
                anchor=r"^[ \t]*\{w\.x, w\.h\.x\}, \{w\.x\}\);$",
                text="\n    RAD_ARCH_TRY(bc_remote.declare(b, *this, reg, l));",
                guard=r"RAD_ARCH_TRY\(bc_remote\.declare\(b, \*this, reg, l\)\);",
                expect_matches=1,
                rationale="The end of the residual add declaration: reg[] (the runtime slots) is final and the gathered output buffers exist.",
            ),
            Edit(
                id="bc-remote-declare-publish",
                anchor=r"^    if \(!gin_q \|\| !gin_s \|\| g\.n_embd % gin_g\) return RAD_E_INVAL;$",
                text=(
                    "\n    RAD_ARCH_TRY(bc_remote.declare_publish(b, *this, l,"
                    "\n        (c.expert_rot ? gin_q != w.hr.q || gin_s != w.hr.s"
                    "\n                      : gin_q != w.h.q || gin_s != w.h.s) ? &nm : nullptr));"
                ),
                guard=r"RAD_ARCH_TRY\(bc_remote\.declare_publish\(b, \*this, l,",
                expect_matches=1,
                rationale="Declare scratch and publish at their issue position, with a separate E4M3 pair when the local pair differs.",
            ),
            Edit(
                id="bc-remote-after-route-inverse",
                anchor=r"^    const bool sh_first = shared && gu_trellis && rows \* k >= kSharedFirstRows;$",
                mode="insert_before",
                text=(
                    "    bc_remote.after_route(c_, *this, T, r0, rows, ecnt,\n"
                    "                          scatter_inv ? brows(w.inv, rows * k) : RAD_NONE);\n"
                ),
                guard=r"bc_remote\.after_route\(c_, \*this, T, r0, rows, ecnt,",
                expect_matches=1,
                rationale="The remasked scatter must write the same inverse slot table as the original scatter.",
            ),
            Edit(
                id="bc-remote-merge",
                anchor=r"^[ \t]*if \(op_combine \|\| !gather_taken\(g, T, gather_out_rows, gather_out_rows6\)\)$",
                mode="replace",
                text="    if (!bc_remote.merge(c_, *this, T, r0, rows) && (op_combine || !gather_taken(g, T, gather_out_rows, gather_out_rows6)))",
                guard=r"if \(!bc_remote\.merge\(c_, \*this, T, r0, rows\) &&",
                expect_matches=1,
                rationale="The pass's single gather guard: a handed-off step merges instead of gathering.",
            ),
            Edit(
                id="bc-remote-issues-ar",
                anchor=r"^[ \t]*return op_ar && !ar_taken\(g, T, ar_out, ar_out_take\);$",
                mode="replace",
                text="        return op_ar && (bc_remote.forces_ar(*this, T) || !ar_taken(g, T, ar_out, ar_out_take));",
                guard=r"return op_ar && \(bc_remote\.forces_ar\(\*this, T\) \|\|",
                expect_matches=1,
                rationale="issues_ar is the one place every caller (pass and the pipelined prefill callers) asks whether the block runs its own all-reduce; a handed-off step that does not fuse must when a HyperConn write follows, since that write then leaves the reduction (RAD49).",
            ),
        ),
    ),
    FilePatch(
        path="arch/common/rad_block_hc.h",
        description="Keep HyperConn's fused gather / reducing write off on a handed-off step of a MoE-fed connection that does not fuse.",
        edits=(
            Edit(
                id="bc-remote-adopt-hc",
                anchor=r"^    g = geom; c = cfg; w = wire;$",
                text="\n    g.bc_remote = bc_moe_remote_of_build(b);",
                guard=r"^    g\.bc_remote = bc_moe_remote_of_build\(b\);",
                expect_matches=1,
                rationale="HyperConn must see the same generation as the MoE block, from its own geometry copy.",
            ),
            Edit(
                id="include-bc-moe-remote-block-hc",
                anchor=r'^#include "rad_linear\.h"$',
                text='\n#include "bc_moe_remote_block.h"',
                guard=r'^#include "bc_moe_remote_block\.h"$',
                expect_matches=1,
                rationale="The fp8 include is the unique architecture dependency line in this header.",
            ),
            Edit(
                id="bc-remote-source-layer",
                anchor=r"^        int64_t rows = 0;[^\n]*$",
                text="\n        bool bc_remote_layer = true; /* false when the MoE block declares no remote mailbox */",
                guard=r"bool bc_remote_layer = true;",
                expect_matches=1,
                rationale="The gather source must tell HyperConn whether this particular MoE layer declared a remote mailbox, or a locally served layer loses its reducing write when the global handoff is enabled.",
            ),
            Edit(
                id="bc-remote-takes-ar",
                anchor=r"^[ \t]*bool takes_ar\(int64_t T\) const \{ return ar_write\(T\) != 0; \}$",
                mode="replace",
                text="    bool takes_ar(int64_t T) const { return ar_write(T) != 0 && !bc_moe_remote_hc_open(gsrc.top_k, gsrc.bc_remote_layer, g, T, gather_rows, gather_rows6); }",
                guard=r"!bc_moe_remote_hc_open\(gsrc\.top_k, gsrc\.bc_remote_layer, g, T, gather_rows, gather_rows6\)",
                expect_matches=1,
                rationale="write() reaches the gather form through takes_gather() = takes_ar() && ..., and the reducing write through takes_ar(), so this one predicate closes both for a MoE-fed connection.",
            ),
        ),
    ),
    FilePatch(
        path="arch/qwen4exp_fp8/rad_block_mtp_hc.h",
        description="Carry MTP source-layer mailbox declaration to HyperConn so a local layer keeps its reduction.",
        edits=(
            Edit(
                id="bc-remote-mtp-layer",
                anchor=r"^        gs\.rows   = mlp\.c\.rows;$",
                text="\n        gs.bc_remote_layer = mlp.bc_remote.publish != 0;",
                guard=r"gs\.bc_remote_layer = mlp\.bc_remote\.publish != 0;",
                expect_matches=1,
                rationale="The MTP block's declared remote path determines whether its HyperConn write can omit the reducing gather.",
            ),
        ),
    ),
    FilePatch(
        path="arch/qwen4exp_fp8/qwen4exp_fp8.cpp",
        description="Carry trunk source-layer mailbox declaration to HyperConn so a local layer keeps its reduction.",
        edits=(
            Edit(
                id="bc-remote-qwen4-layer",
                anchor=r"^            gs\.rows   = lay\.mlp\.c\.rows;$",
                text="\n            gs.bc_remote_layer = lay.mlp.bc_remote.publish != 0;",
                guard=r"gs\.bc_remote_layer = lay\.mlp\.bc_remote\.publish != 0;",
                expect_matches=1,
                rationale="A graph-pruned local layer must retain HyperConn's fused gather/reduce instead of silently skipping its all-reduce.",
            ),
        ),
    ),
    FilePatch(
        path="core/place/planner.cpp",
        description="Leave helper-owned expert units unplaced (mapped, never read) when nothing local reads them.",
        edits=(
            Edit(
                id="include-bc-moe-remote-place-planner",
                anchor=r'^#include "planner\.h"$',
                text='\n#include "bc_moe_remote_place.h"',
                guard=r'^#include "bc_moe_remote_place\.h"$',
                expect_matches=1,
                rationale="The planner's own header include is its unique first include line.",
            ),
            Edit(
                id="bc-remote-pin-unit",
                anchor=r"^[ \t]*bool host_only = false, stored = true;$",
                mode="insert_before",
                text="        if (bc_moe_remote_pin_unit(bc_moe_remote_lookup(rad_build_slot(&prog.ctx)), prog.ctx.rank, mu, in_.config->max_tok)) continue;\n",
                guard=r"if \(bc_moe_remote_pin_unit\(bc_moe_remote_lookup\(rad_build_slot\(&prog\.ctx\)\), prog\.ctx\.rank, mu, in_\.config->max_tok\)\) continue;",
                expect_matches=1,
                rationale="This declaration opens pin_mapped's per-unit loop body; a helper-owned unit is decided before any host or n-gram logic and leaves the loop.",
            ),
            Edit(
                id="bc-remote-mark-footprint",
                anchor=r"^    for \(U& mu : units\) mu\.mapped = mapped_unit\(mu\.mapped, container && mu\.direct, host_backend\);$",
                text="\n    bc_moe_remote_mark_footprint(bc_moe_remote_lookup(rad_build_slot(&prog.ctx)), prog.ctx.rank, units);",
                guard=r"bc_moe_remote_mark_footprint\(bc_moe_remote_lookup\(rad_build_slot\(&prog\.ctx\)\), prog\.ctx\.rank, units\);",
                expect_matches=1,
                rationale="weight_footprint's unit pass ends with this mapped resolution; the budgets read mu.mapped right after it.",
            ),
            Edit(
                id="rank-units-skip-preplaced",
                anchor=r"^    for \(int32_t i = 0; i < \(int32_t\)p->units\.size\(\); \+\+i\) order->push_back\(i\);$",
                mode="replace",
                text="    bc_moe_remote_rank_units(p, order);",
                guard=r"bc_moe_remote_rank_units\(p, order\);",
                expect_matches=1,
                rationale="rank_units' order is what the expert-tiered fill walks; leaving preplaced units out keeps a helper-owned expert on the mapped tier. The extension owns the preplaced filter.",
            ),
        ),
    ),
    FilePatch(
        path="core/engine_bringup.cpp",
        description="Publish helper-owned expert units as never-read placeholders instead of loading them.",
        edits=(
            Edit(
                id="bc-remote-of-build",
                anchor=r"^RadBuildCtx Engine::build_ctx\(int rank, int64_t max_tok\) const \{$",
                mode="insert_before",
                text='''extern "C" BcMoeRemoteGeneration* bc_moe_remote_of_build(RadBuilder* b) {
    if (!b) return nullptr;
    return bc_moe_remote_lookup(rad_build_slot(&static_cast<Builder*>(b)->program().ctx));
}

''',
                guard=r"bc_moe_remote_of_build\(RadBuilder\* b\)",
                expect_matches=1,
                rationale="The builder already holds the declaring instance's build context; the core can name Builder.",
            ),
            Edit(
                id="include-bc-moe-remote-place-bringup",
                anchor=r'^#include "engine_priv\.h"$',
                text='\n#include "place/bc_moe_remote_place.h"',
                guard=r'^#include "place/bc_moe_remote_place\.h"$',
                expect_matches=1,
                rationale="engine_priv.h is the bring-up's unique first include line.",
            ),
            Edit(
                id="bc-remote-open-generation",
                anchor=r"^        reg_->set_tp_group\(base\);\n    \}$",
                text=(
                    "\n    /* The remote-MoE generation of this engine: opened through the factory of an already-loaded mailbox library for the"
                    "\n     * slots just claimed, before any declare, planner or bring-up step looks it up. Closed in the destructor. */"
                    "\n    static_assert(RAD_MAX_SLOTS == BC_MOE_REMOTE_MAX_SLOTS, \"the remote-MoE slot table must cover every engine slot\");"
                    "\n    {"
                    "\n        const Plugin* bc_moe_plugin = nullptr;"
                    "\n        for (const char* name : {\"libr3moe\", \"libr3moe_gfx11\"})  // either reaches the one host library"
                    "\n            if (!bc_moe_plugin) bc_moe_plugin = reg_->plugin(name);"
                    "\n        RAD_TRY(bc_remote_admission_.open(bc_moe_plugin ? bc_moe_plugin->handle : nullptr, slot_base_, cfg_.tp,"
                    "\n            (uint32_t)std::extent_v<decltype(rad::RouteSlot::staging)> + BcMoeRemoteAdmission::kIssueAheadDepth));"
                    "\n    }"),
                guard=r"bc_remote_admission_\.open\(bc_moe_plugin \? bc_moe_plugin->handle : nullptr, slot_base_, cfg_\.tp,",
                expect_matches=1,
                rationale="The engine's slots are claimed here; the generation must exist, bound to them, before the first consumer looks it up.",
            ),
        ),
    ),
    FilePatch(
        path="core/runtime/ctx.h",
        description="Carry the engine's remote-MoE generation and the parent's ticket in the rank's Ctx, not in a thread-local.",
        edits=(
            Edit(
                id="include-bc-moe-remote-ctx-h",
                anchor=r'^#include "wtab\.h"$',
                text='\n#include "bc_moe_remote.h"',
                guard=r'^#include "bc_moe_remote\.h"$',
                expect_matches=1,
                rationale="wtab.h is the last of the context's unique local includes; the ticket value type lives in the extension ABI.",
            ),
            Edit(
                id="bc-remote-ctx-issue",
                anchor=r"^    void set_gen_lora_slot\(int32_t s\) \{ gen_lora_slot_ = s; \}$",
                text=(
                    "\n    /* The engine's remote-MoE generation (null: no hand-off) and this parent's immutable admission ticket; the rank thread"
                    "\n     * sets both before it releases the rank for a pass, and Ctx::run_pass reads them. */"
                    "\n    void bc_moe_remote_issue(BcMoeRemoteGeneration* g, BcMoeRemoteTicket t) { bc_remote_ = g; bc_remote_ticket_ = t; }"),
                guard=r"void bc_moe_remote_issue\(BcMoeRemoteGeneration\* g, BcMoeRemoteTicket t\)",
                expect_matches=1,
                rationale="The other per-release setter the pass loop calls on the rank thread; unique line.",
            ),
            Edit(
                id="bc-remote-ctx-state",
                anchor=r"^    int32_t gen_lora_slot_ = -1;$",
                text="\n    BcMoeRemoteGeneration* bc_remote_ = nullptr;\n    BcMoeRemoteTicket bc_remote_ticket_{};",
                guard=r"^    BcMoeRemoteGeneration\* bc_remote_ = nullptr;$",
                expect_matches=1,
                rationale="Beside the other per-release pass state the rank thread sets; unique line.",
            ),
        ),
    ),
    FilePatch(
        path="arch/common/rad_arch.h",
        description="Hand each declaring instance the engine's remote-MoE generation, found once by its build slot.",
        edits=(
            Edit(
                id="include-bc-moe-remote-arch",
                anchor=r'^#include "rad_abi_layout\.h"$',
                text='\n#include "bc_moe_remote.h"',
                guard=r'^#include "bc_moe_remote\.h"$',
                expect_matches=1,
                rationale="rad_abi_layout.h is the last of the architecture header's unique local includes.",
            ),
            Edit(
                id="bc-remote-geom-member",
                anchor=r"^    int64_t n_layer    = 0;$",
                mode="insert_before",
                text="    BcMoeRemoteGeneration* bc_remote = nullptr;   /* this engine's remote-MoE generation (non-owning), null: no hand-off */\n",
                guard=r"^    BcMoeRemoteGeneration\* bc_remote = nullptr;",
                expect_matches=1,
                rationale="Geom's first member line is unique; blocks reach the generation through the Geom they already hold.",
            ),
        ),
    ),
    FilePatch(
        path="core/runtime/ctx.cpp",
        description="Bind every trunk/draft/issued-ahead pass to its parent ticket before tape capture or replay.",
        edits=(
            Edit(
                id="bc-remote-ticket-before-pass",
                anchor=r"^        const int rc = run_pass\(b\);\n        if \(rc < 0 && step_status_ >= 0\) step_status_ = rc;$",
                mode="replace",
                text="""        /* The rank thread installed this parent's immutable admission
         * ticket before releasing this pass. Never derive it from b->step.
         * An encoder pass (b->enc, the vision/audio tower) is no step of the token stream: the engine admits no
         * ticket for it and it runs no MoE layer, so it publishes nothing to the helper and needs no ticket. */
        const int rc = (b->enc == 0 && bc_moe_remote_before_pass(bc_remote_, rank_, bc_remote_ticket_, stream_) < 0) ? RAD_E_STATE : run_pass(b);
        if (rc < 0 && step_status_ >= 0) step_status_ = rc;""",
                guard=r"const int rc = \(b->enc == 0 && bc_moe_remote_before_pass\(bc_remote_, rank_, bc_remote_ticket_, stream_\) < 0\) \? RAD_E_STATE : run_pass\(b\);",
                expect_matches=1,
                rationale="Only this call enters capture/replay; the setter goes on lane 0 before every token-stream pass, even the first live recording; an encoder pass (b->enc) has no admitted ticket and no MoE layer, so it skips the setter (RUM37).",
            ),
        ),
    ),
    FilePatch(
        path="core/engine.h",
        description="Own the scheduler/rank admission bridge.",
        edits=(
            Edit(
                id="bc-remote-engine-ticket-include",
                anchor=r'^#include "rad_core\.h"$',
                text='\n#include "place/bc_moe_remote_engine.h"',
                guard=r'^#include "place/bc_moe_remote_engine\.h"$',
                expect_matches=1,
                rationale="Unique ABI include; includes only the extension state owner.",
            ),
            Edit(
                id="bc-remote-engine-ticket-state",
                anchor=r"^    std::atomic<const RadBatch\*>  step_batch_\{nullptr\};$",
                text="\n    BcMoeRemoteAdmission bc_remote_admission_;",
                guard=r"BcMoeRemoteAdmission bc_remote_admission_;",
                expect_matches=1,
                rationale="Extension owns state, published through the existing rank barrier.",
            ),
        ),
    ),
    FilePatch(
        path="core/engine_load.cpp",
        description="Publish helper-owned expert units as never-read placeholders instead of loading them.",
        edits=(
            Edit(
                id="include-bc-moe-remote-place-load",
                anchor=r'^#include "engine_priv\.h"$',
                text='\n#include "place/bc_moe_remote_place.h"',
                guard=r'^#include "place/bc_moe_remote_place\.h"$',
                expect_matches=1,
                rationale="engine_priv.h is the weight loader's unique first include line.",
            ),
            Edit(
                id="bc-remote-publish-placeholder",
                anchor=r"^[ \t]*if \(\(w\.tier == Tier::Mapped && \(!direct \|\| !e\)\) \|\|$",
                mode="insert_before",
                text="            if (bc_moe_remote_publish_placeholder(bc_moe_remote_lookup(rad_build_slot(&r->program.ctx)), r->program.ctx.rank, cfg_.max_tok, w, e, *file_, r->mover, (rad_weight)i)) continue;\n",
                guard=r"if \(bc_moe_remote_publish_placeholder\(bc_moe_remote_lookup\(rad_build_slot\(&r->program\.ctx\)\), r->program\.ctx\.rank, cfg_\.max_tok, w, e, \*file_, r->mover, \(rad_weight\)i\)\) continue;",
                expect_matches=1,
                rationale="The single tier / stored-form check in the weight publish loop; a helper-owned placeholder is published before it, since nothing reads its bytes and its relayouted form would fail the check.",
            ),
        ),
    ),
    FilePatch(
        path="core/engine_server.cpp",
        description="Prove the remote-MoE terminal state before the server and the ranks are torn down.",
        edits=(
            Edit(
                id="bc-remote-finish-before-server-destruction",
                anchor=r"^    srv\.retire\(\);\n    if \(live\) live->stop\(\);\n    const int st = loop_status_\.load\(std::memory_order_acquire\);$",
                mode="insert_before",
                text="""    if (!gen_ && loop_status_.load(std::memory_order_acquire) >= 0 &&
        bc_remote_admission_.finish()) {
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(bc_remote_admission_.stop_budget_ms());
        if (!bc_remote_admission_.wait_stepper_finished(deadline)) {
            bc_remote_admission_.fault();
            fatal("model %s: remote MoE stepper did not finish within its shutdown deadline",
                  cfg_.served_model_name.c_str());
        }
        const int stepper_status = loop_status_.load(std::memory_order_acquire);
        if (stepper_status < 0) return stepper_status;
        const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now()).count();
        if (bc_remote_admission_.wait_finished(std::max<int64_t>(0, remaining)) < 0)
            return fail_loop(RAD_E_STATE);
        bc_remote_admission_.engine_idle();
    }
""",
                guard=r"bc_remote_admission_\.wait_finished\(std::max<int64_t>",
                applies_if=r"front_->detach\(cfg_\.served_model_name",
                expect_matches=1,
                rationale="Use the bound parents' existing terminal proof before server and rank teardown.",
            ),
        ),
    ),
    FilePatch(
        path="core/engine.cpp",
        description="Thin scheduler admission, terminal completion and burst hooks.",
        edits=(
            Edit(
                id="bc-remote-rank-ticket",
                anchor=r"^            int s = what == kIssueSampler \? RAD_OK : r\.ctx\.run_step\(b\);$",
                mode="insert_before",
                text="            r.ctx.bc_moe_remote_issue(bc_remote_admission_.generation(), b->enc ? BcMoeRemoteTicket{} : bc_remote_admission_.issued_ticket());\n",
                guard=r"r\.ctx\.bc_moe_remote_issue\(bc_remote_admission_\.generation\(\), b->enc \? BcMoeRemoteTicket\{\} : bc_remote_admission_\.issued_ticket\(\)\);",
                expect_matches=1,
                rationale="Explicit immutable transfer of the engine's generation and the parent's ticket into the rank's Ctx before every rank model/draft release; no thread-local owner. An encoder pass (b->enc) belongs to no parent: it gets the empty ticket, never the last parent's (RUM37).",
            ),
            Edit(
                id="bc-remote-ahead-try-admit",
                anchor=r"^    for \(int i = 0; i < serial_rows_ && serial_done_ > 0; \+\+i\)$",
                mode="insert_before",
                text=("    if (bc_remote_admission_.finishing()) return RAD_OK;\n"
                      "    if (!bc_remote_admission_.try_ahead((int)ranks_.size())) return bc_remote_admission_.ahead_status();\n"),
                guard=r"bc_remote_admission_\.try_ahead\(",
                expect_matches=1,
                rationale="Reserve only after upstream's flex/quiet early exits and before expect_draft or step_next mutates scheduler state.",
            ),
            Edit(
                id="bc-remote-ahead-bind",
                anchor=r"^    if \(!nb\) return RAD_OK;$",
                mode="insert_before",
                text="    if (bc_remote_admission_.bind_ahead(nb) < 0) return RAD_E_STATE;\n",
                guard=r"bc_remote_admission_\.bind_ahead\(nb\)",
                expect_matches=1,
                rationale="Cancel an unused reservation or bind it before rank release.",
            ),
            Edit(
                id="bc-remote-scheduler-admit",
                # v2.5.0: Scheduler::step took an optional int* status (step-wide/device build
                # fault; "so the step loop does not mistake a failed build for idle"), so the
                # old two-line anchor gained the `int step_st = RAD_OK;` declaration above and
                # the check below. The whole if/else + check unit is replaced, the admission
                # call now forwards &step_st (see the step_status pass-through added to
                # BcMoeRemoteAdmission::step in bc_moe_remote_engine.h), and the loop keeps
                # upstream's own fault check, so a failed build still fails the loop.
                anchor=r"^        if \(issued\) sched_\.promote_next\(\);\n        else        b = sched_\.step\(&step_st\);\n        if \(step_st < 0\) return fail_loop\(step_st\);$",
                mode="replace",
                text=("        const int bc_remote_status = bc_remote_admission_.step(issued, b, sched_, (int)ranks_.size(), &step_st);\n"
                      "        if (step_st < 0) return fail_loop(step_st);\n"
                      "        if (bc_remote_status < 0) return fail_loop(RAD_E_STATE);\n"
                      "        if (bc_remote_status > 0) break;"),
                guard=r"bc_remote_admission_\.step\(issued, b, sched_,",
                expect_matches=1,
                rationale="Admission precedes scheduler mutation, checkpoint restore and prepare_release; "
                          "2.5.0's step-wide build-fault status is forwarded so a failed build is not "
                          "mistaken for idle.",
            ),
            Edit(
                id="bc-remote-terminal-events",
                anchor=r"^        st = mark_step_end\(b, so\);\n        if \(st < 0\) return fail_loop\(st\);$",
                text="\n        if (bc_remote_admission_.seal(ranks_) < 0) return fail_loop(RAD_E_DEVICE);",
                guard=r"bc_remote_admission_\.seal\(ranks_\)",
                expect_matches=1,
                rationale="Distinct parent events after all parent GPU work, before issue-ahead.",
            ),
            Edit(
                id="bc-remote-host-logical-completion",
                anchor=r"^        const bool step_synced = embedding_ \|\| so\.n_rows > 0 \|\| !gpu_work_pending;$",
                mode="insert_before",
                text="        if (bc_remote_admission_.host_done() < 0) return fail_loop(RAD_E_STATE);\n",
                guard=r"bc_remote_admission_\.host_done\(\)",
                expect_matches=1,
                rationale="Complete host work once after the drafter and before both scheduler completion paths.",
            ),
            Edit(
                id="bc-remote-fault-interrupt",
                anchor=r"^int Engine::fail_loop\(int st\) \{$",
                text="\n    bc_remote_admission_.fault();",
                guard=r"^int Engine::fail_loop\(int st\) \{\n    bc_remote_admission_\.fault\(\);$",
                expect_matches=1,
                rationale="The fault stop interrupts the admission and completion waiters immediately.",
            ),
            Edit(
                id="bc-remote-finish-issued-ahead",
                anchor=r"^    while \(!stopping_\.load\(std::memory_order_acquire\)\) \{\n        step_watch\.progress\(\);$",
                mode="replace",
                text=("    while (!stopping_.load(std::memory_order_acquire) && (ahead || !bc_remote_admission_.finishing())) {\n"
                      "        step_watch.progress();"),
                guard=r"ahead \|\| !bc_remote_admission_\.finishing\(\)",
                expect_matches=1,
                rationale="A clean stop finishes the already-issued batch without starting a new parent.",
            ),
            Edit(
                id="bc-remote-note-stepper-finished",
                anchor=r"^        if \(gen_\) gen_loop\(\); else step_loop\(\);$",
                text="\n        bc_remote_admission_.note_stepper_finished();",
                guard=r"bc_remote_admission_\.note_stepper_finished\(\);",
                expect_matches=1,
                rationale="Let the live Server frame wait for the stepper before rank teardown.",
            ),
            Edit(
                id="bc-remote-after-server-interrupt",
                anchor=r"^    stopping_\.store\(true, std::memory_order_release\);\n    wake_hold\(\);\n    if \(!gen_\) sched_\.wake\(\);$",
                mode="insert_before",
                text="    if (!bc_remote_admission_.clean()) bc_remote_admission_.fault();\n",
                guard=r"if \(!bc_remote_admission_\.clean\(\)\) bc_remote_admission_\.fault\(\);\n    stopping_\.store\(true, std::memory_order_release\);\n    wake_hold\(\);",
                expect_matches=1,
                rationale="A clean stop (every bound ticket proven by wait_finished) never interrupts the ledger; anything else is a fault stop and wakes every remaining wait.",
            ),
            Edit(
                id="bc-remote-close-generation",
                anchor=r"^        ranks_\.clear\(\);$",
                mode="insert_after",
                text="\n        bc_remote_admission_.close();",
                guard=r"bc_remote_admission_\.close\(\);",
                expect_matches=1,
                rationale="The ranks (and every consumer of the generation) are gone here and the plugin library is still loaded: the one place the generation can close.",
            ),
            Edit(
                id="bc-remote-engine-idle",
                anchor=r"^            step_batch_\.store\(nullptr, std::memory_order_release\);$",
                text="\n            bc_remote_admission_.engine_idle();",
                guard=r"^            bc_remote_admission_\.engine_idle\(\);$",
                expect_matches=1,
                rationale="The engine loop's idle branch clears the step batch here when the scheduler has no step: every earlier step has joined, so a burst ends.",
            ),
            Edit(
                id="bc-remote-engine-step",
                anchor=r"^        idle = 0;$",
                mode="insert_before",
                text="        bc_remote_admission_.engine_step();\n",
                guard=r"bc_remote_admission_\.engine_step\(\);",
                expect_matches=1,
                rationale="The loop resets its idle backoff exactly when the scheduler returned a step, before the ranks are released or any recorded pass is replayed.",
            ),
        ),
    ),
    FilePatch(
        path="tests/arch_fakes.h",
        edits=(
            Edit(
                id="bc-remote-arch-fakes",
                anchor=r'^#include "rad_runtime\.h"$',
                mode="insert_after",
                text='\n\n#include "bc_moe_remote_fakes.h"\n',
                guard=r'#include "bc_moe_remote_fakes\.h"',
                expect_matches=1,
                rationale="Standalone architecture tests fake core entry points and declare no remote handoff.",
            ),
        ),
    ),
)
