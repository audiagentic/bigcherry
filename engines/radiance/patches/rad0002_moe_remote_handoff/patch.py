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
                text="\n    RAD_TRY(bc_remote_admission_.open_engine(*reg_, slot_base_, cfg_.tp));",
                guard=r"bc_remote_admission_\.open_engine\(",
                expect_matches=1,
                rationale="The engine's slots are claimed here; the generation must exist, bound to them, before the first consumer looks it up.",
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
                text="\n    BcMoeRemoteAdmission bc_remote_admission_;\n    std::string bc_fault_text_;   /* RUM31: the failed helper, named; the scheduler keeps the pointer */",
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
                text="""    if (!gen_) {
        const int bc_remote_stop = bc_remote_admission_.drain(loop_status_, cfg_.served_model_name.c_str(), [&] { return fail_loop(RAD_E_STATE); });
        if (bc_remote_stop < 0) return bc_remote_stop;
    }
""",
                guard=r"bc_remote_admission_\.drain\(",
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
                anchor=r'^            int s = what == kIssueSampler \? RAD_OK : r\.ctx\.run_step\(b\);$',
                mode="replace",
                text="""            const bool bc_remote_failed = what != kIssueSampler && !b->enc &&
                bc_remote_admission_.before_pass(index, r.ctx.stream()) < 0;
            int s = bc_remote_failed ? RAD_E_STATE : what == kIssueSampler ? RAD_OK : r.ctx.run_step(b);""",
                guard=r"const bool bc_remote_failed = what != kIssueSampler",
                expect_matches=1,
                max_span_lines=3,
                rationale="Arm only model passes before capture or replay. A ticket error skips run_step and must not read an old step error.",
            ),
            Edit(
                id="bc-remote-ticket-error",
                anchor=r"r\.ctx\.step_error\(\)",
                mode="replace",
                text='bc_remote_failed ? "remote MoE ticket failed" : r.ctx.step_error()',
                guard=r"b->step, bc_remote_failed \?",
                expect_matches=1,
                rationale="The context error is from an earlier step if ticket issue failed.",
            ),
            Edit(
                id="bc-remote-ahead-try-admit",
                anchor=r"^    for \(int i = 0; i < serial_rows_ && serial_done_ > 0; \+\+i\)$",
                mode="insert_before",
                text="    if (!bc_remote_admission_.try_ahead((int)ranks_.size())) return bc_remote_admission_.ahead_status();\n",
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
                text="""
    bc_remote_admission_.fault();
    /* RUM31: a helper's failure is the reason of the requests it takes down, not the secondary error it caused. */
    char bc_why[96];
    if (bc_fault_text_.empty() && bc_remote_admission_.fault_reason(bc_why, sizeof bc_why)) {
        bc_fault_text_ = bc_why;
        RAD_ERR("%s", bc_why);
    }
    if (!bc_fault_text_.empty()) st = RAD_E_DEVICE;""",
                guard=r"^int Engine::fail_loop\(int st\) \{\n    bc_remote_admission_\.fault\(\);$",
                expect_matches=1,
                rationale="The fault stop interrupts the admission and completion waiters immediately.",
            ),
            Edit(
                id="bc-remote-fault-reason",
                anchor=r'^    sched_\.shutdown\("the engine stopped on an error and is not serving", st < 0 \? st : RAD_E_STATE\);$',
                mode="replace",
                text=('    sched_.shutdown(bc_fault_text_.empty() ? "the engine stopped on an error and is not serving"\n'
                      '                                          : bc_fault_text_.c_str(), st < 0 ? st : RAD_E_STATE);'),
                guard=r"bc_fault_text_\.c_str\(\)",
                expect_matches=1,
                rationale="The requests' error names the failed helper instead of the generic engine stop (RUM31).",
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
