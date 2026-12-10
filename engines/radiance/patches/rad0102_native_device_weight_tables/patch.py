"""Experimental native pointer-table ownership transfer, no kernel arithmetic changes."""
import re
from bigcherry.patcher import Edit, FilePatch

DECL = """    int  init(const CtxDesc& d);"""
DECL_NEW = """    // Single-lane native graph only. The allocation stays owned by Ctx.
    // After claiming, the caller must write each table on the compute stream,
    // preserve weight lifetime through completion and never rebind host weights.
    struct DeviceWeightTable { rad_weight first; int64_t n; void** dst; };
    int claim_device_weight_tables(std::vector<DeviceWeightTable>& out);
    bool device_weight_tables_owned() const {
        // A checked, nonempty table has a host mirror unless claimed.
        return !wtabs_.empty() && wtabs_[0].checked && wtabs_[0].cur.empty();
    }
""" + DECL

CLAIM = """int Ctx::resolve_weight_table(rad_op h, int operand, rad_weight first, int64_t n,"""
CLAIM_NEW = """int Ctx::claim_device_weight_tables(std::vector<DeviceWeightTable>& out) {
    out.clear();
    if (device_weight_tables_owned() || !residency_ || !program_ || wtabs_.empty() ||
        stager_ || ct_ || xp_ || lane1_ || wtab_acc_.patch.n || !residency_->changes().empty())
        return RAD_E_STATE;
    for (uint8_t direct : w_direct_) if (direct) return RAD_E_STATE;
    for (const auto& op : program_->ops) {
        if (op.weights.empty()) continue;
        if (!op.schema || op.weights.size() != op.weight_opd.size()) return RAD_E_STATE;
        for (int operand : op.weight_opd)
            if (operand < 0 || operand >= op.schema->n_operands ||
                op.schema->operands[operand].role != RAD_OPD_WTAB)
                return RAD_E_STATE;
    }
    for (const auto& t : wtabs_)
        if (!t.checked || t.n <= 0 || t.cur.size() != (size_t)t.n ||
            !t.dev || !t.carved || t.full || !t.pend.empty()) return RAD_E_STATE;
    const int rc = quiesce();
    if (rc < 0) return rc;
    out.reserve(wtabs_.size());
    for (const auto& t : wtabs_)
        out.push_back({t.first, t.n, static_cast<void**>(t.dev)});
    // Relinquish the host mirror and residency provider in one transition.
    // This context is now device-owned until shutdown.
    for (auto& t : wtabs_) t.cur.clear();
    residency_ = nullptr;
    return RAD_OK;
}

""" + CLAIM

DIRECT = "    if (!residency_) return p;"
ENSURE = "    WeightTable t;"
REFRESH = "int Ctx::table_refresh(rad_op h, int operand, WeightTable& t) {"
STEP = "int Ctx::run_step(const RadBatch* b) {"
LANE = "int Ctx::lane_init() {"
DOMAIN = "int Ctx::set_op_domain(rad_op h, int domain) {"
ISSUE = "        case RAD_OPK_WEIGHT: {"

def edit(name, old, new):
    return Edit(id=name, anchor=re.escape(old), mode="replace", text=new,
                guard=re.escape(new), expect_matches=1,
                max_span_lines=old.count("\n")+1,
                rationale="Explicit device ownership, retain native table storage and issue semantics.")

PATCHES = (
    FilePatch(path="core/runtime/ctx.h", language="none", description="Native table claim interface",
              edits=(edit("declare-device-table-claim", DECL, DECL_NEW),)),
    FilePatch(path="core/runtime/issue.cpp", language="none", description="Transfer table ownership and prevent host mutation",
              edits=(
                  edit("claim-device-tables", CLAIM, CLAIM_NEW),
                  edit("reject-direct-weight", DIRECT, "    if (!residency_) return device_weight_tables_owned() ? nullptr : p;"),
                  edit("reject-late-table", ENSURE, "    if (device_weight_tables_owned()) return RAD_E_STATE;\n" + ENSURE),
                  edit("reject-owned-refresh", REFRESH, REFRESH + "\n    if (device_weight_tables_owned()) return RAD_E_STATE;"),
                  edit("reject-direct-operand", ISSUE, ISSUE + "\n            if (device_weight_tables_owned()) return abort_step_msg(h, RAD_E_STATE, \"device-owned tables forbid direct weights\");"),
              )),
    FilePatch(path="core/runtime/ctx.cpp", language="none", description="Keep external tables on a single device stream",
              edits=(
                  edit("reject-stager", STEP, STEP + "\n    if (device_weight_tables_owned() && stager_) return RAD_E_STATE;"),
                  edit("reject-second-lane", LANE, LANE + "\n    if (device_weight_tables_owned()) return RAD_E_STATE;"),
                  edit("reject-host-domain", DOMAIN, DOMAIN + "\n    if (device_weight_tables_owned() && domain != RAD_DOMAIN_DEVICE) return RAD_E_STATE;"),
              )),
)
