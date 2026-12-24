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
    const auto no = [](const char* why) {   // name the check that refused: the caller only sees RAD_E_STATE
        std::fprintf(stderr, "weight table claim refused: %s\\n", why);
        return (int)RAD_E_STATE;
    };
    if (device_weight_tables_owned()) return no("already owned");
    if (!residency_ || !program_ || wtabs_.empty()) return no("no residency, program or tables");
    if (stager_) return no("a stager");
    if (ct_ || xp_ || lane1_) return no("a second stream or transport");
    if (wtab_acc_.patch.n || !residency_->changes().empty()) return no("pending table changes");
    for (uint8_t direct : w_direct_) if (direct) return no("a direct weight operand");
    for (const auto& op : program_->ops) {
        if (op.weights.empty()) continue;
        if (!op.schema || op.weights.size() != op.weight_opd.size()) return no("an op without a matching schema");
        for (int operand : op.weight_opd)
            if (operand < 0 || operand >= op.schema->n_operands ||
                op.schema->operands[operand].role != RAD_OPD_WTAB)
                return no("a weight operand that is no table");
    }
    // A table no op has issued is claimable too: a block may declare two forms of one projection and issue only one
    // (the unfused gate/up beside the fused one). The caller writes every entry of every claimed table. An unissued
    // table skips the first issue's same-shape check; here the issued form checks the same experts.
    for (const auto& [key, slot] : wtab_of_) {
        const auto& t = wtabs_[slot];
        const bool unissued = !t.checked && t.cur.empty();
        if (t.n <= 0 || !t.dev || !t.carved || t.full || !t.pend.empty() ||
            (!unissued && (!t.checked || t.cur.size() != (size_t)t.n))) {
            std::fprintf(stderr, "weight table claim: op %u '%s' operand %u: checked %d, n %lld, mirror %zu, carved %d, "
                         "full %d, pending %zu\\n", (unsigned)(key >> 32), program_->ops[(size_t)(key >> 32)].op.c_str(),
                         (unsigned)(key & 0xffffffffu), (int)t.checked, (long long)t.n, t.cur.size(), (int)!!t.carved,
                         (int)!!t.full, t.pend.size());
            return no("a table that is not settled");
        }
    }
    const int rc = quiesce();
    if (rc < 0) return rc;
    out.reserve(wtabs_.size());
    for (const auto& t : wtabs_)
        out.push_back({t.first, t.n, static_cast<void**>(t.dev)});
    // Relinquish the host mirror and residency provider in one transition.
    // This context is now device-owned until shutdown.
    // Marked checked so that a later issue of an unissued one takes the claimed array as it is.
    for (auto& t : wtabs_) { t.cur.clear(); t.checked = true; }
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
                  edit("claim-log-include", "#include <cstdint>", "#include <cstdint>\n#include <cstdio>"),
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
