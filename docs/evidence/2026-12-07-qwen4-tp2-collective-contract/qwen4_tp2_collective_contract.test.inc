
/* ==================================================================== Qwen4-35B-A3B IQ4R, TP2: the collective-class issues of one decode step
 *
 * Metadata: the keys of qwen4-35b-a3b-iq4r-v4-df2.rad (40 layers, hidden 2048, 256 experts, 8 used,
 * HC 4, DFlash2 draft of 5 layers), as read by RadFile; `layer_types` is the interval-4 schedule.
 * The fake builder declares plain-bf16 weights, so which GEMM variant a weight takes is not the
 * subject: only the issue counts of the cross-rank ops, per rank and per pass. */
namespace {
const char* const q4t_kv[][2] = {
#include "qwen4_iq4r_keys.inc"
};
RadModelMeta q4t_meta(std::vector<const char*>& keys, std::vector<const char*>& vals,
                      std::string& layer_types) {
    for (int i = 0; i < 40; ++i) layer_types += (i % 4 == 3 ? "full_attention " : "linear_attention ");
    layer_types.pop_back();
    for (const auto& kv : q4t_kv) { keys.push_back(kv[0]); vals.push_back(kv[1]); }
    keys.push_back("layer_types");
    vals.push_back(layer_types.c_str());
    RadModelMeta m{};
    m.arch_id = "qwen4exp"; m.name = "qwen4-35b-a3b-iq4r"; m.quant = "";
    m.n_layers = 40; m.n_embd = 2048; m.n_head = 16; m.n_head_kv = 2; m.head_dim = 256;
    m.n_ff = 512; m.n_vocab = 248320; m.n_ctx_train = 1048576; m.rms_eps = 1e-6f;
    m.rope_theta = 1e7f; m.rope_scale = 1.0f;
    m.n_kv = (int)keys.size(); m.kv_key = keys.data(); m.kv_val = vals.data();
    return m;
}
std::string q4t_collectives(const RadBuilder& b, const RadCtx& c, int* total) {
    static const char* const ops[] = { "ar_hc_write", "ar_gather_hc_write", "all_reduce", "all_gather",
                                       "ar_hc_write_wide", "reduce_scatter" };
    std::ostringstream os;
    *total = 0;
    for (const char* op : ops) {
        const int n = count_issued_op(b, c, op);
        if (n) os << op << "=" << n << " ";
        *total += n;
    }
    return os.str();
}
}  /* namespace */

TEST(qwen4_iq4r_tp2_collective_contract_per_rank_and_pass) {
    std::vector<const char*> keys, vals;
    std::string layer_types;
    RadModelMeta meta = q4t_meta(keys, vals, layer_types);
    for (int rank = 0; rank < 2; ++rank) {
        RadBuilder b;
        RadBuildCtx bc = qwen4exp_ctx(rank, 2, 64, 4, 3, 65536);
        REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &bc), RAD_OK);
        std::unique_ptr<Kit> trunk = kit(b, { 4 }, {});
        std::unique_ptr<Kit> ctxp  = context_pass(b, *trunk);
        std::unique_ptr<Kit> qry   = query_pass(b, 1, 4, 3);
        const struct { const char* name; const Kit* k; } passes[] = {
            { "trunk verify T=4", trunk.get() }, { "draft context", ctxp.get() }, { "draft query", qry.get() } };
        int step_total = 0;
        for (const auto& p : passes) {
            RadCtx c = step_qwen4exp(b, &p.k->b, rank, 2);
            int n = 0;
            const std::string s = q4t_collectives(b, c, &n);
            std::printf("Q4TP2 rank %d  %-18s issues %zu  collective-class %d  %s\n",
                        rank, p.name, c.issues.size(), n, s.c_str());
            step_total += n;
            if (rank == 0)
                for (size_t i = 0; i < c.issues.size(); ++i) {
                    const RecOp* o = b.op_of(c.issues[i].op);
                    if (o && (o->op == "all_reduce" || o->op == "all_gather"))
                        std::printf("Q4TP2   %s at issue %zu after %s, before %s\n", o->op.c_str(), i,
                                    i ? b.op_of(c.issues[i - 1].op)->op.c_str() : "-",
                                    i + 1 < c.issues.size() ? b.op_of(c.issues[i + 1].op)->op.c_str() : "-");
                }
            if (rank == 0)
                for (size_t i = 0; i < c.issues.size(); ++i) {
                    const RecOp* o = b.op_of(c.issues[i].op);
                    if (o && (o->op == "all_reduce" || o->op == "all_gather"))
                        std::printf("Q4TP2   %s at issue %zu after %s, before %s\n", o->op.c_str(), i,
                                    i ? b.op_of(c.issues[i - 1].op)->op.c_str() : "-",
                                    i + 1 < c.issues.size() ? b.op_of(c.issues[i + 1].op)->op.c_str() : "-");
                }
        }
        std::printf("Q4TP2 rank %d  step total collective-class %d\n", rank, step_total);
    }
}
