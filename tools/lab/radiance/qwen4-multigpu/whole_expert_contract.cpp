// Card-free native declaration contract for the lab-only explicit expert split.
// Use Qwen4-35B geometry captured by the existing collective-count experiment;
// fake encoded weights exercise the IQ8R declaration (not numeric GEMM execution).
#define RAD_ARCH_NO_EXPORTS 1
#include "arch_fakes.h"
#include "qwen4exp_fp8.cpp"
#include <set>

// Bind the real engine generation to the recording builder. The worker is a
// recording factory, not a GPU worker; the core map/skip logic is unmodified.
static BcMoeRemoteGeneration* remote_gen = nullptr;
static uint32_t remote_shadow = 0, remote_mask = 0;
static std::map<int, std::vector<int32_t>> remote_maps;
static std::map<int, uint32_t> remote_formats;
extern "C" BcMoeRemoteGeneration* bc_moe_remote_of_build(RadBuilder*) { return remote_gen; }
extern "C" int bc_serving_remote_settings(int64_t* rows, uint32_t* skip, uint32_t* shadow, uint32_t* mask) {
    *rows = 64; *skip = 1; *shadow = remote_shadow; *mask = remote_mask; return 0;
}
static int factory(const BcMoeRemoteOpenArgs*, BcMoeRemotePlugin* out) {
    out->struct_size = sizeof(*out);
    out->owner = 77;
    out->layer_map = [](void*, int layer, int n, const int32_t* slots, const BcMoeRemoteExpert* fmt) {
        remote_maps[layer] = std::vector<int32_t>(slots, slots + n);
        remote_formats[layer] = fmt->format;
    };
    out->owns_expert = [](void*, int, int e) -> int { return e % 3 == 0; };
    return 0;
}
struct RemoteScope {
    RemoteScope() { remote_maps.clear(); remote_formats.clear(); }
    ~RemoteScope() { bc_moe_remote_destroy(remote_gen); remote_gen = nullptr; remote_shadow = remote_mask = 0; }
};
static int issue_count(const RadBuilder& b, const RadCtx& c, const char* op) {
    int count = 0;
    for (const auto& i : c.issues) if (b.op_of(i.op)->op == op) ++count;
    return count;
}

static const char* const kv[][2] = {
#include "qwen4_iq4r_keys.inc"
};
static RadModelMeta meta(std::vector<const char*>& keys, std::vector<const char*>& vals,
                         std::string& types) {
    for (int i = 0; i < 40; ++i) types += i % 4 == 3 ? "full_attention " : "linear_attention ";
    types.pop_back();
    for (auto& v : kv) { keys.push_back(v[0]); vals.push_back(v[1]); }
    keys.push_back("layer_types"); vals.push_back(types.c_str());
    RadModelMeta m{};
    m.arch_id = "qwen4exp"; m.name = "test-qwen4-iq8r"; m.quant = "";
    m.n_layers = 40; m.n_embd = 2048; m.n_head = 16; m.n_head_kv = 2;
    m.head_dim = 256; m.n_ff = 512; m.n_vocab = 248320; m.n_ctx_train = 1048576;
    m.rms_eps = 1e-6f; m.rope_theta = 1e7f; m.rope_scale = 1.0f;
    m.n_kv = (int)keys.size(); m.kv_key = keys.data(); m.kv_val = vals.data();
    return m;
}
static void enc(RadBuilder& b) {
    RadEncoding e = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(e.transform, "fwht128");
    b.encs.push_back({"ffn_gate_up_exps", e});
    b.encs.push_back({"ffn_down_exps", e});
    const auto plain = rad_enc_plain(RAD_BF16);
    const auto fp8 = rad_enc_affine(RAD_F8E4M3, RAD_F32, 1, 128);
    b.encs.push_back({"_hc_down.weight", fp8});
    b.encs.push_back({"_hc_up.weight", fp8});
    // The fake matches substrings, so draft attention output must precede output.weight.
    b.encs.push_back({"dflash.fc.", e});
    b.encs.push_back({"dflash.blk.", e});
    b.encs.push_back({"output.weight", plain});
    b.encs.push_back({"ple_", plain});
    b.encs.push_back({"weight", e});
}
static RadBuildCtx bc(int rank, int world, const char* split) {
    auto c = build_ctx(rank, world);
    c.max_tok = 64; c.max_seqs = 4; c.max_spec = 3; c.max_ctx = 65536;
    c.expert_split = split;
    return c;
}

TEST(qwen4_explicit_ep_owns_full_disjoint_experts) {
    std::vector<const char*> keys, vals; std::string types;
    auto m = meta(keys, vals, types);
    std::set<int> covered;
    const char* prefix = "blk.0.ffn_down_exps.";
    for (int r = 0; r < 2; ++r) {
        RadBuilder b; enc(b); auto c = bc(r, 2, "128,128");
        REQUIRE_EQ(qwen4exp_fp8::declare(&b, &m, &c), RAD_OK);
        const RecOp* s = find_op(b, "moe_scatter");
        if (!s) s = find_op(b, "moe_scatter_inv");
        REQUIRE(s != nullptr);
        CHECK_EQ(pint(s, "n_expert"), 128);
        CHECK_EQ(pint(s, "expert_base"), r * 128);
        int n = 0;
        for (const auto& w : b.weights) {
            if (w.name.rfind(prefix, 0) != 0 || w.name.size() < 7 ||
                w.name.substr(w.name.size() - 7) != ".weight") continue;
            int e = atoi(w.name.c_str() + strlen(prefix));
            CHECK(e >= r * 128 && e < (r + 1) * 128);
            CHECK(covered.insert(e).second);
            CHECK_EQ(w.d.shape[0], m.n_embd);
            CHECK_EQ(w.d.shape[1], m.n_ff);
            CHECK_EQ(w.d.shard, RAD_SHARD_NONE);
            ++n;
        }
        CHECK_EQ(n, 128);
        CHECK(count_op(b, "ar_gather_hc_write") > 0);
    }
    CHECK_EQ(covered.size(), 256u);
}

TEST(qwen4_default_remains_width_sharded_and_invalid_split_refuses) {
    std::vector<const char*> keys, vals; std::string types;
    auto m = meta(keys, vals, types);
    {
        RadBuilder b; enc(b); auto c = bc(0, 2, nullptr);
        REQUIRE_EQ(qwen4exp_fp8::declare(&b, &m, &c), RAD_OK);
        const RecOp* s = find_op(b, "moe_scatter");
        if (!s) s = find_op(b, "moe_scatter_inv");
        REQUIRE(s != nullptr);
        CHECK_EQ(pint(s, "n_expert"), 256);
        const RecWeight* w = find_w(b, "blk.0.ffn_down_exps.0.weight");
        REQUIRE(w != nullptr);
        CHECK_EQ(w->d.shape[1], m.n_ff / 2);
        CHECK_EQ(w->d.shard, RAD_SHARD_COL);
    }
    for (const char* split : {"128,126", "127,129", "256,0", "2,254"}) {
        RadBuilder b; enc(b); auto c = bc(0, 2, split);
        CHECK_EQ(qwen4exp_fp8::declare(&b, &m, &c), RAD_E_INVAL);
    }
}

TEST(qwen4_weighted_native_tp3_whole_expert_ranges) {
    std::vector<const char*> keys, vals; std::string types;
    auto m = meta(keys, vals, types);
    int base = 0;
    const int counts[] = {96, 96, 64};
    const std::string prefix = "blk.0.ffn_down_exps.";
    std::set<int> covered;
    for (int r = 0; r < 3; ++r) {
        RadBuilder b; enc(b); auto c = bc(r, 3, "96,96,64");
        c.max_spec = 0; // TP3 drafter geometry is separately gated.
        REQUIRE_EQ(qwen4exp_fp8::declare(&b, &m, &c), RAD_OK);
        const RecOp* s = find_op(b, "moe_scatter");
        if (!s) s = find_op(b, "moe_scatter_inv");
        REQUIRE(s != nullptr);
        CHECK_EQ(pint(s, "n_expert"), counts[r]);
        CHECK_EQ(pint(s, "expert_base"), base);
        int n = 0;
        for (const auto& w : b.weights) {
            if (w.name.rfind(prefix, 0) != 0 || w.name.size() < 7 ||
                w.name.substr(w.name.size() - 7) != ".weight") continue;
            const int e = atoi(w.name.c_str() + prefix.size());
            CHECK(e >= base && e < base + counts[r]);
            CHECK(covered.insert(e).second);
            CHECK_EQ(w.d.shape[1], m.n_ff);
            CHECK_EQ(w.d.shard, RAD_SHARD_NONE);
            ++n;
        }
        CHECK_EQ(n, counts[r]);
        CHECK(count_op(b, "all_reduce") > 0);
        base += counts[r];
    }
    CHECK_EQ(covered.size(), 256u);
}

TEST(qwen4_tp2_whole_experts_dflash2_passes) {
    std::vector<const char*> keys, vals; std::string types;
    auto m = meta(keys, vals, types);
    for (int depth : {3, 7}) {
        for (int rank = 0; rank < 2; ++rank) {
            RadBuilder b; enc(b); auto c = bc(rank, 2, "128,128");
            c.max_spec = depth;
            REQUIRE_EQ(qwen4exp_fp8::declare(&b, &m, &c), RAD_OK);
            CHECK_EQ(b.drafter.kind, RAD_DRAFT_BLOCK);
            CHECK_EQ(b.drafter.depth, depth);
            CHECK_EQ(b.drafter.block, depth + 1);
            for (int nseq : {1, 4}) {
                auto verify = kit(b, std::vector<int>(nseq, depth + 1), {});
                auto context = context_pass(b, *verify);
                auto query = query_pass(b, nseq, depth + 1, depth);
                auto passes = run_passes(b, qwen4exp_fp8::step,
                                         {verify.get(), context.get(), query.get()}, rank, 2);
                CHECK_PASSES(b, passes);
                for (const auto& run : passes) CHECK(!run->issues.empty());
            }
        }
    }
}

TEST(qwen4_tp2_ep_remote_real_layer_maps_and_speculative_issues) {
    RemoteScope scope;
    REQUIRE_EQ(bc_moe_remote_open_with(factory, 0, 2, 4, &remote_gen), BC_MOE_REMOTE_OK);
    REQUIRE(remote_gen != nullptr);
    std::vector<const char*> keys, vals; std::string types;
    auto m = meta(keys, vals, types);
    for (int rank = 0; rank < 2; ++rank) {
        RadBuilder b; enc(b); auto c = bc(rank, 2, "128,128");
        REQUIRE_EQ(qwen4exp_fp8::declare(&b, &m, &c), RAD_OK);
        CHECK_EQ(remote_maps.size(), rank == 0 ? 0u : 40u);
        CHECK_EQ(count_op(b, "moe_mailbox_publish"), 80);
        CHECK_EQ(count_op(b, "moe_mailbox_inject"), 40);
        CHECK_EQ(count_op(b, "moe_mailbox_add"), 40);
        for (const auto& op : b.ops) if (op.op == "moe_mailbox_publish") {
            CHECK_EQ(pint(&op, "expert_base"), rank * 128);
            CHECK_EQ(pint(&op, "n_expert"), 128);
            CHECK_EQ(pint(&op, "owner"), 77);
        }
        for (int nseq : {1, 4}) {
            auto verify = kit(b, std::vector<int>(nseq, 4), {});
            auto context = context_pass(b, *verify);
            auto query = query_pass(b, nseq, 4, 3);
            auto passes = run_passes(b, qwen4exp_fp8::step,
                                     {verify.get(), context.get(), query.get()}, rank, 2);
            for (const auto& run : passes) CHECK(run->step_fail.empty());
            CHECK_EQ(issue_count(b, *passes[0], "moe_mailbox_publish"), 40);
            CHECK_EQ(issue_count(b, *passes[0], "moe_mailbox_inject"), nseq == 1 ? 40 : 0);
            CHECK_EQ(issue_count(b, *passes[0], "moe_mailbox_add"), nseq == 1 ? 0 : 40);
            CHECK_EQ(issue_count(b, *passes[0], "ar_gather_hc_write"), nseq == 1 ? 40 : 0);
            for (int pass : {1, 2}) {
                CHECK_EQ(issue_count(b, *passes[pass], "moe_mailbox_publish"), 0);
                CHECK_EQ(issue_count(b, *passes[pass], "moe_mailbox_add"), 0);
                CHECK_EQ(issue_count(b, *passes[pass], "moe_mailbox_inject"), 0);
            }
        }
    }
    for (int layer = 0; layer < 40; ++layer) {
        REQUIRE_EQ(remote_maps[layer].size(), 256u);
        CHECK_EQ(remote_formats[layer], (1u << 2) | (1u << 7)); // rotated IQ8R
        for (int e = 0; e < 256; ++e) {
            CHECK_EQ(remote_maps[layer][e], e);
            CHECK_EQ(bc_moe_remote_skip_unit(remote_gen, e / 128, layer, e % 128, 64), e % 3 == 0 ? 1 : 0);
        }
    }
}

TEST(qwen4_ep_rejects_remote_diagnostic_modes) {
    std::vector<const char*> keys, vals; std::string types;
    auto m = meta(keys, vals, types);
    for (int mode : {1, 2}) {
        RemoteScope scope;
        remote_shadow = mode == 1; remote_mask = mode == 2;
        REQUIRE_EQ(bc_moe_remote_open_with(factory, 0, 2, 4, &remote_gen), BC_MOE_REMOTE_OK);
        REQUIRE(remote_gen != nullptr);
        RadBuilder b; enc(b); auto c = bc(0, 2, "128,128");
        CHECK_EQ(qwen4exp_fp8::declare(&b, &m, &c), RAD_E_UNSUPPORTED);
        CHECK(remote_maps.empty());
    }
}

RAD_TEST_MAIN()
