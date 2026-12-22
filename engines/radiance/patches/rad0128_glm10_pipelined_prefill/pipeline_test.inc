/* GLM10: assert schedule, launch band and KV coordinates rather than a steps hash. */
TEST(museglimmer_pipeline_schedule_and_cache_bindings) {
    for (int world : {2, 3})
        for (int rank = 0; rank < world; ++rank)
            for (int fusion = 0; fusion < 4; ++fusion)
            for (bool packed : {false, true}) {
                MetaKV mk = muse_meta_iq8r();
                RadModelMeta meta = *mk.meta();
                meta.n_embd = 6656; meta.n_head = 32; meta.n_head_kv = 2;
                meta.head_dim = 128; meta.n_ff = 19968;
                // Keep every TP3 rank's aligned vocabulary shard nonempty.
                meta.n_vocab = 1536;
                RadBuilder b;
                b.encs = muse_iq8r_encs();
                if (!(fusion & 1)) b.undeclared.insert("qkv_norm_rope_kv_store");
                if (!(fusion & 2)) b.undeclared.insert("act_mul");
                RadBuildCtx ctx = muse_ctx(rank, world);
                ctx.max_tok = 4096; ctx.max_seqs = 8; ctx.max_ctx = 131072;
                ctx.kv_dtype = packed ? RAD_U8 : RAD_I8;
                ctx.kv_layout = packed ? RAD_KVQ_B16I8 : RAD_KVQ_NONE;
                ctx.pipelined_prefill_min_rows = 128;
                if (world == 3)
                    ctx.tp_ownership = "kv=1,1,1;kvfirst=0,0,1;q=8,8,16;ffn=7424,7424,5120";
                if (packed && world == 3 && rank < 2) {
                    // These ranks have local GQA8. rad0052 deliberately
                    // admits packed KV only at GQA16; packed GQA8 readers
                    // are outside GLM10. Rank 2 retains GQA16.
                    REQUIRE_EQ(stderr_of_rc([&] {
                        return museglimmer::declare(&b, &meta, &ctx);
                    }), RAD_E_UNSUPPORTED);
                    continue;
                }
                REQUIRE_EQ(museglimmer::declare(&b, &meta, &ctx), RAD_OK);
                const auto& m = museglimmer::g_model[rad_build_slot(&ctx)];
                REQUIRE(m.pipe_on);
                for (int shape = 0; shape < 4; ++shape) {
                    const std::vector<int> dq = shape < 2 ? std::vector<int>{}
                                                          : std::vector<int>{1, 1};
                    const std::vector<int> pq = shape % 2 ? std::vector<int>{96, 160}
                                                          : std::vector<int>{256};
                    auto k = kit(b, dq, pq, 8192);
                    k->b.cu_seqlens_h = k->cu.data();
                    // The window table has rebased; used differs from token positions.
                    std::vector<int32_t> win = k->used;
                    for (size_t s = dq.size(); s < win.size(); ++s) win[s] -= 4096;
                    k->kv[m.kv_win - 1].seqused = win.data();
                    auto v = step_checked(b, k.get(), rank, world);
                    const auto& c = *v[0];
                    const auto ops = issued_ops(b, c);
                    CHECK_EQ(count_issued(ops, "all_reduce"), 2 + 4 * (int)m.layers.size());
                    CHECK_EQ(count_issued(ops, "attn_paged"), 2 * (int)m.layers.size());
                    CHECK_EQ(count_issued(ops, "kv_len_trim"), shape % 2 ? 0 : 2);
                    CHECK_EQ(count_issued(ops, "qkv_norm_rope_kv_store"),
                             (fusion & 1) ? 2 * (int)m.layers.size() : 0);
                    CHECK_EQ(count_issued(ops, "act_mul"),
                             (fusion & 2) ? 2 * (int)m.layers.size() : 0);
                    int trims = 0;
                    for (const auto& i : c.issues) {
                        const auto* op = b.op_of(i.op);
                        REQUIRE(op != nullptr);
                        if (op->op == "all_reduce") {
                            CHECK_EQ(i.lane, 1);
                            CHECK_EQ(pint(op, "overlap"), 1);
                            CHECK_EQ(pint(op, "exact"), 1);
                            CHECK(i.n < k->b.n_tok * m.g.n_embd);
                            // Every boundary except the final drain has the other
                            // piece's compute before lane 0 joins lane 1.
                            const size_t at = (size_t)(&i - c.issues.data());
                            size_t until = c.issues.size();
                            for (const auto& j : c.joins)
                                if (j.from == 1 && j.to == 0 && j.at > at) {
                                    until = j.at;
                                    break;
                                }
                            if (i.op != m.layers.back().op_far_ov ||
                                i.opd[0].offset == 0) {
                                bool compute = false;
                                for (size_t n = at + 1; n < until; ++n) {
                                    const auto* o = b.op_of(c.issues[n].op);
                                    compute |= c.issues[n].lane == 0 && o &&
                                               (o->op == "gemm_nt_q" || o->op == "embed_lookup");
                                }
                                CHECK(compute);
                            }
                        }
                        if (op->op == "attn_paged") {
                            CHECK_EQ(i.lane, 0);
                            CHECK_EQ(i.n, k->b.max_q_len);
                        }
                        if (op->op == "kv_len_trim") {
                            const auto* used = trims++ == 0 ? win.data() : k->used.data();
                            CHECK(i.opd[0].raw == used + dq.size());
                            CHECK_EQ(i.opd[2].offset, (int64_t)dq.size());
                            CHECK_EQ(i.opd[0].rows, 1);
                        }
                    }
                    // B cannot recycle a window slot while A is reading it.
                    for (size_t li = 0; li < m.layers.size(); ++li) {
                        const auto& layer = m.layers[li];
                        const auto store = layer.op_qkv_store ? layer.op_qkv_store : layer.op_kv;
                        REQUIRE(store != 0);
                        std::vector<size_t> stores, attns;
                        for (size_t n = 0; n < c.issues.size(); ++n) {
                            if (c.issues[n].op == store) stores.push_back(n);
                            if (c.issues[n].op == m.layers[li].op_attn) attns.push_back(n);
                        }
                        REQUIRE_EQ(stores.size(), (size_t)2);
                        REQUIRE_EQ(attns.size(), (size_t)2);
                        if (layer.op_qkv_store) {
                            const auto& a = c.issues[stores[0]];
                            const auto& z = c.issues[stores[1]];
                            CHECK_EQ(a.n + z.n, k->b.n_tok);
                            const auto* slots = k->kv[(layer.full ? m.kv_full : m.kv_win) - 1].slot_mapping;
                            CHECK(a.opd[6].raw == slots);
                            CHECK(z.opd[6].raw == slots + a.n);
                            if (layer.rope) CHECK(z.opd[3].raw == k->b.positions + a.n);
                        }
                        CHECK(stores[0] < attns[0]);
                        CHECK(attns[0] < stores[1]);
                        CHECK(stores[1] < attns[1]);
                        if (shape % 2 == 0) {
                            const auto& first = c.issues[attns[0]];
                            const auto& second = c.issues[attns[1]];
                            CHECK_EQ(first.opd[2].rows, k->b.n_seq);
                            CHECK_EQ(second.opd[2].rows, 1);
                            CHECK(second.opd[6].raw ==
                                  (const int32_t*)first.opd[6].raw + k->b.n_seq);
                            CHECK_EQ(first.opd[3].handle,
                                     m.b_pipe_used[m.layers[li].full ? 1 : 0]);
                            const auto* used = m.layers[li].full ? k->used.data() : win.data();
                            CHECK(second.opd[3].raw == used + dq.size());
                        }
                    }
                }
            }
}

TEST(museglimmer_pipeline_falls_back_and_obeys_options) {
    for (int mode : {BC_PIPE_AUTO, BC_PIPE_ON, BC_PIPE_OFF}) {
        RadBuilder b;
        b.encs = muse_iq8r_encs();
        RadBuildCtx ctx = muse_ctx(0, 2);
        ctx.max_tok = 4096;
        ctx.pipelined_prefill = mode;
        ctx.pipelined_prefill_min_rows = 128;
        REQUIRE_EQ(museglimmer::declare(&b, muse_meta_iq8r().meta(), &ctx), RAD_OK);
        for (int shape = 0; shape < 6; ++shape) {
            auto k = shape == 0 ? kit(b, {}, {120})
                   : shape == 1 ? kit(b, {1, 1}, {})
                   : shape == 2 ? kit(b, {}, {129})
                                : kit(b, {}, {256});
            if (shape == 3) k->b.ckpt_cut = 32;
            if (shape == 4) k->b.n_spec = 1;
            auto v = step_checked(b, k.get(), 0, 2);
            bool lane1 = false;
            for (const auto& i : v[0]->issues) lane1 |= i.lane == 1;
            CHECK_EQ(lane1, mode != BC_PIPE_OFF && shape == 5);
        }
    }
}
