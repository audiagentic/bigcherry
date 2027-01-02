// Card-free: `expert-split` on the Hy4 architecture. Reuses the fixture of Radiance's own draft test, which brings main().
#include "hyv4flash_dfly21_test.cpp"
#include <set>

namespace {
RadEncoding expert_enc(bool four_bit) {
    RadEncoding e = rad_enc_affine(four_bit ? RAD_I4 : RAD_I8, RAD_BF16, 1, 128);
    if (!four_bit) rad_enc_copy_str(e.transform, "fwht128");
    return e;
}
int declare_hy4(RadBuilder& b, int rank, int world, const char* split, bool four_bit = false) {
    MetaKV mk = make_hy4_meta(true, 7);
    RadModelMeta m = *mk.meta();
    m.n_expert = 8;
    b.kv_block = 4;
    b.encs.push_back({ "ffn_gate_up_exps.", expert_enc(four_bit) });
    b.encs.push_back({ "ffn_down_exps.", expert_enc(four_bit) });
    b.encs.push_back({ ".", make_bf16_enc() });
    RadBuildCtx c = spec_ctx(rank, world, 7);
    c.expert_split = split;
    return hyv4flash::declare(&b, &m, &c);
}
std::vector<const RecWeight*> down_weights(const RadBuilder& b, std::set<int>* ids) {
    const std::string prefix = "blk.1.ffn_down_exps.";
    std::vector<const RecWeight*> out;
    for (const auto& w : b.weights)
        if (w.name.rfind(prefix, 0) == 0 && w.name.size() > 7 && w.name.substr(w.name.size() - 7) == ".weight") {
            out.push_back(&w);
            ids->insert(atoi(w.name.c_str() + prefix.size()));
        }
    return out;
}
}  // namespace

TEST(hy4_split_gives_whole_quantised_experts) {
    for (const bool four_bit : { false, true })
    for (const auto& split : { std::pair<const char*, std::vector<int>>{ "4,4", { 4, 4 } },
                               { "6,2", { 6, 2 } }, { "2,6", { 2, 6 } } }) {
        int base = 0;
        for (int rank = 0; rank < 2; ++rank) {
            RadBuilder b{};
            REQUIRE_EQ(declare_hy4(b, rank, 2, split.first, four_bit), RAD_OK);
            std::set<int> ids;
            const auto ws = down_weights(b, &ids);
            CHECK_EQ((int)ws.size(), split.second[rank]);
            CHECK_EQ((int)ids.size(), split.second[rank]);
            CHECK(!ids.empty() && *ids.begin() == base && *ids.rbegin() == base + split.second[rank] - 1);
            for (const auto* w : ws) CHECK_EQ(w->d.shape[1], 512);
            auto dec = kit(b, { 1, 1 }, {});
            auto v = run_passes(b, hyv4flash::step, { dec.get() }, rank, 2);
            CHECK_PASSES(b, v);
            base += split.second[rank];
        }
    }
}

TEST(hy4_without_split_keeps_slices_and_bad_lists_are_refused) {
    RadBuilder b{};
    REQUIRE_EQ(declare_hy4(b, 0, 2, nullptr), RAD_OK);
    std::set<int> ids;
    const auto ws = down_weights(b, &ids);
    CHECK_EQ((int)ids.size(), 8);
    for (const auto* w : ws) CHECK_EQ(w->d.shape[1], 256);
    for (const char* bad : { "4,2", "5,3", "8,0", "8", "4,2,2" }) {
        RadBuilder r{};
        CHECK_EQ(declare_hy4(r, 0, 2, bad), RAD_E_INVAL);
    }
    RadBuilder one{};
    CHECK_EQ(declare_hy4(one, 0, 1, "8"), RAD_E_INVAL);
}
