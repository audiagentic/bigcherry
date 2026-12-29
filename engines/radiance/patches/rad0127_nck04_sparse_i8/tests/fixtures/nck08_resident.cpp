// Compile the actual inserted block with controllable per-rank memory probes.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <string>
#include <vector>

constexpr int64_t kMiB = 1024 * 1024;
struct Config {
    std::string placement = "expert_tiered", tp_ownership = "explicit";
    int64_t max_seqs = 4, vram_kv_mib = 7, vram_weights_mib = 15;
    int64_t vram_claim = 0, gpu_memory_mib = 0;
    std::string expert_split_fit = "spill", effective_expert_split, kv_cache_priority = "experts-first";
    bool expert_helpers = false;
    int64_t kv_cache_tokens = 0;
    std::vector<int> devices;
    bool copyless_residents = false, weights_disk_tier = false, kv_streams = false;
};
struct Fact {
    int64_t statics = kMiB, experts = 13 * kMiB, arena = kMiB;
    int64_t expert_count = 2, expert_least = 2, expert_spare = 0, kv_one = 0, expert_floor = 0;
    bool lends = true;
    bool unified = false;
    int64_t weights = 15*kMiB, kv = 7*kMiB, unusable = 0;
};
struct KVManager {
    static constexpr int64_t kUnboundedTokens = INT64_MAX;
    bool zero = true;
    int64_t paged_tokens(int64_t bytes) const {
        return zero ? kUnboundedTokens : 100 * (bytes / kMiB);
    }
    int64_t pool_mib_for_tokens(int64_t tokens, int64_t max_mib) const {
        const auto needed = zero ? 1 : (tokens + 99) / 100;
        return needed <= max_mib ? needed : -1;
    }
};
int64_t vram_budget_rank_spare_mib(const Config&, const std::vector<Fact>&, int i, bool named) {
    assert(!named);
    return i == 2 ? 8 : 0;
}
struct Footprint {
    int64_t owned_per_layer = 2;
    int64_t experts, spare;
    Footprint(int64_t payload = 0, int64_t extra = 0) : experts(payload), spare(extra) {}
};
int64_t expert_vram_floor(Footprint n, int64_t host) {
    assert(host == 0);
    return n.experts + n.spare;
}
using VramFacts = Fact;
struct VramBudget { int64_t claimable; };
constexpr int RAD_OK = 0;
int vram_budget_trial(const Config&, const std::vector<Fact>& facts, VramBudget* b) {
    const auto& f = facts.front();
    b->claimable = f.weights + f.kv + f.unusable;
    return RAD_OK;
}
int64_t vram_budget_suggested_experts(int64_t room, int64_t bytes, int64_t) {
    return (room / bytes) & ~int64_t{1};
}
// NCK23_RULE

#define RAD_INFO(...) ((void)0)
namespace bc_plan {
std::string path;
const std::string& rank_measure_out() { return path; }
}
int64_t g_rank_helper_cap = -1;
int policy;
int bc_serving_remote_settings(int64_t* rows, uint32_t* skip, uint32_t* shadow, uint32_t* mask) {
    *rows = policy==1 ? 0 : 1;
    *skip = policy!=2;
    *shadow = policy==3;
    *mask = policy==4;
    return policy!=5;
}
// NCK22_CAP

int main() {
    for (policy=0; policy<=5; ++policy) {
        bc_plan::path = policy ? "plan" : "";
        bc_plan_memory_helper_cap(42);
        assert(g_rank_helper_cap==-1);
    }
    policy=0;
    bc_plan_memory_helper_cap(-1);
    assert(g_rank_helper_cap==0);
    for (int mode=0;mode<=44;++mode) {
        struct { const char *arch_id = "mistrallarge5"; int n_expert = 6; } meta_;
        Config cfg_;
        bool broker_ = false;
        std::vector<int> ranks_(3), cheaper{0,1};
        std::vector<Fact> facts(3);
        Fact vb;
        KVManager empty{}, full{false};
        std::vector<KVManager*> probes{&empty,&empty,&full};
        std::vector<Footprint> wfs{18*kMiB,18*kMiB,16*kMiB};
        std::vector<Config> rank_cfg_(3,cfg_);
        std::string kept;
        int64_t T = 700, ctx = 256, kv_planned_tokens_ = T;
        switch(mode) {
        case 1: cfg_.gpu_memory_mib=20; break;
        case 2: broker_=true; break;
        case 3: cfg_.vram_claim=1; break;
        case 4: cfg_.copyless_residents=true; break;
        case 5: cfg_.kv_streams=true; break;
        case 6: facts[0].unified=true; break;
        case 7: wfs[2]=23*kMiB; break; // cannot preserve even the common 700
        case 8: wfs[1]=21*kMiB; break; // no room for fixed costs
        case 9: meta_.arch_id="another"; break;
        case 10: probes[2]=nullptr; break;
        case 11: cfg_.weights_disk_tier=true; break;
        case 12: cfg_.tp_ownership.clear(); break;
        case 13: cfg_.placement="auto"; break;
        case 14: T=1100; break; // retain rounded capacity
        }
        if (mode>=18) {
            size_t count = mode==37 ? 3 : (mode==18 || mode==35 || mode==36) ? 1 : 2;
            ranks_.resize(count);
            facts.resize(count);
            rank_cfg_.resize(count);
            wfs.assign(count, Footprint(13*kMiB, 2*kMiB));
            cfg_.tp_ownership.clear();
            vb.unusable=kMiB;
            if(mode==20) ++wfs.back().spare; // last rank misses by one byte
            if(mode==21) --vb.unusable;
            if(mode==22) meta_.arch_id="another";
            if(mode==23) facts.back().unified=true;
            if(mode==24) --facts.back().experts;
            if(mode==25) broker_=true;
            if(mode==26) cfg_.placement="fixed";
            if(mode==27) cfg_.placement="host";
            if(mode==28) cfg_.vram_claim=1;
            if(mode==29) cfg_.gpu_memory_mib=22;
            if(mode==30) cfg_.copyless_residents=true;
            if(mode==31) cfg_.weights_disk_tier=true;
            if(mode==32) cfg_.kv_streams=true;
            if(mode==33) cfg_.placement="auto";
            if(mode==34) rank_cfg_[0].vram_weights_mib=17; // already covered by its own allocation
        } else if (mode>=15) {
            // The short common pools have reached their ceilings. Rank 1
            // needs exactly one further MiB to preserve the target.
            wfs[1]=21*kMiB;
            vb.weights-=kMiB/2;
            vb.unusable=kMiB+kMiB/2;
            if (mode==16) --vb.unusable; // rounded pools already spent the difference
            if (mode==17) cfg_.gpu_memory_mib=22;
        }
        if (mode==35) vb.unusable=0;
        if (mode==36) --vb.unusable;
        if (mode >= 38) {
            constexpr int64_t unit = 2535424;
            constexpr int64_t spare = 34 * unit + 4096;
            constexpr int64_t claimable = 31522108920;
            meta_.arch_id = "another";
            cfg_.kv_cache_tokens = mode == 41 ? 0 : 1048576;
            policy = mode == 40 ? 2 : 0;
            const size_t count = mode == 42 ? 2 : 1;
            ranks_.resize(count);
            facts.resize(count);
            rank_cfg_.resize(count);
            const int64_t payload = (mode == 38 ? 2184 : 3486) * unit;
            wfs.assign(count, Footprint(payload, spare));
            for (size_t i = 0; i < count; ++i) {
                auto& f = facts[i];
                f.statics = 5800083456;
                f.experts = payload;
                f.unified = mode == 43;
                rank_cfg_[i].vram_weights_mib = (f.statics + payload + kMiB - 1) / kMiB;
                rank_cfg_[i].vram_kv_mib = 16018;
            }
            vb.weights = facts.front().statics + payload;
            vb.kv = 16018 * kMiB;
            vb.unusable = claimable - vb.weights - vb.kv - (mode == 44 ? kMiB : 0);
        }
        g_rank_helper_cap = -1;
        // The general rule takes each card's actual room. Unlike the old TP3
        // special case it needs neither an architecture name nor tp-ownership.
        if (mode < 18) {
            cfg_.vram_weights_mib = cfg_.vram_kv_mib = 0;
            auto bc_kv_probes = probes;
            if (!probes[2]) bc_kv_probes.clear();
            // NCK23_GUARDS
            if (excluded) {
                assert((mode >= 1 && mode <= 6) || mode == 10 || mode == 11 || mode == 13 || mode == 17);
                continue;
            }
            for (int i = 0; i < 3; ++i) {
                facts[i].weights = vb.weights;
                facts[i].unusable = vb.unusable + (i == 2 ? 8 * kMiB : 0);
            }
            const auto r = vram_partial_fit(cfg_, {wfs[0].experts, wfs[1].experts, wfs[2].experts},
                {kMiB,kMiB,7*kMiB}, std::max(T, ctx*cfg_.max_seqs),
                [&](size_t i, int64_t mib) { return probes[i]->paged_tokens(mib*kMiB); }, &facts);
            assert(r.per_rank);
            if (mode == 7 || mode == 8 || mode == 16) {
                assert(r.partial && !r.fit);
                assert(r.tokens >= 700);
                assert(r.weights_mib[mode == 7 ? 2 : 1] == (mode == 7 ? 23 : 21));
            } else {
                assert(r.fit);
                assert(r.tokens == (mode == 14 ? 1100 : 1024));
                assert(r.weights_mib[0] == 19 && r.weights_mib[1] == (mode == 15 ? 22 : 19));
                assert(r.weights_mib[2] == 17);
            }
            continue;
        }
        // NCK08_BODY
        if (mode >= 38) {
            constexpr int64_t unit = 2535424;
            const int64_t weights = rank_cfg_.front().vram_weights_mib;
            assert(rank_cfg_.front().vram_kv_mib == 16018);
            if (mode == 38) {
                assert(g_rank_helper_cap / unit == 3486);
                assert(weights == (facts.front().statics + wfs.front().experts + wfs.front().spare + kMiB - 1) / kMiB);
            } else if (mode == 39) {
                assert(g_rank_helper_cap / unit == 3486);
                assert(weights == 14043); // payload, shadow slots and staging, beside the stated cache
            } else if (mode == 44) {
                assert(g_rank_helper_cap / unit == 3485);
                assert(weights == 13961); // fitting the entire weights pool is required
            } else {
                assert(g_rank_helper_cap == -1);
                assert(weights == 13961);
            }
            continue;
        }
        if (mode==18) assert(g_rank_helper_cap==13*kMiB);
        else if (mode==35 || mode==36) assert(g_rank_helper_cap==12*kMiB);
        else assert(g_rank_helper_cap==-1);
        if (mode==18 || mode==19) {
            assert(kv_planned_tokens_==700);
            for(const Config& r:rank_cfg_)
                assert(r.vram_weights_mib==16 && r.vram_kv_mib==7);
        } else if (mode==34) {
            assert(rank_cfg_[0].vram_weights_mib==17 && rank_cfg_[1].vram_weights_mib==16);
            for(const Config& r:rank_cfg_) assert(r.vram_kv_mib==7);
        } else {
            assert(kv_planned_tokens_==700);
            for(const Config& r:rank_cfg_)
                assert(r.vram_weights_mib==15 && r.vram_kv_mib==7);
        }
    }
}
