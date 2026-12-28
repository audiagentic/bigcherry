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
    bool copyless_residents = false, weights_disk_tier = false, kv_streams = false;
};
struct Fact {
    int64_t statics = kMiB, experts = 13 * kMiB, arena = kMiB;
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
    int64_t experts, spare;
    Footprint(int64_t payload = 0, int64_t extra = 0) : experts(payload), spare(extra) {}
};
int64_t expert_vram_floor(Footprint n, int64_t host) {
    assert(host == 0);
    return n.experts + n.spare;
}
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
    for (int mode=0;mode<=37;++mode) {
        struct { const char *arch_id = "mistrallarge5"; } meta_;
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
        g_rank_helper_cap = -1;
        // NCK08_BODY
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
        } else if (mode==15) {
            assert(kv_planned_tokens_==1024);
            assert(rank_cfg_[1].vram_weights_mib==22 && rank_cfg_[1].vram_kv_mib==1);
            assert(rank_cfg_[2].vram_weights_mib==17 && rank_cfg_[2].vram_kv_mib==11);
        } else if (mode==0 || mode==14) {
            assert(kv_planned_tokens_==(mode ? 1100 : 1024));
            for(int i=0;i<3;++i) {
                assert(rank_cfg_[i].vram_weights_mib==(i==2 ? 17 : 19));
                assert(rank_cfg_[i].vram_kv_mib==(i==2 ? 11 : 1));
            }
        } else {
            assert(kv_planned_tokens_==700);
            for(const Config& r:rank_cfg_)
                assert(r.vram_weights_mib==15 && r.vram_kv_mib==7);
        }
    }
}
