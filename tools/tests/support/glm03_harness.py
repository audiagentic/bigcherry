"""The C++ harness and Glimmer's plane string that the KV-first tests compile and run."""
HARNESS = r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
enum { MAX_RANKS = 8, RAD_OK = 0, RAD_E_INVAL = -1, RAD_E_SHAPE = -2, RAD_E_UNSUPPORTED = -3 };
struct Geom {
    int world = 1, rank = 0, attn_world = 1, attn_rank = 0;
    bool attn_zero = false, tp_owned_ok = true, tp_owned = false, kv_copied = false;
    bool nck_owned_ok = false;
    int64_t own_shared = 0, own_shared_lo = 0, own_shared_all = 0;
    int64_t n_head = 0, n_head_kv = 0, n_head_all = 0, n_head_kv_all = 0, head_dim = 128, kv_off = 0;
    int64_t n_ff = 0, n_ff_all = 0, n_vocab = 0, n_vocab_all = 0, vocab_off = 0;
    int64_t own_q_lo = 0, own_kv_lo = 0, own_ff_lo = 0;
    int64_t own_gdn_k_lo = 0, own_gdn_v_lo = 0, own_gdn_k = 0, own_gdn_v = 0, own_gdn_k_all = 0, own_gdn_v_all = 0;
    int64_t own_kv_split[MAX_RANKS] = {}, own_ff_split[MAX_RANKS] = {}, own_kv_first[MAX_RANKS] = {}, own_q_split[MAX_RANKS] = {};
};
struct Ctx { const char* tp_ownership; const char* calib_dir; };
static int64_t shard_extent(int64_t n, int w, int r) { return n / w + (r < n %% w ? 1 : 0); }
static int64_t shard_begin(int64_t n, int w, int r) { return (n / w) * r + (r < n %% w ? r : n %% w); }
%s
static int owned(Geom& g, const Ctx* c) {
%s
    return 1;
}
int main(int argc, char** argv) {
    /* argv: spec world heads kv_heads ffn */
    const int W = std::atoi(argv[2]);
    for (int r = 0; r < W; ++r) {
        Geom g;
        g.world = W; g.rank = r;
        g.n_head_all = std::atoll(argv[3]); g.n_head_kv_all = std::atoll(argv[4]); g.n_ff_all = std::atoll(argv[5]);
        g.n_vocab_all = 202048;
        Ctx c{ argv[1], nullptr };
        const int rc = owned(g, &c);
        if (rc != RAD_OK) { std::printf("refused %%d\n", rc); return 0; }
        std::printf("q=%%lld@%%lld kv=%%lld@%%lld kvoff=%%lld ff=%%lld@%%lld copied=%%d firsts=%%lld,%%lld,%%lld\n",
                    (long long)g.n_head, (long long)g.own_q_lo, (long long)g.n_head_kv, (long long)g.own_kv_lo,
                    (long long)g.kv_off, (long long)g.n_ff, (long long)g.own_ff_lo, (int)g.kv_copied,
                    (long long)g.own_kv_first[0], (long long)g.own_kv_first[1], (long long)g.own_kv_first[2]);
    }
}
"""

GLIMMER = "kv=1,1,1;kvfirst=0,0,1;q=8,8,16;ffn=7424,7424,5120"
