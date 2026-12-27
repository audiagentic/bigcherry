/* carousel.cpp -- the retention comparison the cache methods are judged on, card-free (RSC30).
 *
 *   bc_kv_cache_carousel [gpu host conversations entries-each cycles [carousel|zipf|hot [grow [seed]]]]
 *   bc_kv_cache_carousel production SCALE [HOST WS PATTERN [TICKS [SEED [pace]]]]   the grid at 1/SCALE, or one
 *                                     cell of it; TICKS more tier ticks after each request (its reply's decode-only
 *                                     steps), SEED the schedule's (0); `pace`: no copy the front does not need beside
 *                                     a decode-only step (PrefixCache::plan_writeback)
 *
 * A fixed set of conversations is visited, cycle after cycle, each visit its whole history plus a short new turn, with
 * a fresh competitor prompt between visits. The working set is larger than the host tier alone and fits VRAM and host
 * together only without duplicates, which is where a method that keeps host memory for capacity should reuse more.
 * Every request goes the engine's way: restore through PCBinding::restore_plan, the promotions reported and rebound,
 * the drops settled, a lookup, room made through PCBinding::evict, the publish, then the step's tier work (copies
 * planned and landed, the capacity pass, the scheduler's reserve trim).
 *
 * The schedule is generated before the run and is the same for every method, and no fault is injected. Per method it
 * reports reused tokens on returning visits, fresh prefill tokens, visits that reused their whole history, copies to
 * host and back, host entries given up, the room-making calls that had to wait for copies, how often the entry next to
 * leave VRAM had its copy, and duplicate host entries. The invariants (invariants.h) are checked as it runs. Two
 * oracles with no engine in the way, LRU and Belady, bound what the same capacity could reuse.
 *
 * overlap keeps the scheduler's reserve as its overlap. ov-step and ov-batch are the same method with a prefill step or
 * a copy batch as the size; they exist only here. */
#include "invariants.h"
#include "mem/kv.h"
#include "mem/kvtier.h"
#include "mem/pools.h"
#include "mem/prefix.h"
#include "rad_internal.h"
#include "sched/mem_iface.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <list>
#include <set>
#include <unordered_map>
#include <vector>

using namespace rad;

#define private public   /* scratch tool: reads pc_ and r_ */
namespace {
constexpr int kBlock = 16;
int g_shared = 0;
int g_keep = 4;   /* replay: blocks every conversation starts with */
/* Copies a tick may plan, as the engine sizes it at the production config (TierExec::sizes: four staging batches,
 * the batch clamped to its floor of 64 entries at the 27B entry size): 256. */
constexpr int64_t kMaxCopy = 256;
constexpr int32_t G = 1;
/* Tier ticks after each request's own, standing for the decode steps of its reply (production TICKS): copies the
 * engine makes between requests. */
int g_reply_ticks = 0;
uint64_t g_seed = 0;      /* production SEED */
bool g_pace = false;      /* production `pace` */

std::vector<KVGroupInfo> groups() {
    KVGroupInfo k;
    k.name = "full";
    k.decl.kind = RAD_KV_FULL;
    k.decl.dtype = RAD_BF16;
    k.decl.n_head_kv = 2;
    k.decl.head_dim = 8;
    k.block_size = kBlock;
    k.layers = { 0, 1 };
    return { KVGroupInfo{}, k };
}

struct Step {
    bool visit;            /* a returning conversation, or a competitor */
    int conv;              /* which conversation, or the competitor's id */
    int entries;           /* entries this request publishes: the conversation so far with its new turn, or the competitor */
    int prev;              /* a visit: entries the conversation had published before (its whole previous history) */
};

struct Result {
    int64_t returns = 0, reused = 0, fresh = 0, whole = 0, failed = 0;
    int64_t duplicates = 0, samples = 0, broken = 0, waits = 0;
    int64_t to_host = 0, promoted = 0, host_lost = 0, front_clean = 0, front_unclean = 0, evicted = 0;
    std::vector<int64_t> tick_leave, tick_copy;   /* per tier tick: VRAM entries that left since the last, copies */
    std::vector<double> plan_us, evict_us;        /* the tick's copy plan; each room-making call */
};

/* overlap with another overlap size, for the comparison only: the engine always passes the scheduler's reserve. Both
 * other sizes are engine values, a prefill step (--max-num-batched-tokens) and a tick's copy batch, in entries. */
class SizedOverlap final : public bc::kv_cache::CacheMethod {
public:
    explicit SizedOverlap(int64_t entries) : entries_(entries) {}
    std::string_view name() const override { return "overlap"; }
    bool exclusive() const override { return true; }
    int64_t overlap_target(int64_t) const override { return entries_; }
    void plan_writeback(const bc::kv_cache::WritebackRequest& q, bc::kv_cache::WritebackPlan& plan) override {
        bc::kv_cache::WritebackRequest sized = q;
        sized.reserve_entries = entries_;
        inner_->plan_writeback(sized, plan);
    }
    void plan_reclaim(const bc::kv_cache::ReclaimRequest& q, bc::kv_cache::ReclaimPlan& plan) override {
        inner_->plan_reclaim(q, plan);
    }
    bool admits(const bc::kv_cache::EntryValue& in, const bc::kv_cache::EntryValue& old) const override {
        return inner_->admits(in, old);
    }

private:
    const int64_t entries_;
    const std::unique_ptr<bc::kv_cache::CacheMethod> inner_ = bc::kv_cache::make_overlap();
};

class Carousel {
public:
    Carousel(const char* method, int gpu, int host, int convs, int each, int64_t step_tokens = 2048,
             int64_t max_copy = kMaxCopy, std::vector<int> lens = {}, int sample = 1, int concurrent = 1,
             bool chunked = false)
        : method_(method), convs_(convs), each_(each), max_copy_(max_copy), lens_(std::move(lens)), sample_(sample),
          concurrent_(concurrent), chunked_(chunked) {
        cfg_.vram_weights_mib = 1;
        cfg_.gpu_headroom_mib = 1;
        cfg_.host_pool_mib = 0;
        cfg_.max_seqs = 16;
        cfg_.checkpoint_interval = 64;
        cfg_.checkpoint_slots = 0;
        cfg_.prefix_cache = true;
        cfg_.kv_cache_keep = g_keep;
        cfg_.max_tok = step_tokens;
        const int64_t block_bytes = 2 * 2 * 2 * 8 * 2 * kBlock;   /* layers x k,v x heads x dim x bf16 x tokens */
        cfg_.vram_kv_mib = ((int64_t)gpu * block_bytes + (1 << 20) - 1) >> 20;
        ok_ = pools_.configure(cfg_, 0, &rad_malloc_allocator(), &rad_malloc_allocator()) >= 0 &&
              kv_.configure(groups(), cfg_, pools_.kv()) >= 0 &&
              pc_.configure(cfg_, &kv_, cfg_.checkpoint_interval) >= 0;
        IdleTiers::Config c;
        c.host_cap_bytes = (int64_t)host * 1024;
        c.entry_bytes = 1024;
        c.block_tokens = kBlock;
        const bool by_step = std::strcmp(method_, "ov-step") == 0, by_batch = std::strcmp(method_, "ov-batch") == 0;
        c.method = by_step || by_batch ? "overlap" : method_;
        ok_ = ok_ && tiers_.configure(c) >= 0 && tiers_.host_on();
        if (ok_ && (by_step || by_batch))
            CacheMethodTestAccess::set(tiers_, std::make_unique<SizedOverlap>(
                                                   by_step ? std::max<int64_t>(1, step_tokens / kBlock) : max_copy));
        pc_.set_tiers(&tiers_);
        tiers_.set_drop_sink([this](const BlockHash& h) { pc_.drop_offdevice(h); });
        binding_ = std::make_unique<PCBinding<PrefixCache>>(&pc_);
        binding_->flush_fn = [this]() { return flush(); };
    }
    bool ok() const { return ok_; }
    int64_t pool_blocks() { return kv_.total_blocks(G); }

    std::vector<int32_t> prompt(const Step& s) const {
        std::vector<int32_t> t;
        if (s.visit) {
            /* The conversation's stream, so a longer visit extends a shorter one; then half a block that is never
             * published (the reply about to be generated). */
            for (int i = 0; i < s.entries * kBlock; ++i) t.push_back((i < g_shared * kBlock ? 1000 : 100000 * (s.conv + 1)) + i);
            for (int i = 0; i < kBlock / 2; ++i) t.push_back(7 + i);
        } else {
            for (int i = 0; i < s.entries * kBlock; ++i) t.push_back(50000000 + 100000 * s.conv + i);
        }
        return t;
    }

    void run(const Step& s, bool counted) {
        const std::vector<int32_t> t = prompt(s);
        restore(t);
        std::vector<std::vector<int32_t>> found;
        const CacheHit hit = pc_.lookup(t, {}, &found);
        const uint64_t id = next_id_++;
        /* Admitted and published, or not: reuse counts only for a request that completed. */
        bool done = kv_.add_sequence(id) == RAD_OK;
        if (done && hit.n_attn_tokens > 0 && kv_.adopt(id, G, found[0], hit.n_attn_tokens) != RAD_OK) done = false;
        if (done && hit.n_attn_tokens > 0) pc_.note_adopted(t, {}, 0, hit.n_attn_tokens);
        if (done) {
            /* As the scheduler does: room for what the request is short of, until it fits or nothing more can go. With
             * `chunked_`, the prompt is admitted a step (--max-num-batched-tokens) at a time with a tier tick between
             * steps, as the engine prefills it; otherwise all at once. */
            const int64_t len = (int64_t)t.size();
            int64_t upto = chunked_ ? std::min<int64_t>(len, hit.n_attn_tokens + cfg_.max_tok) : len;
            int st = RAD_OK;
            for (;;) {
                st = kv_.ensure(id, upto);
                while (st == RAD_E_FULL) {
                    const int64_t want = (upto + kBlock - 1) / kBlock - (int64_t)kv_.block_table(id, G).size() -
                                         kv_.free_blocks(G);
                    const auto t0 = std::chrono::steady_clock::now();
                    const int64_t got = binding_->evict(std::max<int64_t>(8, want));
                    r_.evict_us.push_back(
                        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
                    st = kv_.ensure(id, upto);
                    if (got <= 0) break;
                }
                if (st != RAD_OK || upto >= len) break;
                step();
                upto = std::min<int64_t>(len, upto + cfg_.max_tok);
            }
            done = st == RAD_OK && pc_.insert(id, t, {}, { kv_.block_table(id, G) }, (int64_t)t.size(), {}, -1,
                                              hit.n_attn_tokens) == RAD_OK;
        }
        /* With `concurrent_` sequences, a request keeps its blocks while the next ones run (the pool they share). */
        if (kv_.has_sequence(id)) {
            if (done && concurrent_ > 1) live_.push_back(id);
            else kv_.free_sequence(id);
        }
        while ((int)live_.size() >= concurrent_ && !live_.empty()) {
            kv_.free_sequence(live_.front());
            live_.erase(live_.begin());
        }
        if (s.visit && counted && !done) ++r_.failed;
        if (s.visit && counted && done) {
            ++r_.returns;
            r_.reused += hit.n_attn_tokens;
            r_.fresh += (int64_t)t.size() - hit.n_attn_tokens;
            if (hit.n_attn_tokens >= s.prev * kBlock) ++r_.whole;   /* the entire previous history */
        }
        step();
        for (int k = 0; k < g_reply_ticks; ++k) step(/*decode_only=*/true);
        /* The whole-cache checks every `sample_` requests (every one at the small sizes). */
        if (++reqs_ % sample_ != 0) return;
        check();
    }

    void check() {
        const InvariantReport rep = CacheMethodTestAccess::check(tiers_, pc_, {});
        r_.broken += rep.clean() ? 0 : 1;
        if (!rep.clean() && r_.broken == 1) std::fprintf(stderr, "%s: %s\n", method_, rep.first.c_str());
        ++r_.samples;
        for (int c = 0; c < convs_; ++c)
            for (const BlockHash& h : chain(c)) r_.duplicates += pc_.indexed(h) && tiers_.droppable(h);
    }

    Result result() {
        const IdleTiers::Stats s = tiers_.stats();
        r_.to_host = s.to_host;
        r_.promoted = s.promoted;
        r_.host_lost = s.host_drops;
        r_.front_clean = s.front_clean;
        r_.front_unclean = s.front_unclean;
        r_.evicted = pc_.stats().evictions;
        return r_;
    }

private:
    /* The conversation's chain as far as it has grown (lens_), or its fixed length. */
    const std::vector<BlockHash>& chain(int c) {
        if ((int)chains_.size() <= c) chains_.resize((size_t)c + 1);
        const int n = lens_.empty() ? each_ : lens_[(size_t)c];
        std::vector<BlockHash>& ch = chains_[(size_t)c];
        if ((int)ch.size() < n) {
            const std::vector<int32_t> t = prompt({ true, c, n, 0 });
            ch.clear();
            BlockHash p;
            for (int b = 0; b < n; ++b) {
                p = chain_block_hash(p, t.data() + b * kBlock, kBlock, nullptr, 0, b * kBlock);
                ch.push_back(p);
            }
        }
        return ch;
    }

    /* The engine's bounded flush (Engine::flush_copies): land what is waiting, batch by batch. */
    bool flush() {
        bool landed = false;
        for (int round = 0; round < 64 && pc_.writeback_waiting(); ++round) {
            std::vector<TierJob> v;
            pc_.plan_writeback(max_copy_, &v);
            if (v.empty()) break;
            for (const TierJob& j : v) tiers_.report(j, true);
            landed = true;
        }
        if (landed) ++r_.waits;     /* a room-making call that had to wait for copies */
        return landed;
    }
    void restore(const std::vector<int32_t>& t) {
        Request q;
        q.id = next_id_;
        q.prompt = t;
        RestoreResult res{};
        const std::vector<BlockHash> want = binding_->restore_plan(q, 0, false, &res);
        std::vector<TierJob> jobs;
        for (const BlockHash& h : want) {
            TierJob j;
            if (!tiers_.plan_promote(h, &j)) break;
            jobs.push_back(std::move(j));
        }
        std::vector<int32_t> ids;
        const int64_t m = kv_.reserve_blocks(G, (int64_t)jobs.size(), &ids);
        for (size_t i = 0; i < jobs.size(); ++i) {
            TierJob& j = jobs[i];
            j.started = (int64_t)i < m;
            j.blocks.clear();
            if (j.started) j.blocks.push_back(ids[i]);
            tiers_.report(j, j.started, rad_mono_ns());
            if (!j.started) continue;
            if (pc_.rebind(j.key, j.blocks) != RAD_OK) {
                kv_.release_block(G, j.blocks[0]);
                pc_.abandon(j.key);
            }
        }
        pc_.settle();
    }
    /* What the engine does around a step: copies planned and landed, the capacity pass, the reserve trim. */
    void step(bool decode_only = false) {
        const int64_t leave = pc_.stats().drops + pc_.stats().evictions, copied = tiers_.stats().to_host;
        r_.tick_leave.push_back(leave - last_leave_);
        r_.tick_copy.push_back(copied - last_copy_);
        last_leave_ = leave;
        last_copy_ = copied;
        std::vector<TierJob> v;
        const auto t0 = std::chrono::steady_clock::now();
        if (pc_.writeback_waiting()) pc_.plan_writeback(max_copy_, &v, g_pace && decode_only);
        r_.plan_us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        for (const TierJob& j : v) tiers_.report(j, true);
        if (tiers_.starved()) {
            v.clear();
            tiers_.plan(8, &v);
            for (const TierJob& j : v) tiers_.report(j, true);
            pc_.settle();
        }
        const int64_t total = kv_.total_blocks(G), reserve = total / 4;
        pc_.note_reserve(G, reserve);
        const int64_t short_by = reserve - (total - kv_.held_blocks(G));
        if (short_by > 0) {
            const auto t0 = std::chrono::steady_clock::now();
            (void)pc_.trim(short_by);
            r_.evict_us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
    }

    const char* method_;
    int convs_, each_;
    int64_t max_copy_;
    std::vector<int> lens_;
    int sample_;
    int concurrent_;
    bool chunked_;
    int64_t last_leave_ = 0, last_copy_ = 0;
    std::vector<uint64_t> live_;
    int64_t reqs_ = 0;
    bool ok_ = false;
    Config cfg_;
    Pools pools_;
    KVManager kv_;
    PrefixCache pc_;
    IdleTiers tiers_;
    std::unique_ptr<PCBinding<PrefixCache>> binding_;
    std::vector<std::vector<BlockHash>> chains_;
    uint64_t next_id_ = 1;
    Result r_;
};

struct Random {
    uint64_t x;
    uint64_t next() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; }
    int between(int lo, int hi) { return lo + (int)(next() % (uint64_t)(hi - lo + 1)); }
};
}  // namespace


struct Shape { const char* name; int shared; std::vector<Step> steps; };

/* V = 1024 VRAM blocks. Lengths are in blocks; every schedule is fixed before the run. */
std::vector<Shape> shapes() {
    std::vector<Shape> out;
    int one_off = 0;
    auto shot = [&](Shape& sh, int blocks) { sh.steps.push_back({ false, one_off++, blocks, 0 }); };
    {   /* a few long chats returning in turn: together they outgrow VRAM */
        Shape sh{ "rotate", 0, {} };
        std::vector<int> len(5, 120);
        for (int round = 0; round < 12; ++round)
            for (int c = 0; c < 5; ++c) {
                const int prev = round ? len[c] : 0;
                if (round) len[c] += 16;
                sh.steps.push_back({ true, c, len[c], prev });
            }
        out.push_back(sh);
    }
    {   /* one long chat plus many short one-off requests */
        Shape sh{ "long+shorts", 0, {} };
        int len = 400;
        for (int round = 0; round < 20; ++round) {
            const int prev = round ? len : 0;
            if (round) len += 16;
            sh.steps.push_back({ true, 0, len, prev });
            for (int k = 0; k < 40; ++k) shot(sh, 40);
        }
        out.push_back(sh);
    }
    {   /* the same, but the long chat has already been reused twice before the one-offs start */
        Shape sh{ "reused+shorts", 0, {} };
        int len = 400;
        for (int k = 0; k < 3; ++k) {
            const int prev = k ? len : 0;
            if (k) len += 16;
            sh.steps.push_back({ true, 0, len, prev });
        }
        for (int round = 0; round < 17; ++round) {
            for (int k = 0; k < 40; ++k) shot(sh, 40);
            const int prev = len;
            len += 16;
            sh.steps.push_back({ true, 0, len, prev });
        }
        out.push_back(sh);
    }
    {   /* agent sessions: a shared 200-block prefix, own tails, some paused for long */
        Shape sh{ "agents", 200, {} };
        Random r{ 0x9e3779b97f4a7c15ull };
        std::vector<int> len(10, 240), seen(10, 0);
        for (int turn = 0; turn < 160; ++turn) {
            const int c = r.between(0, 9) < 7 ? r.between(0, 3) : r.between(4, 9);
            const int prev = seen[c] ? len[c] : 0;
            if (seen[c]) len[c] = std::min(len[c] + 16, 600);
            seen[c] = 1;
            sh.steps.push_back({ true, c, len[c], prev });
        }
        out.push_back(sh);
    }
    {   /* more chats than any tier size here holds; the recent ones come back more often */
        Shape sh{ "overflow", 0, {} };
        Random r{ 0x2545f4914f6cdd1dull };
        std::vector<int> len(30, 150), seen(30, 0);
        int cur = 0;
        for (int turn = 0; turn < 240; ++turn) {
            const int c = r.between(0, 9) < 6 ? (cur + r.between(0, 3)) % 30 : r.between(0, 29);
            if (turn % 10 == 9) ++cur;
            const int prev = seen[c] ? len[c] : 0;
            if (seen[c]) len[c] = std::min(len[c] + 10, 400);
            seen[c] = 1;
            sh.steps.push_back({ true, c, len[c], prev });
        }
        out.push_back(sh);
    }
    return out;
}

int main() {
    g_reply_ticks = 4;
    const int V = 1024;
    std::printf("shape,method,refused_pass,host_x,returns,history_blocks,reprefilled_blocks,reprefill_pct,whole_return_pct,"
                "last1_whole_pct,last3_whole_pct,host_lost,broken,last1_fits_broken_pct,last3_fits_broken_pct\n");
    for (const Shape& sh : shapes())
        for (const char* label : { "copy-all", "overlap", "keep-recent:4", "keep-recent:8" })
            for (const bool refused : { true })
                for (const double x : { 0.25, 0.5, 1.0, 2.0 }) {
                    const std::string lab = label;
                    const std::string name = lab.substr(0, lab.find(':'));
                    const char* method = name.c_str();
                    g_keep = lab.find(':') == std::string::npos ? 4 : std::atoi(label + lab.find(':') + 1);
                    if (refused) ::unsetenv("BC_NO_REFUSED"); else ::setenv("BC_NO_REFUSED", "1", 1);
                    g_shared = sh.shared;
                    Carousel c(method, V, (int)(V * x), 0, 0, 2048, kMaxCopy, {}, 10);
                    if (!c.ok()) { std::fprintf(stderr, "setup failed\n"); return 2; }
                    std::vector<std::pair<int, int>> recent;   /* (conversation, blocks), newest first */
                    int64_t f1 = 0, b1 = 0, f3 = 0, b3 = 0;
                    int64_t returns = 0, history = 0, lost = 0, whole = 0, n1 = 0, w1 = 0, n3 = 0, w3 = 0, failed = 0;
                    for (const Step& s : sh.steps) {
                        /* before the request: are the last N conversations still whole, start included? Counted apart
                         * where those N hold no more distinct blocks than VRAM and host together. */
                        std::set<std::pair<uint64_t, uint64_t>> uni;
                        bool w[3] = { true, true, true };
                        for (size_t i = 0; i < recent.size() && i < 3; ++i) {
                            const std::vector<int32_t> t = c.prompt({ true, recent[i].first, recent[i].second, 0 });
                            BlockHash p;
                            bool all = true;
                            for (int b = 0; b < recent[i].second; ++b) {
                                p = chain_block_hash(p, t.data() + b * kBlock, kBlock, nullptr, 0, b * kBlock);
                                uni.insert({ p.lo, p.hi });
                                all = all && c.pc_.indexed(p);
                            }
                            w[i] = all;
                            const bool fits = (int64_t)uni.size() <= V + (int64_t)(V * x);
                            if (i == 0 && fits) { ++f1; b1 += !w[0]; }
                            if (i == 0) { ++n1; w1 += all; }
                            ++n3; w3 += all;
                        }
                        if (!recent.empty() && (int64_t)uni.size() <= V + (int64_t)(V * x)) {
                            ++f3;
                            b3 += !(w[0] && w[1] && w[2]);
                        }
                        const int64_t reused = c.r_.reused, done = c.r_.returns;
                        c.run(s, s.visit);
                        if (!s.visit) continue;
                        if (s.prev) {
                            if (c.r_.returns == done) ++failed;
                            const int64_t got = std::min<int64_t>((c.r_.reused - reused) / kBlock, s.prev);
                            ++returns; history += s.prev; lost += s.prev - got; whole += got >= s.prev;
                        }
                        for (size_t i = 0; i < recent.size(); ++i)
                            if (recent[i].first == s.conv) { recent.erase(recent.begin() + (long)i); break; }
                        recent.insert(recent.begin(), { s.conv, s.entries });
                    }
                    const Result r = c.result();
                    std::printf("%s,%s,%d,%.2f,%lld,%lld,%lld,%.1f,%.1f,%.1f,%.1f,%lld,%lld,%.1f,%.1f\n", sh.name, label, refused, x,
                                (long long)returns, (long long)history, (long long)lost, 100.0 * lost / history,
                                100.0 * whole / returns, 100.0 * w1 / n1, 100.0 * w3 / n3, (long long)r.host_lost,
                                (long long)(r.broken + failed), f1 ? 100.0 * b1 / f1 : -1.0, f3 ? 100.0 * b3 / f3 : -1.0);
                    std::fflush(stdout);
                }
    return 0;
}
