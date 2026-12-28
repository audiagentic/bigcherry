// HL02 T1: the exact two-shot's pattern, GPU pull from host memory against a CPU push into one card.
// One kernel a card sums BF16 partials of all cards in two phases, in blocks and pieces, in the order of the
// production exchange (libr4d two-shot as kernel-shared/exchange rewrites it, ts_fuse=1 and ts_once=1): a card writes
// its part into the owner's host buffer, the owner writes its reduced shard once, one handshake a step, one thread a
// peer polls, and piece p+1 goes out and piece p-1 comes in as one loop before piece p is summed. Every result word is
// verified on the card with data that changes every iteration. Lab only; needs a lease on every visible card.
//
// Build: hipcc -O2 -mavx2 --offload-arch=gfx1100 --offload-arch=gfx1201 twoshot_push.hip -o twoshot_push -lpthread -lhsa-runtime64
// Usage: twoshot_push --shares 64,64,0 [--alt 32,96,0 --alt 0,128,0] [--push 0] [--ready host|slot]
//        [--sizes 1048576,10485760] [--pieces 4] [--blocks 4] [--iters 30] [--cpu 0] [--reverse]
//        twoshot_push --plan --shares 64,64,0      (byte counts only, touches no device)
// --shares: each card's part of the sum in 128ths, one value a card. Take them from the engine log of the layout.
// --push: the HIP ordinal whose reads slow the others, found by measurement (host_attributes, run_matrix.py).
//
// Arms: pull at --shares, push into card --push at --shares, pull at each --alt.
// CPU writes into the slot are flushed as core/device/aql.cpp does it (store fence, the HDP register, a read back), and
// only then is the ready word written, in host memory. A ready word in the slot (--ready slot) is kept as a check: on
// 29 December 2026 the CPU wrote it and the waiting kernel never saw it. A stale read of data shows as a wrong word.
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <immintrin.h>
#include <linux/dma-buf.h>
#include <pthread.h>
#include <sched.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <time.h>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "FAIL %s: %s\n", #x, hipGetErrorString(e_)); exit(2); } } while (0)
#define HK(x) do { hsa_status_t s_ = (x); if (s_ != HSA_STATUS_SUCCESS) { fprintf(stderr, "FAIL %s: hsa %d\n", #x, (int)s_); exit(2); } } while (0)

static constexpr int MAXD = 3;
static constexpr int THREADS = 256, MAXB = 16, MAXP = 16;
static constexpr int ITEMS = MAXB * MAXD;              // flag words a card: [block][source]
static constexpr double KERNEL_WAIT_MS = 100.0;        // every GPU wait ends after this
static constexpr double PUSHER_WAIT_US = 1.0e6;

// The message in 16-byte words, split into one shard a card by the shares. Block b owns words [w0, w0 + w) of the
// shard space in every shard (clamped to the shard), and piece j of that run is pw words of it, as upstream does it.
struct Geometry {
  uint32_t off[MAXD + 1];
  uint32_t w, pw;
  int world, blocks, pieces;
};
static Geometry geometry(uint32_t words, const std::vector<uint32_t>& share, int blocks, int pieces) {
  Geometry g{};
  g.world = (int)share.size(); g.blocks = blocks; g.pieces = pieces;
  uint32_t before = 0, longest = 0;
  for (int o = 0; o < g.world; ++o) {
    g.off[o] = (uint32_t)((uint64_t)words * before / 128);
    before += share[o];
    g.off[o + 1] = (uint32_t)((uint64_t)words * before / 128);
    longest = std::max(longest, g.off[o + 1] - g.off[o]);
  }
  g.w = (longest + blocks - 1) / blocks;
  g.pw = (g.w + pieces - 1) / pieces;
  return g;
}
struct Range { uint32_t lo, hi; };   // words within a shard
__host__ __device__ inline Range piece_of(const Geometry& g, int b, int j, int o) {
  const uint32_t len = g.off[o + 1] - g.off[o], w0 = (uint32_t)b * g.w;
  const uint32_t w1 = w0 + g.w < len ? w0 + g.w : len;
  const uint32_t lo = w0 + (uint32_t)j * g.pw;
  const uint32_t hi = lo + g.pw < w1 ? lo + g.pw : w1;
  return {lo < hi ? lo : 0, lo < hi ? hi : 0};
}

// Card r's partial: BF16 in [1, 1.5), new in every generation.
__host__ __device__ inline uint16_t partial_value(uint32_t i, int r, uint32_t gen) {
  uint32_t x = (i + 0x1000193u * (uint32_t)r) ^ (gen * 0x9e3779b9u);
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15;
  return (uint16_t)(0x3f80u + (x & 63u));
}
__device__ inline float bf16_to_f32(uint16_t v) { return __uint_as_float((uint32_t)v << 16); }
__device__ inline uint16_t f32_to_bf16(float f) {
  const uint32_t x = __float_as_uint(f);
  return (uint16_t)((x + 0x7fffu + ((x >> 16) & 1u)) >> 16);
}

struct Job {
  Geometry g;
  uint32_t base;                           // this iteration's flag values are base + 1 .. base + pieces + 1
  int rank;
  unsigned long long wait_ticks;
  const uint4* partial;                    // this card's partial, card memory
  uint4* result;                           // card memory
  uint4* my_red;                           // host: this card's reduced shard, written once
  uint4* peer_part[MAXD];                  // host: the region of owner o that this card writes its part into
  const uint4* src_part[MAXD];             // where this card reads what source r wrote for it: its host buffer or the slot
  const uint4* src_red[MAXD];              // where owner o's reduced shard is read from
  unsigned* peer_flags[MAXD];              // host: owner o's flag words
  const unsigned* wait;                    // this card's flag words (host), or its ready words in the slot
  volatile unsigned* abort_flag;           // host
};

// One thread a peer polls, as production does. The abort word is host memory: read it only now and then.
__device__ inline void wait_word(const unsigned* word, unsigned value, const Job& j) {
  const unsigned long long t0 = wall_clock64();
  unsigned round = 0;
  while ((int)(__hip_atomic_load(word, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - value) < 0) {
    __builtin_amdgcn_s_sleep(2);
    if (wall_clock64() - t0 > j.wait_ticks || ((++round & 63u) == 0 && *j.abort_flag)) { *j.abort_flag = 1u; return; }
  }
}

// Publish this block's step to every peer, then wait for every peer's. `stop` is shared memory: thread 0 decides for
// the block, so every thread leaves or stays together.
__device__ inline bool handshake(const Job& j, int b, unsigned step, unsigned* stop) {
  const unsigned value = j.base + step;
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0)
    for (int o = 0; o < j.g.world; ++o)
      if (o != j.rank) __hip_atomic_store(j.peer_flags[o] + b * MAXD + j.rank, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  if ((int)threadIdx.x < j.g.world) {
    const int r = (int)threadIdx.x;
    if (r != j.rank) wait_word(j.wait + b * MAXD + r, value, j);
  }
  __syncthreads();
  if (threadIdx.x == 0) *stop = *j.abort_flag;
  __syncthreads();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  return !*stop;
}

// Phase 1: piece p of this card's part of every peer's shard, into that owner's region.
__device__ inline void send(const Job& j, int b, int p) {
  for (int o = 0; o < j.g.world; ++o) {
    if (o == j.rank) continue;
    const Range x = piece_of(j.g, b, p, o);
    for (uint32_t k = x.lo + threadIdx.x; k < x.hi; k += blockDim.x) j.peer_part[o][j.g.off[o] + k] = j.partial[j.g.off[o] + k];
  }
}

// Phase 2 in: piece p of every peer's reduced shard.
__device__ inline void assemble(const Job& j, int b, int p) {
  for (int o = 0; o < j.g.world; ++o) {
    if (o == j.rank) continue;
    const Range x = piece_of(j.g, b, p, o);
    for (uint32_t k = x.lo + threadIdx.x; k < x.hi; k += blockDim.x) j.result[j.g.off[o] + k] = j.src_red[o][j.g.off[o] + k];
  }
}

// send(ps) and assemble(pa) as one loop, one word in and one word out a pass, so both link directions carry bytes.
__device__ inline void send_assemble(const Job& j, int b, int ps, int pa) {
  for (int o = 0; o < j.g.world; ++o) {
    if (o == j.rank) continue;
    const Range s = piece_of(j.g, b, ps, o), a = piece_of(j.g, b, pa, o);
    const uint32_t off = j.g.off[o];
    uint32_t ks = s.lo + threadIdx.x, ka = a.lo + threadIdx.x;
    for (; ks < s.hi && ka < a.hi; ks += blockDim.x, ka += blockDim.x) {
      const uint4 in = j.src_red[o][off + ka];
      j.peer_part[o][off + ks] = j.partial[off + ks];
      j.result[off + ka] = in;
    }
    for (; ks < s.hi; ks += blockDim.x) j.peer_part[o][off + ks] = j.partial[off + ks];
    for (; ka < a.hi; ka += blockDim.x) j.result[off + ka] = j.src_red[o][off + ka];
  }
}

// This card's shard: fp32 from 0.0f in ascending rank, the reduced word stored to the result and once to the host.
__device__ inline void reduce(const Job& j, int b, int p) {
  const Range x = piece_of(j.g, b, p, j.rank);
  const uint32_t off = j.g.off[j.rank];
  for (uint32_t k = x.lo + threadIdx.x; k < x.hi; k += blockDim.x) {
    float sum[8] = {};
    for (int r = 0; r < j.g.world; ++r) {
      const uint4 v = r == j.rank ? j.partial[off + k] : j.src_part[r][off + k];
      const uint16_t* q = reinterpret_cast<const uint16_t*>(&v);
      #pragma unroll
      for (int e = 0; e < 8; ++e) sum[e] += bf16_to_f32(q[e]);
    }
    uint4 out;
    uint16_t* h = reinterpret_cast<uint16_t*>(&out);
    #pragma unroll
    for (int e = 0; e < 8; ++e) h[e] = f32_to_bf16(sum[e]);
    j.result[off + k] = out;
    j.my_red[off + k] = out;
  }
}

// Step s publishes "phase 1 of piece s-1 is out and piece s-2 of my shard is reduced".
__global__ void two_shot(Job j) {
  __shared__ unsigned stop;
  const int b = blockIdx.x, pieces = j.g.pieces;
  send(j, b, 0);
  if (!handshake(j, b, 1u, &stop)) return;
  for (int p = 0; p < pieces; ++p) {
    if (p > 0 && p + 1 < pieces) {
      send_assemble(j, b, p + 1, p - 1);
      reduce(j, b, p);
    } else {
      if (p + 1 < pieces) send(j, b, p + 1);
      reduce(j, b, p);
      if (p > 0) assemble(j, b, p - 1);
    }
    if (!handshake(j, b, 2u + (unsigned)p, &stop)) return;
  }
  assemble(j, b, pieces - 1);
}

__global__ void fill_partial(uint16_t* out, uint32_t n, int r, uint32_t gen) {
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) out[i] = partial_value(i, r, gen);
}
// The expected word: fp32 sum of every card's value in ascending rank, over the whole message.
__global__ void verify_result(const uint16_t* got, uint32_t n, uint32_t gen, int world, unsigned* bad) {
  unsigned wrong = 0;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    float sum = 0.0f;
    for (int r = 0; r < world; ++r) sum += bf16_to_f32(partial_value(i, r, gen));
    wrong += got[i] != f32_to_bf16(sum);
  }
  if (wrong) atomicAdd(bad, wrong);
}

struct Inventory { std::vector<hsa_agent_t> cpus, gpus; };
static hsa_status_t collect(hsa_agent_t a, void* c) {
  hsa_device_type_t k{}; hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &k);
  auto& v = *(Inventory*)c;
  if (k == HSA_DEVICE_TYPE_CPU) v.cpus.push_back(a);
  if (k == HSA_DEVICE_TYPE_GPU) v.gpus.push_back(a);
  return HSA_STATUS_SUCCESS;
}
struct PoolChoice { Inventory* inv; bool found = false; hsa_amd_memory_pool_t pool{}; size_t granule = 0; };
static hsa_status_t pick_pool(hsa_amd_memory_pool_t p, void* raw) {
  auto& c = *(PoolChoice*)raw;
  if (c.found) return HSA_STATUS_SUCCESS;
  hsa_amd_segment_t seg{}; hsa_amd_memory_pool_location_t loc{}; bool alloc = false;
  hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
  if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
  hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_LOCATION, &loc);
  hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc);
  if (loc != HSA_AMD_MEMORY_POOL_LOCATION_GPU || !alloc) return HSA_STATUS_SUCCESS;
  for (auto cpu : c.inv->cpus) {
    hsa_amd_memory_pool_access_t acc{};
    hsa_amd_agent_memory_pool_get_info(cpu, p, HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS, &acc);
    if (acc == HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED) continue;
    hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_GRANULE, &c.granule);
    c.pool = p; c.found = true; break;
  }
  return HSA_STATUS_SUCCESS;
}

// The slot of the pushed card: peers' phase 1 data, peers' phase 2 data, then the ready words.
struct Slot {
  int fd = -1; size_t alloc = 0, data = 0;
  uint8_t* gpu = nullptr; uint8_t* cpu = nullptr;
  size_t part(int r) const { return data * (size_t)r; }           // what source r wrote for the pushed card
  size_t red(int o) const { return data * (size_t)(MAXD + o); }   // owner o's reduced shard
  size_t ready() const { return data * (size_t)(2 * MAXD); }
  size_t bytes() const { return ready() + ITEMS * sizeof(unsigned); }
};

struct Card {
  uint16_t *partial = nullptr, *result = nullptr;
  uint8_t *host_part = nullptr;            // MAXD regions of one message: what each source wrote for this card
  uint8_t *host_red = nullptr;
  unsigned *flags = nullptr, *host_ready = nullptr;
  unsigned* bad = nullptr;
  hipStream_t s{};
};

static double now_us() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }
static void pin(int cpu) { cpu_set_t m; CPU_ZERO(&m); CPU_SET(cpu, &m); pthread_setaffinity_np(pthread_self(), sizeof(m), &m); }
static void dmabuf_sync(int fd, uint64_t flags) {
  dma_buf_sync s{}; s.flags = flags; int rc;
  do { rc = ioctl(fd, DMA_BUF_IOCTL_SYNC, &s); } while (rc < 0 && (errno == EAGAIN || errno == EINTR));
  if (rc < 0) { fprintf(stderr, "FAIL DMA_BUF_IOCTL_SYNC errno %d\n", errno); exit(2); }
}
// 16-byte aligned, n a multiple of 16.
static void push_nt(uint8_t* dst, const uint8_t* src, size_t n) {
  size_t i = 0;
  if (((uintptr_t)dst & 31) && n) { _mm_stream_si128((__m128i*)dst, _mm_load_si128((const __m128i*)src)); i = 16; }
  for (; i + 32 <= n; i += 32) _mm256_stream_si256((__m256i*)(dst + i), _mm256_loadu_si256((const __m256i*)(src + i)));
  if (i < n) _mm_stream_si128((__m128i*)(dst + i), _mm_load_si128((const __m128i*)(src + i)));
}
// As core/device/aql.cpp host_writes_out: the flush is a posted write, and reading the register back waits for it.
static void host_writes_out(volatile uint32_t* hdp) { _mm_sfence(); *hdp = 1u; (void)*hdp; }

struct Arm { std::string name; std::vector<uint32_t> share; bool push; };

struct Bytes { uint64_t send1, recv1, send2, recv2; };
static Bytes bytes_of(const Geometry& g, int r) {
  Bytes t{};
  for (int o = 0; o < g.world; ++o) {
    const uint64_t len = 16ull * (g.off[o + 1] - g.off[o]);
    if (o == r) { t.recv1 += len * (g.world - 1); t.send2 += len; }
    else { t.send1 += len; t.recv2 += len; }
  }
  return t;
}

// The pushed card's CPU thread. A source's flag at step s says: its phase 1 piece s-1 and its shard's piece s-2 are in
// host memory. Every step that is ready is copied, the flush is done once, then the ready words are written and flushed.
static void pusher(int cpu, int d, std::vector<Card>& cards, Slot& slot, const Geometry& g, uint32_t base, unsigned* ready,
                   volatile uint32_t* hdp, volatile unsigned* abort_flag, std::atomic<int>& arrived, std::atomic<int>& go) {
  pin(cpu);
  unsigned next[MAXB][MAXD]{};
  int left = 0;
  for (int b = 0; b < g.blocks; ++b) for (int r = 0; r < g.world; ++r) if (r != d) { next[b][r] = 1; left += g.pieces + 1; }
  dmabuf_sync(slot.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
  arrived.fetch_add(1);
  while (!go.load(std::memory_order_acquire)) {}
  double last = now_us();
  struct Done { int b, r; unsigned value; };
  std::vector<Done> done;
  while (left && !*abort_flag) {
    done.clear();
    for (int b = 0; b < g.blocks; ++b) for (int r = 0; r < g.world; ++r) {
      const int s = (int)next[b][r];
      if (r == d || s > g.pieces + 1) continue;
      const unsigned seen = __atomic_load_n(cards[d].flags + b * MAXD + r, __ATOMIC_ACQUIRE);
      if ((int)(seen - (base + s)) < 0) continue;
      if (s <= g.pieces) {
        const Range x = piece_of(g, b, s - 1, d);
        const size_t at = slot.part(r) + 16ull * (g.off[d] + x.lo);
        if (x.hi > x.lo) push_nt(slot.cpu + at, cards[d].host_part + at, 16ull * (x.hi - x.lo));   // slot.part(r) is also the region's offset
      }
      if (s >= 2) {
        const Range x = piece_of(g, b, s - 2, r);
        const size_t at = 16ull * (g.off[r] + x.lo);
        if (x.hi > x.lo) push_nt(slot.cpu + slot.red(r) + at, cards[r].host_red + at, 16ull * (x.hi - x.lo));
      }
      done.push_back({b, r, base + s});
      next[b][r] = s + 1;
    }
    if (done.empty()) { if (now_us() - last > PUSHER_WAIT_US) *abort_flag = 1u; continue; }
    host_writes_out(hdp);
    for (const Done& x : done) __atomic_store_n(ready + x.b * MAXD + x.r, x.value, __ATOMIC_RELEASE);
    host_writes_out(hdp);
    left -= (int)done.size();
    last = now_us();
  }
  dmabuf_sync(slot.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
}

int main(int argc, char** argv) {
  std::vector<size_t> sizes{1048576, 10485760};
  std::vector<uint32_t> shares;
  std::vector<std::vector<uint32_t>> alts;
  int iters = 30, pieces = 4, blocks = 4, push_card = 0, cpu = 0; bool reverse = false, plan = false, ready_in_slot = false;
  auto list = [](const std::string& s) { std::vector<long long> v; size_t p = 0; while (p < s.size()) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); v.push_back(atoll(s.substr(p, q - p).c_str())); p = q + 1; } return v; };
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); } return std::string(argv[++i]); };
    auto u32s = [&]() { std::vector<uint32_t> v; for (auto x : list(next())) v.push_back((uint32_t)x); return v; };
    if (a == "--shares") shares = u32s();
    else if (a == "--alt") alts.push_back(u32s());
    else if (a == "--sizes") { sizes.clear(); for (auto x : list(next())) sizes.push_back((size_t)x); }
    else if (a == "--pieces") pieces = atoi(next().c_str());
    else if (a == "--blocks") blocks = atoi(next().c_str());
    else if (a == "--iters") iters = atoi(next().c_str());
    else if (a == "--push") push_card = atoi(next().c_str());
    else if (a == "--cpu") cpu = atoi(next().c_str());
    else if (a == "--ready") { const std::string v = next(); if (v != "slot" && v != "host") { fprintf(stderr, "--ready is slot or host\n"); return 1; } ready_in_slot = v == "slot"; }
    else if (a == "--reverse") reverse = true;
    else if (a == "--plan") plan = true;
    else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
  }
  const int world = (int)shares.size();
  auto good = [&](const std::vector<uint32_t>& s) { uint32_t t = 0; for (auto x : s) t += x; return (int)s.size() == world && t == 128; };
  if (world < 2 || world > MAXD || !good(shares) || !std::all_of(alts.begin(), alts.end(), good)) {
    fprintf(stderr, "--shares (and each --alt) needs 2..%d values that sum to 128\n", MAXD); return 1; }
  if (blocks < 1 || blocks > MAXB || pieces < 1 || pieces > MAXP || iters < 2 || push_card < 0 || push_card >= world) { fprintf(stderr, "bad --blocks, --pieces, --iters or --push\n"); return 1; }
  for (auto s : sizes) if (s % 128 || s < 65536 || s > (32u << 20)) { fprintf(stderr, "size must be a multiple of 128 in 64 KiB..32 MiB\n"); return 1; }

  std::vector<Arm> arms{{"pull", shares, false}, {"push", shares, true}};
  for (auto& a : alts) { std::string name = "pull"; for (auto x : a) name += "_" + std::to_string(x); arms.push_back({name, a, false}); }
  if (reverse) std::reverse(arms.begin(), arms.end());

  for (auto s : sizes) for (auto& a : arms) for (int r = 0; r < world; ++r) {
    const Bytes t = bytes_of(geometry((uint32_t)(s / 16), a.share, blocks, pieces), r);
    printf("{\"plan\":\"%s\",\"bytes\":%zu,\"card\":%d,\"send1\":%llu,\"recv1\":%llu,\"send2\":%llu,\"recv2\":%llu}\n", a.name.c_str(), s, r,
           (unsigned long long)t.send1, (unsigned long long)t.recv1, (unsigned long long)t.send2, (unsigned long long)t.recv2);
  }
  if (plan) return 0;

  int nd = 0; CK(hipGetDeviceCount(&nd));
  if (nd != world) { fprintf(stderr, "%d visible cards but %d shares\n", nd, world); return 1; }
  HK(hsa_init());
  Inventory inv; HK(hsa_iterate_agents(collect, &inv));
  const size_t maxs = *std::max_element(sizes.begin(), sizes.end());
  std::vector<Card> cards(nd);
  const unsigned host_flags = hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable;
  volatile unsigned* abort_flag = nullptr; CK(hipHostMalloc((void**)&abort_flag, sizeof(unsigned), host_flags));
  std::vector<unsigned long long> wait_ticks(nd);
  for (int d = 0; d < nd; ++d) {
    Card& c = cards[d]; CK(hipSetDevice(d));
    int khz = 0; CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, d));
    wait_ticks[d] = (unsigned long long)(KERNEL_WAIT_MS * khz);
    CK(hipMalloc(&c.partial, maxs)); CK(hipMalloc(&c.result, maxs)); CK(hipMalloc(&c.bad, sizeof(unsigned)));
    CK(hipHostMalloc((void**)&c.host_part, MAXD * maxs, host_flags)); CK(hipHostMalloc((void**)&c.host_red, maxs, host_flags));
    CK(hipHostMalloc((void**)&c.flags, ITEMS * sizeof(unsigned), host_flags));
    CK(hipHostMalloc((void**)&c.host_ready, ITEMS * sizeof(unsigned), host_flags));
    CK(hipStreamCreateWithFlags(&c.s, hipStreamNonBlocking));
    memset(c.flags, 0, ITEMS * sizeof(unsigned)); memset(c.host_ready, 0, ITEMS * sizeof(unsigned));
  }

  // The slot and the flush register of the pushed card.
  Slot slot; slot.data = maxs; volatile uint32_t* hdp = nullptr;
  {
    CK(hipSetDevice(push_card));
    char pci[32]{}; CK(hipDeviceGetPCIBusId(pci, sizeof(pci), push_card));
    unsigned dom, bus, dv, fn; sscanf(pci, "%x:%x:%x.%x", &dom, &bus, &dv, &fn);
    const uint32_t want = (bus << 8) | (dv << 3) | fn; hsa_agent_t gpu{}; int match = 0;
    for (auto g : inv.gpus) { uint32_t b = 0, dm = 0;
      hsa_agent_get_info(g, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_BDFID, &b); hsa_agent_get_info(g, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_DOMAIN, &dm);
      if (b == want && dm == dom) { gpu = g; ++match; } }
    if (match != 1) { fprintf(stderr, "FAIL HSA agent of card %d\n", push_card); return 2; }
    hsa_amd_hdp_flush_t f{};
    HK(hsa_agent_get_info(gpu, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_HDP_FLUSH, &f));
    hdp = f.HDP_MEM_FLUSH_CNTL;
    if (!hdp) { fprintf(stderr, "FAIL card %d gives no HDP flush register: it would use pull\n", push_card); return 2; }
    PoolChoice pc{&inv}; HK(hsa_amd_agent_iterate_memory_pools(gpu, pick_pool, &pc));
    if (!pc.found) { fprintf(stderr, "FAIL no CPU-accessible pool on card %d\n", push_card); return 2; }
    slot.alloc = (slot.bytes() + pc.granule - 1) / pc.granule * pc.granule;
    hsa_amd_vmem_alloc_handle_t h{};
    HK(hsa_amd_vmem_handle_create(pc.pool, slot.alloc, MEMORY_TYPE_PINNED, 0, &h));
    HK(hsa_amd_vmem_export_shareable_handle(&slot.fd, h, 0));
    void* va = nullptr;
    HK(hsa_amd_vmem_address_reserve(&va, slot.alloc, 0, 0));
    HK(hsa_amd_vmem_map(va, slot.alloc, 0, h, 0));
    hsa_amd_memory_access_desc_t g{HSA_ACCESS_PERMISSION_RW, gpu}; HK(hsa_amd_vmem_set_access(va, slot.alloc, &g, 1));
    void* m = mmap(nullptr, slot.alloc, PROT_READ | PROT_WRITE, MAP_SHARED, slot.fd, 0);
    if (m == MAP_FAILED) { fprintf(stderr, "FAIL mmap DMA-BUF errno %d\n", errno); return 2; }
    slot.gpu = (uint8_t*)va; slot.cpu = (uint8_t*)m;
    dmabuf_sync(slot.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
    memset(slot.cpu + slot.ready(), 0, ITEMS * sizeof(unsigned));
    host_writes_out(hdp);
    dmabuf_sync(slot.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
  }

  // Card names, for the rows.
  std::string names;
  for (int d = 0; d < nd; ++d) {
    hipDeviceProp_t prop{}; CK(hipGetDeviceProperties(&prop, d));
    char pci[32]{}; CK(hipDeviceGetPCIBusId(pci, sizeof(pci), d));
    names += std::string(d ? ";" : "") + prop.name + " " + pci;
  }

  uint32_t gen = 0, base = 0;
  for (size_t S : sizes) {
    const uint32_t n = (uint32_t)(S / 2);
    for (int it = 0; it < iters; ++it) {
      std::vector<Arm> order = arms; std::rotate(order.begin(), order.begin() + (it % order.size()), order.end());
      for (const Arm& arm : order) {
        ++gen;
        base += MAXP + 2;
        *abort_flag = 0;
        const Geometry g = geometry((uint32_t)(S / 16), arm.share, blocks, pieces);
        for (int d = 0; d < nd; ++d) {
          Card& c = cards[d]; CK(hipSetDevice(d));
          fill_partial<<<256, 256, 0, c.s>>>(c.partial, n, d, gen);
          CK(hipMemsetAsync(c.result, 0, S, c.s)); CK(hipMemsetAsync(c.bad, 0, sizeof(unsigned), c.s));
          CK(hipStreamSynchronize(c.s));
        }
        std::vector<Job> jobs(nd);
        for (int d = 0; d < nd; ++d) {
          Job& j = jobs[d]; Card& c = cards[d]; j = Job{};
          j.g = g; j.base = base; j.rank = d; j.wait_ticks = wait_ticks[d]; j.abort_flag = abort_flag;
          j.partial = reinterpret_cast<const uint4*>(c.partial); j.result = reinterpret_cast<uint4*>(c.result);
          j.my_red = reinterpret_cast<uint4*>(c.host_red);
          const bool pushed = arm.push && d == push_card;
          j.wait = !pushed ? c.flags : ready_in_slot ? reinterpret_cast<unsigned*>(slot.gpu + slot.ready()) : c.host_ready;
          for (int o = 0; o < nd; ++o) {
            if (o == d) continue;
            j.peer_part[o] = reinterpret_cast<uint4*>(cards[o].host_part + slot.part(d));
            j.peer_flags[o] = cards[o].flags;
            j.src_part[o] = reinterpret_cast<const uint4*>(pushed ? slot.gpu + slot.part(o) : c.host_part + slot.part(o));
            j.src_red[o] = reinterpret_cast<const uint4*>(pushed ? slot.gpu + slot.red(o) : cards[o].host_red);
          }
        }
        std::atomic<int> arrived{0}, go{0};
        std::vector<double> t0(nd), t1(nd);
        std::vector<std::thread> th;
        for (int d = 0; d < nd; ++d) th.emplace_back([&, d] {
          pin(cpu + 2 * (d + 1)); CK(hipSetDevice(d));
          arrived.fetch_add(1);
          while (!go.load(std::memory_order_acquire)) {}
          t0[d] = now_us();
          two_shot<<<blocks, THREADS, 0, cards[d].s>>>(jobs[d]);
          CK(hipStreamSynchronize(cards[d].s));
          t1[d] = now_us();
        });
        std::thread push;
        if (arm.push) {
          unsigned* ready = ready_in_slot ? reinterpret_cast<unsigned*>(slot.cpu + slot.ready()) : cards[push_card].host_ready;
          push = std::thread(pusher, cpu, push_card, std::ref(cards), std::ref(slot), std::cref(g), base, ready, hdp,
                             abort_flag, std::ref(arrived), std::ref(go));
        }
        while (arrived.load() < nd + (arm.push ? 1 : 0)) {}
        go.store(1, std::memory_order_release);
        for (auto& t : th) t.join();
        if (push.joinable()) push.join();
        if (*abort_flag) {
          fprintf(stderr, "FAIL arm %s size %zu iter %d: a wait ran out of time\n", arm.name.c_str(), S, it);
          // Who waited for what: the steps each source published to the pushed card, and the ready words as the CPU
          // reads them. A ready word that is there and was not seen by the kernel is a visibility failure.
          if (arm.push) {
            const unsigned* ready = ready_in_slot ? reinterpret_cast<const unsigned*>(slot.cpu + slot.ready()) : cards[push_card].host_ready;
            for (int b = 0; b < blocks; ++b) for (int r = 0; r < nd; ++r) {
              if (r == push_card) continue;
              const unsigned f = cards[push_card].flags[b * MAXD + r], y = ready[b * MAXD + r];
              fprintf(stderr, "  block %d source %d: published step %d, ready step %d of %d\n", b, r,
                      f > base ? (int)(f - base) : 0, y > base ? (int)(y - base) : 0, pieces + 1);
            }
          }
          return 3;
        }
        unsigned total = 0;
        std::string per;
        for (int d = 0; d < nd; ++d) {
          Card& c = cards[d]; CK(hipSetDevice(d));
          unsigned bad = 0;
          verify_result<<<256, 256, 0, c.s>>>(c.result, n, gen, world, c.bad);
          CK(hipMemcpyAsync(&bad, c.bad, sizeof(unsigned), hipMemcpyDeviceToHost, c.s)); CK(hipStreamSynchronize(c.s));
          total += bad;
          char buf[96]; snprintf(buf, sizeof buf, "%s{\"card\":%d,\"us\":%.2f,\"bad\":%u}", d ? "," : "", d, t1[d] - t0[d], bad);
          per += buf;
        }
        const double mk = *std::max_element(t1.begin(), t1.end()) - *std::min_element(t0.begin(), t0.end());
        std::string share_text;
        for (size_t o = 0; o < arm.share.size(); ++o) share_text += (o ? "," : "") + std::to_string(arm.share[o]);
        printf("{\"arm\":\"%s\",\"bytes\":%zu,\"iter\":%d,\"shares\":\"%s\",\"pieces\":%d,\"blocks\":%d,\"ready\":\"%s\",\"push_card\":%d,"
               "\"cards_named\":\"%s\",\"makespan_us\":%.2f,\"bad\":%u,\"cards\":[%s]}\n",
               arm.name.c_str(), S, it, share_text.c_str(), pieces, blocks, ready_in_slot ? "slot" : "host", push_card,
               names.c_str(), mk, total, per.c_str());
        fflush(stdout);
        if (total) { fprintf(stderr, "FAIL arm %s: %u wrong words\n", arm.name.c_str(), total); return 3; }
      }
    }
  }
  printf("{\"complete\":true}\n");
  return 0;
}
