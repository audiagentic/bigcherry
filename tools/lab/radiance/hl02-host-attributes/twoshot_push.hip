// HL02 T1: the exact two-shot's byte pattern, GPU pull from host memory against a CPU push into one card.
// One kernel a card sums BF16 partials of all cards in two phases, in blocks and pieces, with the real dependencies:
// a phase 2 piece is published only after its phase 1 piece has been received and summed. Every result word is
// verified on the card with data that changes every iteration. Lab only; needs a lease on every visible card.
//
// Build: hipcc -O2 -mavx2 --offload-arch=gfx1100 --offload-arch=gfx1201 twoshot_push.hip -o twoshot_push -lpthread -lhsa-runtime64
// Usage: twoshot_push --shares 64,64,0 [--alt 32,96,0 --alt 0,128,0] [--push 0] [--ready slot|host]
//        [--sizes 1048576,10485760] [--pieces 4] [--iters 30] [--cpu 0] [--reverse]
//        twoshot_push --plan --shares 64,64,0      (byte counts only, touches no device)
// --shares: each card's part of the sum in 128ths, one value a card. Take them from the engine log of the layout.
// --push: the HIP ordinal whose reads slow the others, found by measurement (host_attributes, run_matrix.py).
//
// Arms: pull at --shares, push into card --push at --shares, pull at each --alt.
// Not proven by this file: that CPU writes are visible in time. They are flushed as core/device/aql.cpp does it (store
// fence, then the HDP register). A stale read shows as a wrong word or a timeout, and the run stops.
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
static constexpr int BLOCKS = 8, THREADS = 256, MAXP = 16;
static constexpr uint32_t ALIGN = 64;                  // elements (128 bytes): every range boundary
static constexpr int ITEMS = BLOCKS * MAXP;            // flag words a card and phase
static constexpr double KERNEL_WAIT_MS = 100.0;        // every GPU wait ends after this
static constexpr double PUSHER_WAIT_US = 1.0e6;

struct Range { uint32_t lo, hi; };

// Block b, piece p of a message of n elements, and card o's part of it by the shares.
__host__ __device__ inline Range piece_range(uint32_t n, int pieces, int b, int p) {
  const uint32_t units = n / ALIGN, k = (uint32_t)(b * pieces + p), total = (uint32_t)(BLOCKS * pieces);
  return {(uint32_t)((uint64_t)units * k / total) * ALIGN, (uint32_t)((uint64_t)units * (k + 1) / total) * ALIGN};
}
__host__ __device__ inline Range owner_range(Range piece, const uint32_t* share, int o) {
  const uint32_t units = (piece.hi - piece.lo) / ALIGN;
  uint32_t before = 0;
  for (int i = 0; i < o; ++i) before += share[i];
  return {piece.lo + units * before / 128 * ALIGN, piece.lo + units * (before + share[o]) / 128 * ALIGN};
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
  uint32_t n, gen, share[MAXD];
  int world, rank, pieces;
  unsigned long long wait_ticks;
  const uint16_t* partial;                 // this card's partial, card memory
  uint16_t* result;                        // card memory
  uint16_t* my_part;                       // host: phase 1, what the others reduce
  uint16_t* my_red;                        // host: phase 2, this card's reduced ranges
  const uint16_t* src_part[MAXD];          // where phase 1 is read from: a peer's host buffer or the slot
  const uint16_t* src_red[MAXD];
  unsigned* my_flag1; unsigned* my_flag2;  // host, ITEMS words each
  const unsigned* wait1[MAXD];             // the peers' flags, or this card's ready words when it is pushed to
  const unsigned* wait2[MAXD];
  volatile unsigned* abort_flag;           // host
};

__device__ inline bool wait_word(const unsigned* word, const Job& j) {
  const unsigned long long t0 = wall_clock64();
  while (__hip_atomic_load(word, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != j.gen) {
    __builtin_amdgcn_s_sleep(2);
    if (*j.abort_flag || wall_clock64() - t0 > j.wait_ticks) { *j.abort_flag = 1u; return false; }
  }
  return true;
}

__device__ inline void publish(unsigned* flag, const Job& j) {
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) __hip_atomic_store(flag, j.gen, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ inline void copy_range(uint16_t* dst, const uint16_t* src, Range r) {
  uint4* d = reinterpret_cast<uint4*>(dst + r.lo);
  const uint4* s = reinterpret_cast<const uint4*>(src + r.lo);
  for (uint32_t i = threadIdx.x; i < (r.hi - r.lo) / 8; i += blockDim.x) d[i] = s[i];
}

__device__ inline void send_phase1(const Job& j, int b, int p) {
  const Range piece = piece_range(j.n, j.pieces, b, p);
  for (int o = 0; o < j.world; ++o)
    if (o != j.rank) copy_range(j.my_part, j.partial, owner_range(piece, j.share, o));
  publish(&j.my_flag1[b * MAXP + p], j);
}

// Wait for every peer's word of this piece. All threads wait, so none reads before the word is seen.
// `stop` is shared memory: thread 0 decides for the block, so every thread leaves or stays together.
__device__ inline bool await(const unsigned* const* words, const Job& j, int b, int p, unsigned* stop) {
  for (int o = 0; o < j.world; ++o)
    if (o != j.rank) wait_word(&words[o][b * MAXP + p], j);
  __syncthreads();
  if (threadIdx.x == 0) *stop = *j.abort_flag;
  __syncthreads();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  return !*stop;
}

// Eight elements a load: single 16-bit loads from host memory would time the access pattern, not the link.
__device__ inline void reduce(const Job& j, int b, int p) {
  const Range r = owner_range(piece_range(j.n, j.pieces, b, p), j.share, j.rank);
  for (uint32_t i = r.lo / 8 + threadIdx.x; i < r.hi / 8; i += blockDim.x) {
    const uint4 own = reinterpret_cast<const uint4*>(j.partial)[i];
    float sum[8];
    const uint16_t* h = reinterpret_cast<const uint16_t*>(&own);
    #pragma unroll
    for (int e = 0; e < 8; ++e) sum[e] = bf16_to_f32(h[e]);
    for (int o = 0; o < j.world; ++o) {
      if (o == j.rank) continue;
      const uint4 peer = reinterpret_cast<const uint4*>(j.src_part[o])[i];
      const uint16_t* q = reinterpret_cast<const uint16_t*>(&peer);
      #pragma unroll
      for (int e = 0; e < 8; ++e) sum[e] += bf16_to_f32(q[e]);
    }
    uint4 out;
    uint16_t* v = reinterpret_cast<uint16_t*>(&out);
    #pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = f32_to_bf16(sum[e]);
    reinterpret_cast<uint4*>(j.result)[i] = out;
    reinterpret_cast<uint4*>(j.my_red)[i] = out;
  }
  publish(&j.my_flag2[b * MAXP + p], j);
}

__device__ inline void assemble(const Job& j, int b, int p) {
  const Range piece = piece_range(j.n, j.pieces, b, p);
  for (int o = 0; o < j.world; ++o)
    if (o != j.rank) copy_range(j.result, j.src_red[o], owner_range(piece, j.share, o));
  __syncthreads();
}

// Piece p + 1 is sent before piece p is summed, so both link directions carry bytes at once.
__global__ void two_shot(Job j) {
  __shared__ unsigned stop;
  const int b = blockIdx.x;
  send_phase1(j, b, 0);
  for (int p = 0; p < j.pieces; ++p) {
    if (p + 1 < j.pieces) send_phase1(j, b, p + 1);
    if (!await(j.wait1, j, b, p, &stop)) return;
    reduce(j, b, p);
    if (p > 0) {
      if (!await(j.wait2, j, b, p - 1, &stop)) return;
      assemble(j, b, p - 1);
    }
  }
  if (!await(j.wait2, j, b, j.pieces - 1, &stop)) return;
  assemble(j, b, j.pieces - 1);
}

__global__ void fill_partial(uint16_t* out, uint32_t n, int r, uint32_t gen) {
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) out[i] = partial_value(i, r, gen);
}
// The expected word: fp32 sum in the order the reducing card adds, own partial first.
__global__ void verify_result(const uint16_t* got, uint32_t n, uint32_t gen, int world, int pieces, const uint32_t share0,
                              const uint32_t share1, const uint32_t share2, unsigned* bad) {
  const uint32_t share[MAXD] = {share0, share1, share2};
  unsigned wrong = 0;
  for (int b = blockIdx.x; b < BLOCKS; b += gridDim.x)
    for (int p = 0; p < pieces; ++p)
      for (int o = 0; o < world; ++o) {
        const Range r = owner_range(piece_range(n, pieces, b, p), share, o);
        for (uint32_t i = r.lo + threadIdx.x; i < r.hi; i += blockDim.x) {
          float sum = bf16_to_f32(partial_value(i, o, gen));
          for (int q = 0; q < world; ++q)
            if (q != o) sum += bf16_to_f32(partial_value(i, q, gen));
          wrong += got[i] != f32_to_bf16(sum);
        }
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
  size_t part(int k) const { return data * (size_t)k; }
  size_t red(int k) const { return data * (size_t)(MAXD - 1 + k); }
  size_t ready(int phase, int peer) const { return data * (size_t)(2 * (MAXD - 1)) + (size_t)(phase * MAXD + peer) * ITEMS * sizeof(unsigned); }
  size_t bytes() const { return ready(2, 0); }
};

struct Card {
  uint16_t *partial = nullptr, *result = nullptr;
  uint16_t *host_part = nullptr, *host_red = nullptr;
  unsigned *flag1 = nullptr, *flag2 = nullptr, *host_ready = nullptr;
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
static void push_nt(uint8_t* dst, const uint8_t* src, size_t n) {   // 32-byte aligned, n a multiple of 128
  for (size_t i = 0; i < n; i += 128) {
    __m256i a = _mm256_load_si256((const __m256i*)(src + i)), b = _mm256_load_si256((const __m256i*)(src + i + 32));
    __m256i c = _mm256_load_si256((const __m256i*)(src + i + 64)), d = _mm256_load_si256((const __m256i*)(src + i + 96));
    _mm256_stream_si256((__m256i*)(dst + i), a); _mm256_stream_si256((__m256i*)(dst + i + 32), b);
    _mm256_stream_si256((__m256i*)(dst + i + 64), c); _mm256_stream_si256((__m256i*)(dst + i + 96), d);
  }
}
static void host_writes_out(volatile uint32_t* hdp) { _mm_sfence(); *hdp = 1u; _mm_sfence(); }
static bool complete_flag(const unsigned* f, uint32_t gen) { return __atomic_load_n(f, __ATOMIC_ACQUIRE) == gen; }

struct Arm { std::string name; std::vector<uint32_t> share; bool push; };

struct Bytes { uint64_t send1, recv1, send2, recv2; };
static Bytes bytes_of(uint32_t n, const std::vector<uint32_t>& share, int pieces, int r) {
  Bytes t{};
  uint32_t s[MAXD]{}; std::copy(share.begin(), share.end(), s);
  const int world = (int)share.size();
  for (int b = 0; b < BLOCKS; ++b) for (int p = 0; p < pieces; ++p) {
    const Range piece = piece_range(n, pieces, b, p);
    for (int o = 0; o < world; ++o) {
      const Range x = owner_range(piece, s, o);
      const uint64_t len = 2ull * (x.hi - x.lo);
      if (o == r) { t.recv1 += len * (world - 1); t.send2 += len; }
      else { t.send1 += len; t.recv2 += len; }
    }
  }
  return t;
}

// The pushed card's CPU thread: copies each peer's piece into the slot when the peer's flag is complete, then sets the
// ready word. It gives up after PUSHER_WAIT_US without progress.
static void pusher(int cpu, int d, const Arm& arm, std::vector<Card>& cards, Slot& slot, uint32_t n, int pieces, uint32_t gen,
                   unsigned* ready, volatile uint32_t* hdp, volatile unsigned* abort_flag, std::atomic<int>& go) {
  pin(cpu);
  uint32_t share[MAXD]{}; std::copy(arm.share.begin(), arm.share.end(), share);
  const int world = (int)arm.share.size();
  struct Item { int phase, peer, k, b, p; };
  std::vector<Item> todo;
  for (int p = 0; p < pieces; ++p) for (int b = 0; b < BLOCKS; ++b) for (int phase = 0; phase < 2; ++phase) {
    int k = 0;
    for (int o = 0; o < world; ++o) if (o != d) todo.push_back({phase, o, k++, b, p});
  }
  while (!go.load(std::memory_order_acquire)) {}
  dmabuf_sync(slot.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
  double last = now_us();
  while (!todo.empty() && !*abort_flag) {
    for (size_t i = 0; i < todo.size();) {
      const Item it = todo[i];
      const Card& src = cards[it.peer];
      const unsigned* flag = (it.phase ? src.flag2 : src.flag1) + it.b * MAXP + it.p;
      if (!complete_flag(flag, gen)) { ++i; continue; }
      // Phase 1: the peer's bytes that card d reduces. Phase 2: the peer's own reduced range.
      const Range x = owner_range(piece_range(n, pieces, it.b, it.p), share, it.phase ? it.peer : d);
      const size_t off = 2ull * x.lo, len = 2ull * (x.hi - x.lo);
      const size_t base = it.phase ? slot.red(it.k) : slot.part(it.k);
      push_nt(slot.cpu + base + off, (const uint8_t*)(it.phase ? src.host_red : src.host_part) + off, len);
      unsigned* word = ready + (it.phase * MAXD + it.peer) * ITEMS + it.b * MAXP + it.p;
      if ((uint8_t*)word >= slot.cpu && (uint8_t*)word < slot.cpu + slot.alloc) {
        host_writes_out(hdp);
        __atomic_store_n(word, gen, __ATOMIC_RELEASE);
        host_writes_out(hdp);
      } else {
        host_writes_out(hdp);
        __atomic_store_n(word, gen, __ATOMIC_RELEASE);
      }
      todo.erase(todo.begin() + i);
      last = now_us();
    }
    if (now_us() - last > PUSHER_WAIT_US) *abort_flag = 1u;
  }
  dmabuf_sync(slot.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
}

int main(int argc, char** argv) {
  std::vector<size_t> sizes{1048576, 10485760};
  std::vector<uint32_t> shares;
  std::vector<std::vector<uint32_t>> alts;
  int iters = 30, pieces = 4, push_card = 0, cpu = 0; bool reverse = false, plan = false, ready_in_slot = true;
  auto list = [](const std::string& s) { std::vector<long long> v; size_t p = 0; while (p < s.size()) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); v.push_back(atoll(s.substr(p, q - p).c_str())); p = q + 1; } return v; };
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); } return std::string(argv[++i]); };
    auto u32s = [&]() { std::vector<uint32_t> v; for (auto x : list(next())) v.push_back((uint32_t)x); return v; };
    if (a == "--shares") shares = u32s();
    else if (a == "--alt") alts.push_back(u32s());
    else if (a == "--sizes") { sizes.clear(); for (auto x : list(next())) sizes.push_back((size_t)x); }
    else if (a == "--pieces") pieces = atoi(next().c_str());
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
  if (pieces < 1 || pieces > MAXP || iters < 2 || push_card < 0 || push_card >= world) { fprintf(stderr, "bad --pieces, --iters or --push\n"); return 1; }
  for (auto s : sizes) if (s % 128 || s < 65536 || s > (32u << 20)) { fprintf(stderr, "size must be a multiple of 128 in 64 KiB..32 MiB\n"); return 1; }

  std::vector<Arm> arms{{"pull", shares, false}, {"push", shares, true}};
  for (auto& a : alts) { std::string name = "pull"; for (auto x : a) name += "_" + std::to_string(x); arms.push_back({name, a, false}); }
  if (reverse) std::reverse(arms.begin(), arms.end());

  for (auto s : sizes) for (auto& a : arms) for (int r = 0; r < world; ++r) {
    const Bytes t = bytes_of((uint32_t)(s / 2), a.share, pieces, r);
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
    CK(hipHostMalloc((void**)&c.host_part, maxs, host_flags)); CK(hipHostMalloc((void**)&c.host_red, maxs, host_flags));
    CK(hipHostMalloc((void**)&c.flag1, ITEMS * sizeof(unsigned), host_flags));
    CK(hipHostMalloc((void**)&c.flag2, ITEMS * sizeof(unsigned), host_flags));
    CK(hipHostMalloc((void**)&c.host_ready, 2 * MAXD * ITEMS * sizeof(unsigned), host_flags));
    CK(hipStreamCreateWithFlags(&c.s, hipStreamNonBlocking));
    memset(c.flag1, 0, ITEMS * sizeof(unsigned)); memset(c.flag2, 0, ITEMS * sizeof(unsigned));
    memset(c.host_ready, 0, 2 * MAXD * ITEMS * sizeof(unsigned));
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
    memset(slot.cpu + slot.ready(0, 0), 0, slot.bytes() - slot.ready(0, 0));
    host_writes_out(hdp);
    dmabuf_sync(slot.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
  }

  uint32_t gen = 0;
  for (size_t S : sizes) {
    const uint32_t n = (uint32_t)(S / 2);
    for (int it = 0; it < iters; ++it) {
      std::vector<Arm> order = arms; std::rotate(order.begin(), order.begin() + (it % order.size()), order.end());
      for (const Arm& arm : order) {
        ++gen;
        *abort_flag = 0;
        for (int d = 0; d < nd; ++d) {
          Card& c = cards[d]; CK(hipSetDevice(d));
          fill_partial<<<256, 256, 0, c.s>>>(c.partial, n, d, gen);
          CK(hipMemsetAsync(c.result, 0, S, c.s)); CK(hipMemsetAsync(c.bad, 0, sizeof(unsigned), c.s));
          CK(hipStreamSynchronize(c.s));
        }
        std::vector<Job> jobs(nd);
        for (int d = 0; d < nd; ++d) {
          Job& j = jobs[d]; Card& c = cards[d]; j = Job{};
          j.n = n; j.gen = gen; j.world = world; j.rank = d; j.pieces = pieces; j.wait_ticks = wait_ticks[d];
          for (int o = 0; o < world; ++o) j.share[o] = arm.share[o];
          j.partial = c.partial; j.result = c.result; j.my_part = c.host_part; j.my_red = c.host_red;
          j.my_flag1 = c.flag1; j.my_flag2 = c.flag2; j.abort_flag = abort_flag;
          const bool pushed = arm.push && d == push_card;
          int k = 0;
          for (int o = 0; o < world; ++o) {
            if (o == d) continue;
            if (pushed) {
              unsigned* base = ready_in_slot ? reinterpret_cast<unsigned*>(slot.gpu + slot.ready(0, 0)) : c.host_ready;
              j.src_part[o] = reinterpret_cast<uint16_t*>(slot.gpu + slot.part(k));
              j.src_red[o] = reinterpret_cast<uint16_t*>(slot.gpu + slot.red(k));
              j.wait1[o] = base + o * ITEMS;
              j.wait2[o] = base + (MAXD + o) * ITEMS;
              ++k;
            } else {
              j.src_part[o] = cards[o].host_part; j.src_red[o] = cards[o].host_red;
              j.wait1[o] = cards[o].flag1; j.wait2[o] = cards[o].flag2;
            }
          }
        }
        std::atomic<int> go{0};
        std::vector<double> t0(nd), t1(nd);
        std::vector<std::thread> th;
        for (int d = 0; d < nd; ++d) th.emplace_back([&, d] {
          pin(cpu + 2 * (d + 1)); CK(hipSetDevice(d));
          while (!go.load(std::memory_order_acquire)) {}
          t0[d] = now_us();
          two_shot<<<BLOCKS, THREADS, 0, cards[d].s>>>(jobs[d]);
          CK(hipStreamSynchronize(cards[d].s));
          t1[d] = now_us();
        });
        std::thread push;
        if (arm.push) {
          unsigned* ready = ready_in_slot ? reinterpret_cast<unsigned*>(slot.cpu + slot.ready(0, 0)) : cards[push_card].host_ready;
          push = std::thread(pusher, cpu, push_card, std::cref(arm), std::ref(cards), std::ref(slot), n, pieces, gen, ready, hdp,
                             abort_flag, std::ref(go));
        }
        go.store(1, std::memory_order_release);
        for (auto& t : th) t.join();
        if (push.joinable()) push.join();
        if (*abort_flag) {
          fprintf(stderr, "FAIL arm %s size %zu iter %d: a wait ran out of time\n", arm.name.c_str(), S, it);
          return 3;
        }
        unsigned total = 0;
        std::string per;
        for (int d = 0; d < nd; ++d) {
          Card& c = cards[d]; CK(hipSetDevice(d));
          unsigned bad = 0;
          verify_result<<<BLOCKS, THREADS, 0, c.s>>>(c.result, n, gen, world, pieces, jobs[d].share[0], jobs[d].share[1], jobs[d].share[2], c.bad);
          CK(hipMemcpyAsync(&bad, c.bad, sizeof(unsigned), hipMemcpyDeviceToHost, c.s)); CK(hipStreamSynchronize(c.s));
          total += bad;
          char buf[96]; snprintf(buf, sizeof buf, "%s{\"card\":%d,\"us\":%.2f,\"bad\":%u}", d ? "," : "", d, t1[d] - t0[d], bad);
          per += buf;
        }
        const double mk = *std::max_element(t1.begin(), t1.end()) - *std::min_element(t0.begin(), t0.end());
        printf("{\"arm\":\"%s\",\"bytes\":%zu,\"iter\":%d,\"makespan_us\":%.2f,\"bad\":%u,\"cards\":[%s]}\n", arm.name.c_str(), S, it, mk, total, per.c_str());
        fflush(stdout);
        if (total) { fprintf(stderr, "FAIL arm %s: %u wrong words\n", arm.name.c_str(), total); return 3; }
      }
    }
  }
  printf("{\"complete\":true}\n");
  return 0;
}
