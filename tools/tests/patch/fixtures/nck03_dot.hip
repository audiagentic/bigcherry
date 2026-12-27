// Append to the pinned MxMeta and device helpers. Run on one leased gfx1100.
// This exercises real positive and negative rows even if a graph benchmark
// happens to select only experts outside the local share.
#include "bc_nck_dot.h"
static_assert(nck_dot::down_form(170, 164, 512) == nck_dot::DownForm::scalar);
static_assert(nck_dot::down_form(180, 164, 512) == nck_dot::DownForm::sparse_pair);
static_assert(nck_dot::down_form(230, 164, 512) == nck_dot::DownForm::sparse_pair);
static_assert(nck_dot::down_form(240, 164, 512) == nck_dot::DownForm::pair);
static_assert(!nck_dot::use_wide(200, 5, 0));
static_assert(!nck_dot::use_wide(200, 5, 4));
static_assert(!nck_dot::use_wide(159, 5, 20));
static_assert(nck_dot::use_wide(160, 5, 20));
static_assert(nck_dot::use_wide(159, 6, 20));
}
#include <initializer_list>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#define HIP(call)                                                              \
  do {                                                                         \
    auto rc = call;                                                            \
    if (rc != hipSuccess) {                                                    \
      fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(rc));               \
      exit(1);                                                                 \
    }                                                                          \
  } while (false)
template <class T> T *alloc(size_t n) {
  T *p;
  HIP(hipMallocManaged(&p, n * sizeof(T)));
  return p;
}

// Test every finite E4M3 code against every E2M1 code. Place the nonzero
// operand at each offset in turn, so swapped bytes cannot cancel.
__global__ void products(float *out) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned pos = i % 8;
  unsigned lo, hi;
  r4d_mxfp4_unpack8_t(((i >> 3) & 15) << (4 * pos), 0x3e3c3800u, 0x46444240u,
                      &lo, &hi);
  const unsigned a = (i >> 7) << (8 * (pos % 4)), w = pos < 4 ? lo : hi;
  out[i] = (pos % 4 < 2 ? nck_dot::two<false>(a, w, 0)
                        : nck_dot::two<true>(a, w, 0));
}

int verify_products() {
  constexpr int count = 256 * 16 * 8;
  auto vals = alloc<float>(count);
  products<<<count / 256, 256>>>(vals);
  HIP(hipDeviceSynchronize());
  int errors = 0;
  constexpr float mag[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  for (int i = 0; i < count; i++) {
    const int a = i >> 7, w = (i >> 3) & 15, e = (a >> 3) & 15;
    if ((a & 127) == 127)
      continue;
    const float x = ldexpf((e ? 8 : 0) + (a & 7), (e ? e : 1) - 10);
    const float expected = ((a >> 7) ^ (w >> 3) ? -x : x) * mag[w & 7];
    if (vals[i] != expected && errors++ < 3)
      printf("product %02x x %x offset %d: %g vs %g\n", a, w, i % 8, vals[i],
             expected);
  }
  HIP(hipFree(vals));
  printf("products errors %d\n", errors);
  return errors;
}
template <int K, int L, bool F> int run() {
  constexpr int groups = F ? nck_dot::up_outputs : nck_dot::down_outputs;
  constexpr int cols = groups * (256 / L);
  MxMeta m{};
  m.Arows = F ? 1 : 10;
  m.T = 10;
  m.experts = 10;
  m.topk = 10;
  m.sorted_a = !F;
  m.ar = K;
  m.asr = K / 32;
  m.yr = cols;
  m.qsr = groups;
  m.limit = 16;
  m.inv_limit = 1.f / 16;
  m.relu2_round = 1;
  m.wrow[0] = m.wrow[1] = K / 2;
  m.srow[0] = m.srow[1] = K / 32;
  m.wstep[0] = m.wstep[1] = cols * K / 2;
  m.sstep[0] = m.sstep[1] = cols * K / 32;
  auto w = alloc<uint8_t>(5 * cols * K / 2),
       s = alloc<uint8_t>(5 * cols * K / 32), a = alloc<uint8_t>(10 * K),
       out = alloc<uint8_t>(10 * cols * 2);
  auto sc = alloc<float>(10 * K / 32), qs = alloc<float>(10 * groups);
  auto off = alloc<int>(11), sorted = alloc<int>(10);
  for (int i = 0; i < 11; i++)
    off[i] = i < 4 ? 0 : i <= 7 ? i - 4 : 3;
  for (int i = 0; i < 10; i++)
    sorted[i] = i;
  // Only experts 4,5,6 live. Every even column sums to 1/32, odd to -1/32.
  for (int i = 0; i < 5 * cols; i++) {
    memset(w + i * K / 2, i % 2 ? 0xaa : 0x22, K / 2);
    memset(s + i * K / 32, 127, K / 32);
  }
  memset(a, 0x38, 10 * K);
  for (int i = 0; i < 10 * K / 32; i++)
    sc[i] = i % (K / 32) ? 0.f : 1.f / 1024;
  if constexpr (F)
    nck_dot::dot_decode_wide<K, L>
        <<<dim3(1, 10), 256>>>(a, sc, w, s, w, s, sorted, off, out, qs, m);
  else
    nck_dot::dot_decode<K, L, F>
        <<<dim3(groups, 10), 256>>>(a, sc, w, s, w, s, sorted, off, out, qs, m);
  HIP(hipDeviceSynchronize());
  int errors = 0;
  for (int r = 0; r < 10; r++)
    for (int i = 0; i < cols; i++) {
      unsigned expected = F ? (r < 3 && i % 2 == 0 ? 0x78 : 0)
                            : (r < 3 ? (i % 2 ? 0xbd00 : 0x3d00) : 0);
      unsigned actual = F ? out[r * cols + i] : ((uint16_t *)out)[r * cols + i];
      if (actual != expected ||
          (F && qs[r * groups + i / 32] != (r < 3 ? 1.f / 262144 : 1.f))) {
        if (errors++ < 3)
          printf("K%d r%d i%d %x vs %x scale %g\n", K, r, i, actual, expected,
                 qs[r * groups + i / 32]);
      }
    }
  if constexpr (!F) {
    // Compare distinct activations and scales in adjacent rows. Exercise
    // both parities of a hole, an odd run and a zero-filled tail.
    auto paired = alloc<uint8_t>(10 * cols * 2);
    for (int i = 0; i <= 10; ++i)
      off[i] = i <= 4 ? 0 : i == 5 ? 5 : 9;
    for (int r = 0; r < 10; ++r) {
      memset(a + r * K, 0x30 + r, K);
      sc[r * (K / 32)] = (r + 1) / 1024.f;
    }
    for (int hole : {-1, 0, 1, 6, 8}) {
      for (int r = 0; r < 10; ++r)
        sorted[r] = r == hole ? -1 : r;
      memset(paired, 0x5a, 10 * cols * 2);
      nck_dot::dot_decode<K, L, false>
          <<<dim3(groups, 10), 256>>>(a, sc, w, s, w, s, sorted, off, out, qs, m);
      nck_dot::dot_decode_pair<false><<<dim3(1, 10), 256>>>(
          a, sc, w, s, w, s, sorted, off, paired, m);
      HIP(hipDeviceSynchronize());
      if (memcmp(out, paired, 10 * cols * 2)) {
        printf("paired down mismatch at hole %d\n", hole);
        ++errors;
      }
      memset(paired, 0x5a, 10 * cols * 2);
      nck_dot::dot_decode_pair<true><<<dim3(1, 10), 256>>>(
          a, sc, w, s, w, s, sorted, off, paired, m);
      HIP(hipDeviceSynchronize());
      if (memcmp(out, paired, 10 * cols * 2)) {
        printf("sparse paired down mismatch at hole %d\n", hole);
        ++errors;
      }
    }
    HIP(hipFree(paired));
  }
  HIP(hipFree(w));
  HIP(hipFree(s));
  HIP(hipFree(a));
  HIP(hipFree(out));
  HIP(hipFree(sc));
  HIP(hipFree(qs));
  HIP(hipFree(off));
  HIP(hipFree(sorted));
  printf("K%d errors %d\n", K, errors);
  return errors;
}
int main() {
  return (verify_products() + run<768, 8, true>() + run<4096, 32, false>()) ? 1
                                                                            : 0;
}
