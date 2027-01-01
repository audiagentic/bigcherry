#include "rad_format.h"
#include "rad_plugin.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "model_directory.h"
#include <vector>
// A partial output has no RAD header.
#define CHECK(x)                                                               \
  do {                                                                         \
    if (!(x)) {                                                                \
      fprintf(stderr, "conversion failed at line %d: %s\n", __LINE__, #x);     \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
int main(int argc, char **argv) {
  CHECK(argc == 3);
  int f = open(argv[1], O_RDONLY);
  int g = open(argv[2], O_WRONLY | O_EXCL | O_CREAT, 0600);
  CHECK(f >= 0 && g >= 0);
  auto read = [&](void *p, size_t n, size_t o) {
    CHECK(pread(f, p, n, o) == (ssize_t)n);
  };
  auto write = [&](void *p, size_t n, size_t o) {
    CHECK(pwrite(g, p, n, o) == (ssize_t)n);
  };
  std::ifstream input(argv[1], std::ios::binary);
  fourth::Directory directory;
  CHECK(directory.read(input));
  std::vector<char> head(directory.header.data_off);
  read(head.data(), head.size(), 0);
  auto &h = *(RadFileHeader *)head.data();
  CHECK(!std::memcmp(head.data(), &directory.header, sizeof(h)));
  CHECK(h.dir_off % alignof(RadFileEntry) == 0 &&
        h.plane_off % alignof(RadFilePlane) == 0 &&
        h.enc_off % alignof(RadEncoding) == 0 && h.prof_off % alignof(RadEncoding) == 0);
  CHECK(h.dir_off + h.dir_count * sizeof(RadFileEntry) <= h.plane_off &&
        h.plane_off + h.plane_count * sizeof(RadFilePlane) <= h.enc_off &&
        h.enc_off + h.enc_count * sizeof(RadEncoding) <= h.prof_off &&
        h.plane_off + (h.plane_count + 8) * sizeof(RadFilePlane) <= h.prof_off &&
        h.prof_count == 0 && h.prof_off <= h.data_off &&
        (h.enc_count + 1) * sizeof(RadEncoding) <= h.data_off - h.prof_off);
  auto dir = (RadFileEntry *)(head.data() + h.dir_off);
  auto planes = (RadFilePlane *)(head.data() + h.plane_off);
  auto enc = (RadEncoding *)(head.data() + h.enc_off);
  // Move the encoding table into unused header padding. Its old space
  // holds the eight new planes without shifting the rest of the model.
  CHECK(sizeof(RadFileEntry) == 136 && sizeof(RadFilePlane) == 16 &&
        sizeof(RadEncoding) == 568);
  size_t np = h.prof_off;
  memcpy(head.data() + np, enc, h.enc_count * sizeof(*enc));
  enc = (RadEncoding *)(head.data() + np);
  h.enc_off = np;
  enc[h.enc_count++] = rad_enc_affine(RAD_F8E4M3, RAD_BF16, 1, 0);
  h.prof_off = np + h.enc_count * sizeof(*enc);
  CHECK(h.prof_off < head.size() && h.prof_count == 0);
  std::vector<char> buf(32 << 20);
  size_t pos = head.size();
  auto copy = [&](size_t to) {
    CHECK(pos <= to);
    while (pos < to) {
      size_t n = std::min(to - pos, buf.size());
      read(buf.data(), n, pos);
      write(buf.data(), n, pos);
      pos += n;
    }
  };
  std::vector<RadFileEntry *> tables;
  for (size_t i = 0; i < h.dir_count; i++)
    if (strstr(head.data() + h.str_off + dir[i].name, "engram_table.weight"))
      tables.push_back(dir + i);
  CHECK(tables.size() == 4);
  std::sort(tables.begin(), tables.end(),
            [](auto a, auto b) { return a->offset < b->offset; });
  const int N = 131072;
  std::vector<uint16_t> in(N * 96), sc(N);
  std::vector<uint8_t> code(N * 96);
  for (auto e : tables) {
    const auto bf16 = rad_enc_plain(RAD_BF16);
    CHECK(e->rank == 2 && e->shape[0] > 0 && uint64_t(e->shape[0]) <= e->bytes / 192 &&
          rad_enc_equal(enc + e->enc, &bf16) && planes[e->plane_first].offset == e->offset &&
          planes[e->plane_first].bytes == e->bytes);
    size_t rows = e->shape[0];
    CHECK(e->shape[1] == 96 && e->n_planes == 1 && e->bytes == rows * 192 &&
          strstr(head.data() + h.str_off + e->name, "engram_table.weight"));
    copy(e->offset);
    size_t so = (pos + rows * 96 + 255) & ~255ull;
    CHECK(so + rows * 2 <= e->offset + e->bytes);
    e->enc = h.enc_count - 1;
    e->plane_first = h.plane_count;
    e->n_planes = 2;
    e->bytes = so + rows * 2 - pos;
    planes[h.plane_count++] = {pos, rows * 96};
    planes[h.plane_count++] = {so, rows * 2};
    fprintf(stderr, "table %zu\n", rows);
    for (size_t start = 0; start < rows; start += N) {
      int n = std::min<size_t>(rows - start, N);
      read(in.data(), n * 192, pos + start * 192);
#pragma omp parallel for
      for (int i = 0; i < n; i++) {
        float mx = 0;
        for (int j = 0; j < 96; j++)
          mx = std::max(mx, std::abs(rad_bf16_to_f32(in[i * 96 + j])));
        sc[i] = rad_f32_to_bf16(mx > 0 ? mx / 448.f : 1.f);
        float inv = 1.f / rad_bf16_to_f32(sc[i]);
        for (int j = 0; j < 96; j++)
          code[i * 96 + j] =
              rad_f32_to_fp8e4m3(rad_bf16_to_f32(in[i * 96 + j]) * inv);
      }
      write(code.data(), n * 96, pos + start * 96);
      write(sc.data(), n * 2, so + start * 2);
    }
    pos += rows * 192;
  }
  copy(h.file_bytes);
  CHECK(fsync(g) == 0);
  write(head.data(), head.size(), 0);
  CHECK(fsync(g) == 0);
  CHECK(close(g) == 0);
  close(f);
}
