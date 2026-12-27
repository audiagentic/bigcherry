#include <initializer_list>
#include <cassert>
#include <cstdint>
#define __host__
#define __device__
// PAIR_HELPERS

int main() {
  for (auto total : {0, 163})
    assert(down_form(640, 164, total) == DownForm::scalar);
  assert(down_form(640, 0, 0) == DownForm::scalar);
  for (int local = 1; local <= 512; ++local)
    for (int total : {local, 512, 1024}) {
      int sparse = (57 * total + local - 1) / local;
      int dense = (76 * total + local - 1) / local;
      assert(down_form(sparse - 1, local, total) == DownForm::scalar);
      assert(down_form(sparse, local, total) == DownForm::sparse_pair);
      assert(down_form(dense - 1, local, total) == DownForm::sparse_pair);
      assert(down_form(dense, local, total) == DownForm::pair);
    }
  // Three expert runs, including empty runs, holes and a zero-filled tail.
  for (int start = 0; start <= 1; ++start)
    for (int a = start; a <= 9; ++a)
      for (int b = a; b <= 9; ++b)
        for (int c = b; c <= 9; ++c)
          for (int mask = 0; mask < (1 << c); ++mask) {
            int off[] = {start, a, b, c}, ids[9], written[10] = {};
            for (int i = 0; i < 9; ++i)
              ids[i] = mask & (1 << i) ? i : -1;
            for (int i = 0; i < 9; ++i) {
              int e = (i >= a) + (i >= b);
              int span = i >= c || ids[i] < 0 ? 1 : down_span(i, off[e], off[e + 1], ids);
              if (span == 2)
                assert(i >= off[e] && i + 1 < off[e + 1] && ids[i + 1] >= 0);
              for (int j = 0; j < span; ++j)
                ++written[i + j];
            }
            for (int i = 0; i < 9; ++i)
              assert(written[i] == 1);
            assert(written[9] == 0);
          }
}
