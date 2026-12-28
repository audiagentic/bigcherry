"""Exercise the actual advance hook with three host streams and deliberately different IDs."""

import subprocess
from pathlib import Path


def test_rank_choices(tmp_path):
    inc = Path(__file__).resolve().parents[3] / "engines/radiance/components/scheduling"
    (tmp_path / "sched").mkdir()
    (tmp_path / "sched/advance.h").write_text(r"""
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
using RadStream = int;
using RadEvent = bool*;
enum { RAD_OK, RAD_E_STATE = -1, RAD_E_NOMEM = -2, RAD_MEM_HOST_PINNED = 1,
       RAD_SCHED_MAX_SPEC = 4, ADV_ACCEPT, ADV_BTAKE, ADV_TAKE, ADV_ROUND, ADV_BLOCK };
#define RAD_ERR(...) fprintf(stderr, __VA_ARGS__)
#define RAD_TRY(x) do { int rc = (x); if (rc) return rc; } while (0)
void* rad_dev_alloc(int64_t n, int) { return malloc(n); }
void rad_dev_free(void* p, int) { free(p); }
int rad_event_create(RadEvent* e) { *e = new bool(false); return 0; }
void rad_event_destroy(RadEvent e) { delete e; }
int rad_event_query(RadEvent e) { return *e; }
int wraps = 0;
int rad_event_sync(RadEvent e) { ++wraps; *e = true; return 0; }
int rad_event_wait(int, RadEvent e) { assert(*e); return 0; }
int rad_event_record(RadEvent e, int rank) { *e = rank != 1; return 0; }
int rad_memcpy_async(void* dst, const void* src, int64_t n, int) {
    memcpy(dst, src, n);
    return 0;
}
struct StepSlot { int ctx, head, acc, n_acc, tok[5]; };
struct AdvanceArgs {
    int mode, n_seq, round, src_pitch;
    const int32_t *src, *par;
    StepSlot* st;
};
""")
    src = tmp_path / "main.cpp"
    src.write_text(r"""
#include "bc_rank_choices.h"
int main() {
    rad::RankChoices choices;
    StepSlot slots[3][2]{};
    AdvanceArgs empty{ADV_BTAKE, 0, 0, 0, nullptr, nullptr, nullptr};
    for (int i = 0; i < 3; ++i) {
        assert(!choices.before(empty, 0, i, 3, 2, i));
        assert(!choices.after(empty, i, 2, i));
    }
    for (int step = 0; step < 32; ++step) {
        for (int mode : {ADV_ACCEPT, ADV_BLOCK, ADV_ROUND, ADV_TAKE, ADV_BTAKE}) {
            for (int r = 0; r < 3; ++r) {
                int ids[] = {11, 13, 17, 101 + step + r, 23};
                int par[] = {0, 1, 0, 0, r ? 0 : 1};
                AdvanceArgs a{mode, 2, 2, 3, ids, mode == ADV_BTAKE ? par : nullptr, slots[r]};
                // Without publication a pick and a pitched proposal both disagree.
                assert((ids[3] != 101 + step) == (r != 0));
                assert(!choices.before(a, 4, r, 3, 2, r));
                if (mode == ADV_BLOCK) assert(a.src == ids);
                else assert(a.src[3] == 101 + step);
                if (mode == ADV_ACCEPT) {
                    assert(ids[3] == 101 + step);  // also read by history
                    slots[r][1].tok[0] = ids[3];
                    if (step == 31 && r == 2) ++slots[r][1].ctx;
                }
                if (mode == ADV_BTAKE) assert(a.src[4] == 23 && a.par[4] == 1);
                assert(!choices.after(a, r, 2, r));
            }
        }
    }
    // Rank one completes late. Queries must defer the comparison until wrap.
    assert(wraps > 0);
    int id = 1;
    AdvanceArgs a{ADV_ACCEPT, 1, 1, 1, &id, nullptr, slots[0]};
    for (int i = 0; i < 2; ++i)
        for (int r = 0; r < 3; ++r) {
            assert(!choices.before(a, 1, r, 3, 2, r));
            assert(!choices.after(a, r, 2, r));
        }
    assert(choices.before(a, 1, 0, 3, 2, 0) == RAD_E_STATE);
}
""")
    exe = tmp_path / "test"
    subprocess.run(["c++", "-std=c++17", "-I", tmp_path, "-I", inc, src, "-o", exe], check=True)
    subprocess.run([exe], check=True)
