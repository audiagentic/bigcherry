"""rad0138: each edit lands once, and the net runs before the stall is reported."""
import importlib.util
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from bigcherry.patch.apply import apply_patch

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "rad0138", ROOT / "engines/radiance/patches/rad0138_stream_reload/patch.py")
PATCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PATCH)


# The patch's own reload code against a fake queue: a full queue whose writer holds the lock, and progress between the
# watchdog's sample and its lock.
FAKES = r"""
#include <cassert>
#include <cinttypes>
#include <cstddef>
#include <cstdio>
#include <mutex>
#include <vector>
struct Queue { uint64_t rd = 0, wr = 0; };
using hsa_queue_t = Queue;
struct Stream {
    hsa_queue_t* q = nullptr; int ord = 0; bool high = false, busy = false;
    void lock() { assert(!busy); busy = true; }
    bool try_lock() { if (busy) return false; busy = true; return true; }
    void unlock() { busy = false; }
};
struct Dev { bool no_mes = true; };
struct Global { std::vector<Dev> dev{Dev{}}; };
inline Global& G() { static Global g; return g; }
static int reloads = 0;
enum { HSA_AMD_QUEUE_PRIORITY_NORMAL };
inline uint64_t hsa_queue_load_read_index_scacquire(const hsa_queue_t* q) { return q->rd; }
inline uint64_t hsa_queue_load_write_index_scacquire(const hsa_queue_t* q) { return q->wr; }
inline int hsa_amd_queue_set_priority(hsa_queue_t*, int) { ++reloads; return 0; }
#define RAD_WARN(...) std::printf(__VA_ARGS__)
"""
FAKE_ENTRY = r"""
using hipStream_t = Stream*;
inline Stream* ours(Stream* s) { return s; }
"""
CASES = r"""
int main() {
    Queue q{12, 26};
    Stream s;
    s.q = &q;
    s.busy = true;                                 /* a writer on a full queue */
    assert(rad_stream_reload_stalled(&s, 12) == 3 && reloads == 0);
    s.busy = false;
    q.rd = 13;                                     /* it moved between the sample and the lock */
    assert(rad_stream_reload_stalled(&s, 12) == 4 && reloads == 0 && !s.busy);
    q.wr = 13;                                     /* nothing pending */
    assert(rad_stream_reload_stalled(&s, 13) == 4 && reloads == 0);
    q.wr = 26;
    assert(rad_stream_reload_stalled(&s, 13) == 0 && reloads == 1 && !s.busy);
    s.high = true;
    assert(rad_stream_reload_stalled(&s, 13) == -2 && reloads == 1 && !s.busy);
    s.high = false;
    t_waited = &s;
    assert(reload_waited(13) && reloads == 2);
    G().dev[0].no_mes = false;
    assert(rad_stream_reload_stalled(&s, 13) == 1 && rad_stream_reload(&s) == 1 && reloads == 2);
    return 0;
}
"""


class StreamReloadPatch(unittest.TestCase):
    def test_edits_apply_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "core/device/aql.cpp"
            target.parent.mkdir(parents=True)
            target.write_text("struct Dev {\n" + PATCH.DEV + PATCH.FOUND + PATCH.DUMP + "}\nstruct Stall {\n" + PATCH.SAMPLED
                              + PATCH.STALLED + "}\n}\n};\n" + PATCH.WAIT + PATCH.UNLOCK + "}\n" + 'extern "C" {\n' + PATCH.LAUNCH + "}\n}\n")
            for _ in range(2):
                apply_patch(PATCH.PATCHES[0], Path(tmp))
            text = target.read_text()
            for once in ("bool        no_mes", "bool reload_waited(uint64_t sampled)", "bool try_lock()", "int rad_stream_reload_stalled(", "t_waited = s;", "bool reloaded = false;",
                         "int rad_stream_reload(hipStream_t st)", "int rad_stream_progress(", "mes_fw_version"):
                self.assertEqual(text.count(once), 1, once)
            self.assertLess(text.index("bool reload_waited(uint64_t sampled)"), text.index("stands && reload_waited(rd)"))

    def test_a_watchdog_reload_against_a_held_lock_and_a_moving_queue(self):
        compiler = shutil.which("g++")
        if compiler is None:
            self.skipTest("no g++")
        program = FAKES + PATCH.NET + FAKE_ENTRY + PATCH.CODE + CASES
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT")) as tmp:
            (Path(tmp) / "t.cpp").write_text(program)
            subprocess.run([compiler, "-std=c++17", "-Wall", "-o", "t", "t.cpp"], cwd=tmp, check=True)
            subprocess.run([str(Path(tmp) / "t")], check=True)

    def test_the_helper_reloads_at_a_park_before_the_limit_is_lifted(self):
        lanes = (ROOT / "engines/radiance/components/moe-remote/worker_lanes.h").read_text()
        park = lanes[lanes.index("Park park_lane("):]
        self.assertLess(park.index("gpu_.sync_lane(lane)"), park.index('reload_lane(lane, "park")'))
        self.assertLess(park.index('reload_lane(lane, "park")'), park.index("set_publish_limit(lane, UINT32_MAX)"))


if __name__ == "__main__":
    unittest.main()
