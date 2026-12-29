"""Exercise the composed queue selection with a host-only stream registry."""
from pathlib import Path
import runpy
import subprocess

import pytest

from bigcherry.patcher import apply_patch
from _vtp_promotion_support import CANDIDATE_COMMIT, REPO, radiance_checkout


def test_queue_pick(tmp_path):
    checkout = radiance_checkout()
    if checkout is None:
        pytest.skip("set RADIANCE_SRC to a checkout with the pinned revision")
    for patch in runpy.run_path(str(Path(__file__).parents[1] / "patch.py"))["PATCHES"]:
        original = subprocess.check_output(
            ["git", "-C", checkout, "show", f"{CANDIDATE_COMMIT}:{patch.path}"], text=True
        )
        texts = {patch.path: original}
        assert apply_patch(patch, REPO, dry_run=True, texts=texts).ok
        composed = texts[patch.path]
        assert composed != original
        assert apply_patch(patch, REPO, dry_run=True, texts=texts).ok
        assert texts[patch.path] == composed
        if patch.path == "core/device/aql.cpp":
            aql = composed

    start = aql.index("static void bc_pipe_load(")
    end = aql.index("int a_stream_create(", start)
    take = aql.index("        Stream* r = nullptr;", end)
    reuse = aql.index("        if (r) {", take)
    assert aql.index("hsa_queue_create(", reuse) > reuse
    source = tmp_path / "pick.cpp"
    source.write_text("""
#include <cassert>
#include <mutex>
#include <vector>
using std::size_t;
struct Stream { int ord; unsigned pipe_hint; };
struct Registry { std::mutex streams_mu; std::vector<Stream*> streams; } registry;
Registry& G() { return registry; }
std::mutex g_spare_mu;
std::vector<Stream*> g_spare[2];
""" + aql[start:end] + """
Stream* take(int ord, int high_priority, Stream* fresh) {
    (void)high_priority;
""" + aql[take:reuse] + """
    return r ? r : fresh;
}
int main() {
    Stream a{0,0}, b{0,1}, c{0,0}, other{1,1}, other2{1,1}, fresh{0,1};
    for (int compute : {0,1}) for (int lane : {0,1}) {
        G().streams = {&a,&b,&c,&other,&other2};
        g_spare[0] = {&b,&c};
        assert(take(0,compute,&fresh) == &b);
        assert(take(0,lane,&fresh) == &c);
        assert(take(0,lane,&fresh) == &fresh);

        // Reverse spare order. The busier pipe must still lose.
        g_spare[0] = {&c,&b};
        assert(take(0,compute,&fresh) == &b);
        // No active queues. Counting idle queues would incorrectly choose b.
        g_spare[0] = {&c,&b,&a};
        assert(take(0,compute,&fresh) == &c);
        // Same parity, oldest spare wins regardless of creation order.
        g_spare[0] = {&c,&a};
        assert(take(0,lane,&fresh) == &c);
    }
}
""")
    exe = tmp_path / "pick"
    subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", source, "-o", exe],
                   check=True)
    subprocess.run([exe], check=True)
