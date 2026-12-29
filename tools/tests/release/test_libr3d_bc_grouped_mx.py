"""Record both host launches against the pinned ABI, without HIP or model data."""
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from _vtp_promotion_support import CANDIDATE_COMMIT, REPO, radiance_checkout


def test_grouped_mx_tail_hint(tmp_path):
    source = radiance_checkout()
    if source is None:
        pytest.skip("set RADIANCE_SRC to a checkout containing the Radiance pin")
    for name in ("rad_types.h", "rad_encoding.h", "rad_abi.h"):
        (tmp_path / name).write_bytes(subprocess.check_output(
            ["git", "-C", source, "show", f"{CANDIDATE_COMMIT}:abi/{name}"]
        ))
    component = REPO / "engines/radiance/components/libr3d-bc"
    fixture = tmp_path / "grouped.cpp"
    fixture.write_text(r"""
#include "moe/grouped_mx.h"
#include <cassert>
#include <initializer_list>

static RadArgs original{};
static int token;
static const RadParam params[] = {
    RAD_INT("N", 768), RAD_INT("K", 4096), RAD_STR("a_order", "sorted"),
    RAD_INT("no_zero_tail", 1), RAD_INT("experts_total", 512), RAD_INT("M", 2040),
};

extern "C" int r4d_rad_moe_mxfp4(const RadArgs* a, RadStream s) {
    assert(a == &original && s == &token);
    assert(a->p == params && a->n_p == 6 && rad_args_geti(a, "no_zero_tail", nullptr));
    return 4;
}
extern "C" int r3d_rad_moe_gemm_mxfp4a8(const RadArgs* a, RadStream s) {
    assert(s == &token && a->t == original.t && a->n_t == 10);
    assert(a->scratch == original.scratch && a->scratch_bytes == 512);
    assert(a->instance == &token && a->rank == 1 && a->world_size == 3);
    assert(a->kv_used_max_h == -1 && a->wgp_count == 48);
    assert(!rad_args_geti(a, "no_zero_tail", nullptr));
    if (original.n_p == 3) {
        assert(a == &original && a->p == params);
    } else {
        assert(a != &original && a->n_p == original.n_p - 1);
        for (int i = 0; i < a->n_p; ++i) {
            const auto& expected = original.p[i < 3 ? i : i + 1];
            assert(a->p[i].key == expected.key && a->p[i].kind == expected.kind);
            assert(a->p[i].ival == expected.ival && a->p[i].sval == expected.sval);
        }
    }
    return 3;
}
int main() {
    using grouped_quant_and_gdp::grouped_mx;
    RadTensor operands[10]{};
    char scratch[512];
    original.t = operands;
    original.n_t = 10;
    original.p = params;
    original.n_p = 6;
    original.scratch = scratch;
    original.scratch_bytes = sizeof scratch;
    original.instance = &token;
    original.rank = 1;
    original.world_size = 3;
    original.kv_used_max_h = -1;
    original.wgp_count = 48;
    for (int rows : {10, 640, 641, 20400}) {
        operands[8].shape[0] = rows;
        assert(grouped_mx(&original, &token) == (rows <= 640 ? 4 : 3));
        assert(original.p == params && original.n_p == 6 && original.p[3].ival == 1);
    }
    RadParam extended[20]{};
    for (int i = 0; i < 20; ++i) extended[i] = i < 6 ? params[i] : RAD_INT("extra", i);
    original.p = extended;
    original.n_p = 20;
    assert(grouped_mx(&original, &token) == 3);
    original.p = params;
    original.n_p = 3;
    assert(grouped_mx(&original, &token) == 3);
    original.n_t = 8;
    assert(grouped_mx(&original, &token) == RAD_E_INVAL);
}
""")
    exe = tmp_path / "grouped"
    subprocess.run(["c++", "-std=c++17", "-Wall", "-Werror", "-I", tmp_path, "-I", component,
                    fixture, "-o", exe], check=True)
    subprocess.run([exe], check=True)
