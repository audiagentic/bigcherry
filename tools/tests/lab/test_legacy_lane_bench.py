"""H06 host contract: compile with g++, no ROCm or device required."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[3]
LAB = REPO / 'tools/lab/radiance'


class LegacyLaneBenchTests(unittest.TestCase):
    def test_contract_and_refusal_mutations(self):
        cxx = shutil.which('g++')
        if not cxx:
            self.skipTest('g++ required')
        with tempfile.TemporaryDirectory(dir=os.environ.get('BC_WORK_ROOT')) as tmp:
            src = Path(tmp) / 'contract.cpp'
            exe = Path(tmp) / 'contract'
            src.write_text(r'''
#include "legacy_lane_bench_contract.h"
#include <cassert>
#include <iostream>
using namespace legacy_lane_bench;
int main() {
    const Parameters base{2, 12, 6, 16, 1280, 1024, 2560, 65536};
    Geometry g; std::string reason;
    assert(validate(base, g, reason));
    assert(g.grid_x == 12 && g.grid_y == 20 && g.dynamic_lds == 5200);
    assert(g.part_pitch == 640 && g.out_stride == 1280 && g.a_stride == 2560);
    assert(g.code_bytes[0] == 1638400 && g.scale_bytes[1] == 40960);
    assert(describe(base, g).find("M=2 routed_rows=12") != std::string::npos);
    auto refuse = [&](Parameters p, const char* expected) {
        assert(!validate(p, g, reason));
        assert(reason == expected);
        std::cout << reason << '\n';
    };
    auto p = base; p.m = 12; refuse(p, "TokenRowsMismatch");
    p = base; p.k = -128; refuse(p, "NegativeOrZeroK");
    p = base; p.n0 = INT64_MAX; refuse(p, "WeightSizeOverflow");
    p = base; p.lds_limit = 5203; refuse(p, "LdsLimitExceeded");
    p = base; p.k = 129; refuse(p, "LayoutAlignment");
    p = base; p.n1 = -1; refuse(p, "NegativeOrZeroN");
    p = base; p.n1 = 1023; refuse(p, "LayoutAlignment");
    p = base; p.m = INT64_MAX; refuse(p, "RoutedRowsOverflow");
    p = base; p.lds_limit = 5204; assert(validate(p, g, reason));
    // Ragged tile, mixed parity widths, and token boundary remain geometry,
    // not a claim of production dispatch eligibility or numerical validity.
    p = base; p.m = 33; p.routed_rows = 198; p.n0 = 130;
    assert(validate(p, g, reason) && g.grid_y == 16);
}
''')
            result = subprocess.run([cxx, '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                                     '-I' + str(LAB), str(src), '-o', str(exe)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            result = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            for reason in ('TokenRowsMismatch', 'NegativeOrZeroK', 'WeightSizeOverflow', 'LdsLimitExceeded'):
                self.assertIn(reason, result.stdout)

    def test_disposition_and_build_exclusion(self):
        text = (REPO / 'docs/reference/tooling/TOOL_DISPOSITION.md').read_text()
        for name in ('legacy_lane_bench.hip', 'legacy_lane_bench_contract.h', 'CMakeLists.txt'):
            self.assertIn(f'`tools/lab/radiance/{name}` | **TRANSITIONAL**', text)
        cmake = (LAB / 'CMakeLists.txt').read_text()
        self.assertIn('legacy-lane-bench EXCLUDE_FROM_ALL', cmake)
        self.assertNotIn('install(', cmake.replace('No install()', 'No installation'))


if __name__ == '__main__':
    unittest.main()
