"""GLM15 6c host checks for exact three-rank exchange."""
import subprocess
import tempfile
import unittest
from pathlib import Path

PATCH = Path(__file__).resolve().parents[3] / "engines/radiance/patches/rad0033_ts3_once"


class CodedThreeRank(unittest.TestCase):
    def test_selector_and_capacity(self):
        source = r"""
#include "coded3.h"
#include <cassert>
#include <cstdint>
int main() {
    constexpr int weights[] = {64, 64, 0}, other[] = {64, 0, 64};
    constexpr long threshold = 524288;
    BcCoded3 cfg{};
    assert(!cfg.eligible(threshold, weights, 4));
    assert(!cfg.bytes(2048*6656));
    cfg.minimum = threshold;
    assert(!cfg.bytes(threshold-1));
    assert(!cfg.eligible(threshold-512, weights, 4));
    assert(cfg.eligible(threshold, weights, 4));
    assert(!cfg.eligible(threshold+1, weights, 4));
    assert(!cfg.eligible(threshold+256, weights, 4));
    assert(!cfg.eligible(threshold, nullptr, 4));
    assert(!cfg.eligible(threshold, other, 4));
    assert(!cfg.eligible(threshold, weights, 3));
    assert(cfg.bytes(2048*6656)==47923200);
    assert(cfg.bytes(INT64_MAX)<0);
    for (long n=threshold; n<=2048*6656; n+=512) {
        assert(cfg.eligible(n, weights, 4));
        const long shard = n/16;
        const long payload = 12*shard + shard/8;
        const long raw = 16*shard;
        const long bytes = cfg.bytes(n);
        assert(bytes%512==0 && bytes/2 >= payload+raw && bytes/2 < payload+raw+271);
        assert(bytes==cfg.bytes(n+511));
    }
}
"""
        with tempfile.TemporaryDirectory() as folder:
            exe = Path(folder) / "check"
            subprocess.run(["c++", "-std=c++17", "-Wall", "-Werror", "-I", str(PATCH),
                            "-x", "c++", "-", "-o", str(exe)], input=source, text=True, check=True)
            subprocess.run([str(exe)], check=True)
