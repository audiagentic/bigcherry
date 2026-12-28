"""GLM15 6c host checks for exact three-rank exchange."""
import subprocess
import tempfile
import unittest
from pathlib import Path

SHARED = Path(__file__).resolve().parents[3] / "engines/radiance/components/kernel-shared/exchange"


class CodedThreeRank(unittest.TestCase):
    def test_selector_and_capacity(self):
        source = r"""
#include "coded3.h"
#include <cassert>
#include <barrier>
#include <thread>
#include <cstdint>
int main() {
    constexpr int weights[] = {64, 64, 0}, other[] = {64, 0, 64};
    constexpr long threshold = 524288;
    BcCoded3 cfg{};
    assert(!cfg.eligible(threshold, weights, 4, false));
    assert(!cfg.bytes(2048*6656));
    cfg.minimum = threshold;
    assert(!cfg.bytes(threshold-1));
    assert(!cfg.eligible(threshold-512, weights, 4, false));
    assert(cfg.eligible(threshold, weights, 4, false));
    assert(!cfg.eligible(threshold+1, weights, 4, false));
    assert(!cfg.eligible(threshold+256, weights, 4, false));
    assert(!cfg.eligible(threshold, nullptr, 4, false));
    assert(!cfg.eligible(threshold, other, 4, false));
    assert(!cfg.eligible(threshold, weights, 3, false));
    assert(cfg.bytes(2048*6656)==47923200);
    assert(cfg.bytes(INT64_MAX)<0);
    for (int rows : {79, 128, 512, 1024, 1260}) {
        assert(cfg.eligible(rows*6656, weights, 4, false));
        assert(!cfg.eligible(rows*6656, weights, 4, true));
    }
    bool lanes[3]{};
    std::barrier barrier(3);
    std::thread peers[3];
    for (int rank=0; rank<3; ++rank) {
        peers[rank]=std::thread([&,rank] {
            for (int mask : {0, 7, 0, 1, 2, 4, 3, 5, 6, 7}) {
                auto meet=[&]{ barrier.arrive_and_wait(); return true; };
                assert(BcCoded3::agree(lanes, rank, mask & (1<<rank), meet)
                       == (mask==0 || mask==7));
            }
        });
    }
    for (auto& peer : peers) peer.join();
    assert(!BcCoded3::agree(lanes, 0, true, []{ return false; }));
    for (long n=threshold; n<=2048*6656; n+=512) {
        assert(cfg.eligible(n, weights, 4, false));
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
            subprocess.run(["c++", "-std=c++20", "-pthread", "-Wall", "-Werror", "-I", str(SHARED),
                            "-x", "c++", "-", "-o", str(exe)], input=source, text=True, check=True)
            subprocess.run([str(exe)], check=True, timeout=15)
