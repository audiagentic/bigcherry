"""Card-free guards for the two Hy4.1 placement regimes and constrained probe."""

import importlib.util
import json
import subprocess
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestRouting(unittest.TestCase):
    def test_partition(self):
        # Check the same helper used in the GPU kernel, including the reverse switch.
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-Werror",
                "-I",
                HERE,
                "-x",
                "c++",
                "-",
                "-fsyntax-only",
            ],
            check=True,
            text=True,
            input="""
#include "route.h"
#include <cassert>
#include <initializer_list>
constexpr bool partition() {
    for (int used : {0, 511, 512, 513, 511, 1048576, 0}) {
        int counts[3]{};
        for (int id = 0; id < 512; ++id) {
            int r = hyroute::owner(id, used, 512);
            assert(0 <= r && r <= 2);
            int offset = id - hyroute::base(r);
            assert(0 <= offset && offset < hyroute::count(r));
            ++counts[r];
            assert(r == (used < 512 ? (id >= 168) + (id >= 340)
                                     : (id >= 128) + (id >= 320)));
        }
        assert(counts[0] == (used < 512 ? 168 : 128));
        assert(counts[1] == counts[2]);
    }
    return true;
}
static_assert(partition());
""",
        )

    def test_bad_anchors_and_cut(self):
        adapt = load("adapt")
        for cut in (-1, 1048577):
            with self.assertRaises(ValueError):
                adapt.adapt(None, cut)
        for source in ("", "xx"):
            with self.assertRaises(ValueError):
                adapt.once(source, "x", "y")

    def test_forced_sequence(self):
        matched = load("matched")
        a, expected = matched.request(12, 128)
        self.assertEqual((a, expected), matched.request(12, 128))
        self.assertNotEqual(expected, matched.request(13, 128)[1])
        self.assertEqual(json.loads(a["grammar"].split("::= ")[1]), expected)
        self.assertEqual(a["max_tokens"], 128)
        self.assertTrue(a["return_tokens"])
