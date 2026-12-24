"""The diff scan finds each kind of speed-relevant line and skips tests and comments."""
import unittest

from bigcherry.analysis import upstream_speed_scan as scan

DIFF = """diff --git a/libr4d/a.hip b/libr4d/a.hip
--- a/libr4d/a.hip
+++ b/libr4d/a.hip
@@ -1 +1,5 @@
-constexpr int kAccMin = 16;
+constexpr int kAccMin = 32;
+__global__ void __launch_bounds__(256) fast_kernel(float* p) {
+  // __builtin_nontemporal_load in a comment
+  if (CHAIN) r4d_chain_wait();
+  [[clang::amdgpu_waves_per_eu(4)]] v = __builtin_nontemporal_load(p);
diff --git a/tests/t.cpp b/tests/t.cpp
--- a/tests/t.cpp
+++ b/tests/t.cpp
@@ -0,0 +1 @@
+  rad::aql::chain_probe(s);
"""


class SpeedScanTests(unittest.TestCase):
    def test_findings(self):
        found = scan.scan(DIFF)
        counts = {name: sum(map(len, files.values())) for name, files in found["hits"].items()}
        self.assertEqual(counts, {"waves per EU": 1, "load hint": 1, "launch occupancy": 0, "launch order": 1})
        self.assertEqual(found["new_kernels"], [("libr4d/a.hip", "fast_kernel")])
        self.assertEqual(found["numbers"], {("libr4d/a.hip", "kAccMin"): (["16"], ["32"])})
        self.assertIn("`kAccMin` | 16 | 32", scan.report(found))

    def test_kernel_declarations_and_wave_macros(self):
        diff = ("+++ b/libr3d/k.hip\n@@ -1,3 +1,6 @@\n"
                " __global__ __launch_bounds__(kT) void kept_kernel(int n) {\n"
                "+__global__ __launch_bounds__(NW * ds(HEAD) * 32)\n"
                "+void split_kernel(Args a)\n"
                "+__global__ void __launch_bounds__(256)\n"
                "+after_void_kernel(Args a)\n"
                "+__global__ __launch_bounds__(128) R3D_WAVES(4) void waves_kernel(Args a)\n"
                "-__global__ void old_kernel(int n)\n")
        found = scan.scan(diff)
        self.assertEqual([name for _, name in found["new_kernels"]],
                         ["after_void_kernel", "split_kernel", "waves_kernel"])
        self.assertEqual([name for _, name in found["gone_kernels"]], ["old_kernel"])
        self.assertEqual(sum(map(len, found["hits"]["waves per EU"].values())), 1)


if __name__ == "__main__":
    unittest.main()
