"""VTP14 N3 (rad0017 and kernel-shared/exchange): one all-reduce rendezvous shared by both exchange libraries.

Card-free. Applies rad0016 then rad0017 to the pinned Radiance source when a checkout carrying that tag is
reachable (RADIANCE_SRC or the workspace's vendor/radiance), and lets two libraries built from the exchange source meet. The shared slot itself is tested in C++ by tests/bc_shared_slot_test.cpp, which the patch adds.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(REPO), str(REPO / "tools")]
from _vtp_promotion_support import (
    assert_focal_guards_unique,
    assert_promoted_recipe,
    load_patch_files,
    patched_pinned_source,
)
from bigcherry.patcher import apply_all
from _vtp_promotion_support import radiance_checkout
from tools.tests.release import exchange_source

PATCHES = REPO / "engines/radiance/patches"
N1 = PATCHES / "rad0016_vtp14_rank_code_selection"
N3 = Path(__file__).resolve().parents[1]
LIBR3 = REPO / "engines/radiance/components/libr3"


def load(package: Path):
    return load_patch_files(package.name)



class SharedRendezvousTests(unittest.TestCase):
    def test_metadata_and_recipe(self):
        with (N3 / "patch.toml").open("rb") as f:
            meta = tomllib.load(f)
        with (REPO / "engines/radiance/recipes.toml").open("rb") as f:
            recipe = tomllib.load(f)
        self.assertEqual(meta["order"], 17)
        self.assertEqual(meta["state"], "validated")
        self.assertEqual(meta["requires"], ["rad0016_vtp14_rank_code_selection"])
        # one patch set in the main build, inert until its options are given; the as-released source stays unpatched
        assert_promoted_recipe(self, N1.name, N3.name)
        self.assertNotIn("radiance-vtp14-rank-code-selection", recipe["source"])

    def test_guards_unique_and_created_files_from_src(self):
        assert_focal_guards_unique(self, N3.name)
        files = load(N3)
        guards = [e.guard for f in files for e in f.edits]
        self.assertEqual(len(guards), len(set(guards)))
        for f in files:
            if f.create:
                self.assertEqual(f.edits[0].text, (N3 / "src" / Path(f.path).name).read_text())

    def test_applies_over_n1_to_pinned_source_and_leaves_the_kernel_folders_alone(self):
        self.assertFalse([f.path for f in load(N3) if not f.path.startswith(("core/", "tests/"))])
        checkout = radiance_checkout()
        if checkout is None:
            self.skipTest("no Radiance checkout with the declared pin; set RADIANCE_SRC")
        with patched_pinned_source(checkout, N3.name, full_checkout=True) as root:
            receipt = (root / "core/engine_bringup.cpp").read_text()
            self.assertEqual(receipt.count("BC_EXCHANGE_KEY + std::to_string(slot_base_)"), 1)
            self.assertEqual((root / "core/plugin/bc_shared_slot.h").read_text().count('#define BC_EXCHANGE_KEY "exchange/v3/group="'), 1)
            self.assertIn("BC_EXCHANGE_KEY", (exchange_source.SHARED / "share.h").read_text())

    def test_rank_buffer_allocation_and_owner_retirement(self):
        checkout = radiance_checkout()
        compiler = shutil.which("c++")
        if checkout is None or compiler is None:
            self.skipTest("requires a Radiance source checkout and a C++ compiler")
        with (REPO / "engines/radiance/recipes.toml").open("rb") as config:
            pin = tomllib.load(config)["pinned"]
        if subprocess.run(
            ["git", "-C", checkout, "cat-file", "-e", f"{pin}^{{commit}}"],
            capture_output=True,
        check=False).returncode:
            self.skipTest("Radiance checkout does not contain the current recipe pin")

        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as temp:
            root = Path(temp)
            exchange_source.pinned(checkout, pin, root)
            source = root / "exchange"
            source.mkdir()
            for name, text in exchange_source.generated(root).items():
                (source / name).write_text(text)
            patches = [file for file in load(N3) if file.path.startswith("core/plugin/bc_shared_slot.")]
            results = apply_all(patches, root)
            self.assertTrue(all(result.ok for result in results), results)
            hip = root / "hip"
            hip.mkdir()
            (hip / "hip_runtime.h").write_text(
                "#pragma once\n"
                "#define __host__\n"
                "#define __device__\n"
                "#define __forceinline__ inline\n"
                "using hipStream_t = void*;\n"
                "constexpr int hipSuccess = 0;\n"
                "extern thread_local int fake_hip_device;\n"
                "inline int hipGetDevice(int* out) { *out = fake_hip_device; return hipSuccess; }\n"
                "inline int hipSetDevice(int dev) { fake_hip_device = dev; return hipSuccess; }\n"
                "inline int hipDeviceGetPCIBusId(char*, int, int) { return 1; }\n"
                # r4d_chain.h (2.8.0, included by r4d_ar_entry.hip) is device code that only has to parse here
                "struct FakeDim { unsigned x = 0, y = 0, z = 0; };\n"
                "inline FakeDim threadIdx, gridDim;\n"
                "inline const void* __builtin_amdgcn_kernarg_segment_ptr() { return nullptr; }\n"
                "inline void __builtin_amdgcn_fence(int, const char*) {}\n"
                "inline void __builtin_amdgcn_s_sleep(int) {}\n"
                "inline void __syncthreads() {}\n"
                "#define __HIP_MEMORY_SCOPE_AGENT 0\n"
                "#define __hip_atomic_load(p, o, s) __atomic_load_n(p, o)\n"
                "#define __hip_atomic_fetch_add(p, v, o, s) __atomic_fetch_add(p, v, o)\n"
            )
            # r4d_ihc.h (2.10, included through r4d_ar_hc.h) is device code the host allocation path does not call.
            (source / "r4d_ihc.h").write_text(
                "#pragma once\nnamespace r4d_ihc { struct R4dIhcJunction { int hc; long long ap, M; struct { int n; } r; }; }\n"
            )
            # The IPC allocator lives in a HIP kernel translation unit. Compile its
            # actual function body with the fake runtime, alongside the full init shim.
            ipc = (source / "r4d_ar_oneshot_2rank_exact.hip").read_text()
            start = ipc.index("long r4d_ar_ipc_alloc(")
            end = ipc.index("\n}", start) + 2
            (root / "ar_ipc_alloc.inc").write_text(ipc[start:end] + "\n")
            # The real bridge needs only Radiance's current engine owner from core.
            (root / "rad_internal.h").write_text("namespace rad { int engine_owner(); }\n")
            bridge = root / "core/plugin/bc_shared_slot.cpp"
            exports = [
                "fake_hip_device",  # 2.14 exchange plugins consult the shared runtime device.
                "r4d_ar_ipc_alloc", "r4d_ar_ipc_free", "r4d_ar_host_alloc", "r4d_ar_host_free",
                "rad_bc_shared_slot", "rad_bc_rendezvous_owner",
                "rad_bc_defer_rank_cleanup", "rad_bc_forget_rank_cleanup",
            ]
            fixture = Path(__file__).resolve().parent / "fixtures/radiance_ar_allocation_test.cpp"
            executable = root / "ar_allocation_test"
            common = [
                compiler, "-std=c++17", "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections",
                "-pthread", "-I", str(root), "-I", str(root / "abi"), "-I", str(source), "-I", str(exchange_source.SHARED),
                "-I", str(root / "kernelcommon"), "-I", str(bridge.parent),
            ]
            # Each DSO must have its own private rendezvous map. A missing engine
            # bridge strands the ranks on distinct barriers and hits the timeout.
            probe = root / "exchange.cpp"
            probe.write_text(
                '#include "r4d_ar_entry.hip"\n'
                'extern "C" __attribute__((visibility("default"))) void* meet(int rank) {\n'
                '    auto& rv = rv_for(81);\n'
                '    return rv_barrier_impl(rv, rank, 2) == RAD_OK ? &rv : nullptr;\n'
                '}\n'
            )
            plugins = [root / "libexchange_gfx11.so", root / "libexchange.so"]
            for plugin in plugins:
                compiled = subprocess.run(
                    [*common, "-shared", "-fPIC", "-fvisibility=hidden", str(probe), "-ldl", "-o", str(plugin)],
                    capture_output=True, text=True, timeout=30, check=False,
                )
                self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
            compiled = subprocess.run(
                [*common, *(f"-Wl,--export-dynamic-symbol={symbol}" for symbol in exports),
                 str(fixture), str(bridge), "-ldl", "-o", str(executable)],
                capture_output=True, text=True, timeout=30, check=False,
            )
            self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
            executed = subprocess.run([executable, *plugins], capture_output=True, text=True, timeout=5, check=False)
            self.assertEqual(executed.returncode, 0, executed.stdout + executed.stderr)


if __name__ == "__main__":
    unittest.main()
