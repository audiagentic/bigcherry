"""ENG12 card-free pinned-source and compiled Qwen4 tree-attention refusal contract."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from bigcherry.patcher import apply_all
from bigcherry.patch.pinned_source import pinned_checkout

REPO = Path(__file__).resolve().parents[3]
PATCHES = REPO / "engines/radiance/patches"
ARCH = "arch/qwen4exp_fp8/qwen4exp_fp8.cpp"
TEST = "tests/arch_test.cpp"


def patch(name):
    spec = importlib.util.spec_from_file_location(name, PATCHES / name / "patch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ADMISSION = patch("rad0103_qwen4_tree_admission")
ATTENTION = patch("rad0104_qwen4_tree_attention")


class Qwen4TreeAttentionTests(unittest.TestCase):
    def fixture(self):
        temp = tempfile.TemporaryDirectory(dir=os.getenv("TMPDIR"))
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        pin = pinned_checkout("radiance")
        for path in (ARCH, TEST):
            dst = root / path
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(pin / path, dst)
        return root

    def test_is_opt_in_and_depends_on_admission(self):
        import tomllib

        with (REPO / "engines/radiance/recipes.toml").open("rb") as inp:
            data = tomllib.load(inp)
        self.assertEqual(data["experiment"]["qwen4-tree-attention"]["patches"],
                         ["rad0103_qwen4_tree_admission", "rad0104_qwen4_tree_attention"])
        self.assertNotIn("rad0104_qwen4_tree_attention",
                         data["patch-set"]["serving-core"]["patches"])
        for name, source in data["source"].items():
            self.assertNotIn("qwen4-tree-attention", source.get("patch-sets", []), name)

    def test_pinned_apply_replay_and_atomic_missing_anchor(self):
        root = self.fixture()
        patches = (*ADMISSION.PATCHES, *ATTENTION.PATCHES)
        applied = apply_all(patches, root)
        self.assertTrue(all(r.ok for r in applied), applied)
        self.assertEqual([e.status for r in applied for e in r.results],
                         ["applied"] * 4)
        arch = (root / ARCH).read_text()
        tests = (root / TEST).read_text()
        for marker in ("BC_ENG12_TREE_ADMISSION_BEGIN", "BC_ENG12_ATTN_DECLARE",
                       "BC_ENG12_ATTN_RUNTIME_REFUSE"):
            self.assertEqual(arch.count(marker), 1)
        self.assertEqual(tests.count("BC_ENG12_ATTN_RECORD_TEST"), 1)
        self.assertIn("CHECK(store < mask)", tests)
        self.assertIn("issue.opd[8].raw == (void*)parents", tests)
        again = apply_all(patches, root)
        self.assertEqual([e.status for r in again for e in r.results],
                         ["already-applied"] * 4)
        self.assertEqual((root / ARCH).read_text(), arch)
        self.assertEqual((root / TEST).read_text(), tests)

        bad = self.fixture()
        src = bad / ARCH
        original = src.read_text()
        self.assertIn(ATTENTION.BEFORE, original)
        malformed = original.replace(ATTENTION.BEFORE, "// anchor removed", 1)
        src.write_text(malformed)
        outcomes = apply_all(ATTENTION.PATCHES, bad)
        self.assertTrue(any(not r.ok for r in outcomes), outcomes)
        self.assertEqual(src.read_text(), malformed)
        self.assertNotIn("BC_ENG12_ATTN_RECORD_TEST", (bad / TEST).read_text())

    @unittest.skipUnless(shutil.which("g++") or shutil.which("clang++"), "host compiler absent")
    def test_compiled_exact_runtime_guard_prevents_tree_mutation(self):
        root = self.fixture()
        applied = apply_all((*ADMISSION.PATCHES, *ATTENTION.PATCHES), root)
        self.assertTrue(all(r.ok for r in applied), applied)
        source = (root / ARCH).read_text()
        begin = source.index("    /* BC_ENG12_ATTN_RUNTIME_REFUSE:")
        end = source.index("    Model& m = g_model[rad_slot(c)];", begin)
        guard = source[begin:end]
        cpp = """#include <cstdio>
#include <string>
struct RadBatch { const int* spec_parent; };
struct RadCtx { std::string failure; };
void rad_step_fail(RadCtx* c, const char* msg) { c->failure = msg; }
int updates = 0;
void step(RadCtx* c, const RadBatch* batch) {
""" + guard + """    ++updates;
}
int main() {
    int parent[] = {-1, 0, 0};
    RadCtx a{}, b{};
    RadBatch tree{parent}, line{nullptr};
    step(&a, &tree);
    std::printf("%d %d %d ", updates, !a.failure.empty(), a.failure.find("not admitted") != std::string::npos);
    step(&b, &line);
    std::printf("%d %d\\n", updates, b.failure.empty());
}
"""
        unit = root / "guard.cpp"
        exe = root / "guard"
        unit.write_text(cpp)
        compiled = subprocess.run([shutil.which("g++") or shutil.which("clang++"),
                                   "-std=c++17", "-Wall", "-Wextra", "-Werror",
                                   str(unit), "-o", str(exe)],
                                  text=True, capture_output=True)
        self.assertEqual(compiled.returncode, 0, compiled.stderr)
        result = subprocess.run([str(exe)], text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "0 1 1 1 1")


if __name__ == "__main__":
    unittest.main()
