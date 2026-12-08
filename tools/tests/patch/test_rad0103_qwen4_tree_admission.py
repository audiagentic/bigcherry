"""ENG12 card-free pinned-source application and compiled admission contract."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

from bigcherry.patcher import apply_all
from bigcherry.patch.pinned_source import pinned_checkout

REPO = Path(__file__).resolve().parents[3]
NAME = "rad0103_qwen4_tree_admission"
FILE = "arch/qwen4exp_fp8/qwen4exp_fp8.cpp"
spec = importlib.util.spec_from_file_location(NAME, REPO / "engines/radiance/patches" / NAME / "patch.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class Qwen4TreeAdmissionTests(unittest.TestCase):
    def fixture(self):
        tmp = tempfile.TemporaryDirectory(dir=os.getenv("TMPDIR"))
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        dst = root / FILE
        dst.parent.mkdir(parents=True)
        shutil.copyfile(pinned_checkout("radiance") / FILE, dst)
        return root

    def test_experiment_only_default_off(self):
        import tomllib

        with (REPO / "engines/radiance/recipes.toml").open("rb") as fh:
            recipes = tomllib.load(fh)
        self.assertEqual(
            recipes["experiment"]["qwen4-tree-admission"]["patches"], [NAME]
        )
        self.assertNotIn(NAME, recipes["patch-set"]["serving-core"]["patches"])
        for name, source in recipes["source"].items():
            self.assertNotIn("qwen4-tree-admission", source.get("patch-sets", []), name)

    def test_pinned_apply_replay_and_anchor_refusal(self):
        root = self.fixture()
        runs = apply_all(mod.PATCHES, root)
        self.assertEqual([e.status for r in runs for e in r.results], ["applied"])
        source = (root / FILE).read_text()
        self.assertEqual(source.count("BC_ENG12_TREE_ADMISSION_BEGIN"), 1)
        self.assertEqual([e.status for r in apply_all(mod.PATCHES, root) for e in r.results],
                         ["already-applied"])
        self.assertEqual(source, (root / FILE).read_text())

        for replacement in ("// moved declaration", mod.BEFORE + mod.BEFORE):
            with self.subTest(replacement=replacement[:12]):
                root = self.fixture()
                path = root / FILE
                original = path.read_text()
                target = original.replace(mod.BEFORE, replacement, 1)
                self.assertNotEqual(original, target, "source anchor must be present on the pin")
                path.write_text(target)
                failures = apply_all(mod.PATCHES, root)
                self.assertTrue(any(not r.ok for r in failures))
                self.assertEqual(target, path.read_text(), "an anchor failure must be atomic")

    @unittest.skipUnless(shutil.which("g++") or shutil.which("clang++"), "host compiler not installed")
    def test_exact_cpp_guard_refuses_tree_and_preserves_linear_cases(self):
        root = self.fixture()
        apply_all(mod.PATCHES, root)
        source = (root / FILE).read_text()
        begin = source.index("    const char* tree_arch = ")
        end = source.index("    /* BC_ENG12_TREE_ADMISSION_END */", begin)
        guard = source[begin:end]
        code = """#include <cstdio>
#include <cstring>
struct RadModelMeta { const char* draft; long long block; };
struct RadBuildCtx { int max_spec; int draft_tree; };
enum { RAD_OK = 0, RAD_E_UNSUPPORTED = -7 };
const char* rad_meta_gets(const RadModelMeta* m, const char*, const char*) { return m->draft; }
long long rad_meta_geti(const RadModelMeta* m, const char*, long long) { return m->block; }
int check(const RadModelMeta* meta, const RadBuildCtx* ctx) {
""" + guard + """
    return RAD_OK;
}
int main() {
    RadModelMeta draft{"DFlash2", 8}, mtp{"", 0};
    RadBuildCtx ordinary3{3, 0}, ordinary7{7, 0};
    RadBuildCtx explicit_tree{7, 1}, wider{8, 0}, mtp_tree{3, 1}, no_draft{0, 0};
    std::printf("%d %d %d %d %d %d\\n",
        check(&draft, &ordinary3), check(&draft, &ordinary7),
        check(&draft, &explicit_tree), check(&draft, &wider),
        check(&mtp, &mtp_tree), check(&mtp, &no_draft));
}
"""
        cpp = root / "admission.cpp"
        cpp.write_text(code)
        exe = root / "admission"
        build = subprocess.run([shutil.which("g++") or shutil.which("clang++"),
                                "-std=c++17", str(cpp), "-o", str(exe)],
                               text=True, capture_output=True)
        self.assertEqual(build.returncode, 0, build.stderr)
        run = subprocess.run([str(exe)], text=True, capture_output=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout.strip(), "0 0 -7 -7 -7 0")
        self.assertEqual(run.stderr.count("native tree verification is unsupported"), 3)


if __name__ == "__main__":
    unittest.main()
