"""Fail-closed mechanics for the experimental native F1 host test."""
import importlib.util
from pathlib import Path
import tempfile
import tomllib
import unittest

from bigcherry.patcher import apply_all
from bigcherry.patch.pinned_source import pinned_checkout

ROOT = Path(__file__).resolve().parents[3]
NAME = 'rad0094_f1c_iq8r_host_test'
PACKAGE = ROOT / 'engines/radiance/patches' / NAME
spec = importlib.util.spec_from_file_location(NAME, PACKAGE / 'patch.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class F1PatchTest(unittest.TestCase):
    def fixture(self, text=None):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / 'tests').mkdir()
        if text is None:
            text = (pinned_checkout('radiance') / 'tests/CMakeLists.txt').read_text()
        (root / 'tests/CMakeLists.txt').write_text(text)
        return root

    def test_pristine_apply_and_byte_identical_replay(self):
        root = self.fixture()
        first = apply_all(mod.PATCHES, root)
        self.assertTrue(all(r.ok for r in first), first)
        self.assertTrue(all(e.status == 'applied' for r in first for e in r.results))
        paths = [root / p.path for p in mod.PATCHES]
        before = [p.read_bytes() for p in paths]
        self.assertEqual(before[0], (PACKAGE / 'f1c_iq8r_test.cpp.src').read_bytes())
        self.assertEqual((root / 'tests/CMakeLists.txt').read_text().count(mod.AFTER), 1)
        second = apply_all(mod.PATCHES, root)
        self.assertTrue(all(r.ok for r in second), second)
        self.assertTrue(all(e.status == 'already-applied' for r in second for e in r.results))
        self.assertEqual(before, [p.read_bytes() for p in paths])

    def test_compose_with_existing_native_test_targets(self):
        for suffix in (" f2_selected_load_test", " f1_native_routed_test",
                       " f2_selected_load_test f1_native_routed_test"):
            with self.subTest(suffix=suffix):
                original = mod.BEFORE[:-1] + suffix + ")"
                root = self.fixture(original)
                first = apply_all(mod.PATCHES, root)
                self.assertTrue(all(r.ok for r in first), first)
                self.assertEqual((root / "tests/CMakeLists.txt").read_text(), original + mod.APPEND)
                second = apply_all(mod.PATCHES, root)
                self.assertTrue(all(r.ok for r in second), second)
                self.assertTrue(all(e.status == "already-applied" for r in second for e in r.results))
                self.assertEqual((root / "tests/CMakeLists.txt").read_text(), original + mod.APPEND)

    def test_missing_and_duplicate_anchor_are_atomic(self):
        for text in ('set(RAD_TESTS_WHOLE_CORE changed)', mod.BEFORE + '\n' + mod.BEFORE):
            with self.subTest(text=text):
                root = self.fixture(text)
                result = apply_all(mod.PATCHES, root)
                self.assertTrue(any(not r.ok for r in result), result)
                self.assertFalse((root / mod.PATCHES[0].path).exists())
                self.assertEqual((root / 'tests/CMakeLists.txt').read_text(), text)

    def test_created_file_collision_and_wrong_guard_refused(self):
        for source in ('int unrelated;\n', mod.SOURCE + 'int appended;\n', mod.SOURCE.replace('constexpr int E = 4', 'constexpr int E = 5')):
            root = self.fixture(mod.BEFORE)
            target = root / mod.PATCHES[0].path
            target.write_text(source)
            results = apply_all(mod.PATCHES, root)
            self.assertTrue(any(not r.ok for r in results), results)
            self.assertEqual(target.read_text(), source)
            self.assertEqual((root / 'tests/CMakeLists.txt').read_text(), mod.BEFORE)

    def test_experiment_only_and_minimal_dependencies(self):
        metadata = tomllib.loads((PACKAGE / 'patch.toml').read_text())
        self.assertEqual(metadata['requires'], [])
        self.assertEqual(metadata['state'], 'untested')
        recipes = tomllib.loads((ROOT / 'engines/radiance/recipes.toml').read_text())
        memberships = [(kind, name) for kind in ('patch-set', 'experiment')
                       for name, block in recipes[kind].items() if NAME in block.get('patches', [])]
        self.assertEqual(memberships, [('experiment', 'f1c-iq8r-host')])
