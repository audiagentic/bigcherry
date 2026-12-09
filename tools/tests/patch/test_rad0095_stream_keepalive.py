"""Native keepalive package applies atomically and refuses source drift."""
import importlib.util
import os
from pathlib import Path
import re
import tempfile
import tomllib
import unittest

from bigcherry.patcher import apply_all
from bigcherry.patch.pinned_source import pinned_checkout

ROOT = Path(__file__).resolve().parents[3]
NAME = 'rad0095_stream_keepalive'
PACKAGE = ROOT / 'engines/radiance/patches' / NAME
spec = importlib.util.spec_from_file_location(NAME, PACKAGE / 'patch.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class StreamKeepalivePatchTests(unittest.TestCase):
    def fixture(self):
        temp = tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR'))
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        checkout = pinned_checkout('radiance')
        for patch in mod.PATCHES:
            if patch.create:
                continue
            target = root / patch.path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((checkout / patch.path).read_bytes())
        return root

    def snapshot(self, root):
        return {p.path: (root / p.path).read_bytes() if (root / p.path).exists() else None for p in mod.PATCHES}

    def test_apply_then_byte_identical_replay(self):
        root = self.fixture()
        first = apply_all(mod.PATCHES, root)
        self.assertTrue(all(r.ok for r in first), first)
        self.assertTrue(all(e.status == 'applied' for r in first for e in r.results))
        before = self.snapshot(root)
        second = apply_all(mod.PATCHES, root)
        self.assertTrue(all(r.ok for r in second), second)
        self.assertTrue(all(e.status == 'already-applied' for r in second for e in r.results))
        self.assertEqual(before, self.snapshot(root))

    def test_each_missing_or_ambiguous_anchor_refuses_atomically(self):
        for patch in mod.PATCHES:
            if patch.create:
                continue
            for edit in patch.edits:
                for duplicate in (False, True):
                    with self.subTest(path=patch.path, edit=edit.id, duplicate=duplicate):
                        root = self.fixture()
                        path = root / patch.path
                        text = path.read_text()
                        anchor = re.search(edit.anchor, text).group()
                        changed = text.replace(anchor, anchor + '\n' + anchor if duplicate else '/* anchor removed */', 1)
                        path.write_text(changed)
                        before = self.snapshot(root)
                        results = apply_all(mod.PATCHES, root)
                        self.assertTrue(any(not r.ok for r in results), results)
                        self.assertEqual(before, self.snapshot(root))

    def test_partial_applied_output_refuses_without_reinserting(self):
        for patch in mod.PATCHES:
            if patch.create:
                continue
            for edit in patch.edits:
                with self.subTest(path=patch.path, edit=edit.id):
                    root = self.fixture()
                    self.assertTrue(all(r.ok for r in apply_all(mod.PATCHES, root)))
                    path = root / patch.path
                    text = path.read_text()
                    replacement = edit.text
                    # Alter the exact output, retaining the recognizable inserted construct.
                    altered = replacement[:-1] + 'DRIFT' + replacement[-1:]
                    self.assertNotEqual(altered, replacement)
                    path.write_text(text.replace(replacement, altered, 1))
                    before = self.snapshot(root)
                    results = apply_all(mod.PATCHES, root)
                    self.assertTrue(any(not r.ok for r in results), results)
                    self.assertEqual(before, self.snapshot(root))

    def test_created_test_collision_and_wrong_guard_refused(self):
        for text in ('int unrelated;\n', mod.SOURCE + '\n// appended\n', mod.SOURCE.replace('test_interval_ms = 5', 'test_interval_ms = 6')):
            root = self.fixture()
            path = root / 'tests/stream_keepalive_test.cpp'
            path.write_text(text)
            before = self.snapshot(root)
            results = apply_all(mod.PATCHES, root)
            self.assertTrue(any(not r.ok for r in results), results)
            self.assertEqual(before, self.snapshot(root))

    def test_experimental_membership_and_named_native_default(self):
        self.assertFalse(any(p.path == 'core/server/front.cpp' for p in mod.PATCHES))
        meta = tomllib.loads((PACKAGE / 'patch.toml').read_text())
        self.assertEqual(meta['state'], 'untested')
        self.assertEqual(meta['requires'], [])
        recipes = tomllib.loads((ROOT / 'engines/radiance/recipes.toml').read_text())
        uses = [(kind, name) for kind in ('patch-set', 'experiment')
                for name, block in recipes[kind].items() if NAME in block.get('patches', [])]
        self.assertEqual(uses, [('experiment', 'stream-keepalive')])
        root = self.fixture()
        self.assertTrue(all(r.ok for r in apply_all(mod.PATCHES, root)))
        self.assertIn('RAD_SCHEDULER_KEEPALIVE_MS = 10000', (root / 'core/rad_core.h').read_text())
        self.assertIn('model.cfg.keepalive_ms = fc.keepalive_ms', (root / 'core/fleet/config.cpp').read_text())
        self.assertIn('o.keepalive_ms = cfg_.keepalive_ms', (root / 'core/engine_server.cpp').read_text())


if __name__ == '__main__':
    unittest.main()
