"""rad0098 applies on top of rad0016 and refuses source drift; the composed fleet source still compiles."""
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import tomllib
import unittest

from bigcherry.patcher import apply_all
from bigcherry.patch.pinned_source import pinned_checkout

ROOT = Path(__file__).resolve().parents[3]
NAME = 'rad0098_explicit_rank_arch'
PACKAGE = ROOT / 'engines/radiance/patches' / NAME


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'engines/radiance/patches' / name / 'patch.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod = load(NAME)
rank = load('rad0016_vtp14_rank_code_selection')
FLEET = 'core/fleet/fleet.cpp'


class ExplicitRankArchTests(unittest.TestCase):
    def fixture(self, with_rank=True):
        temp = tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR'))
        self.addCleanup(temp.cleanup)
        root = Path(temp.name) / 'tree'
        shutil.copytree(pinned_checkout('radiance'), root)
        if with_rank:
            self.assertTrue(all(r.ok for r in apply_all(rank.PATCHES, root)))
        return root

    def test_apply_then_byte_identical_replay(self):
        root = self.fixture()
        first = apply_all(mod.PATCHES, root)
        self.assertTrue(all(r.ok for r in first), first)
        self.assertEqual([e.status for r in first for e in r.results], ['applied'] * 5)
        before = (root / FLEET).read_bytes()
        second = apply_all(mod.PATCHES, root)
        self.assertTrue(all(e.status == 'already-applied' for r in second for e in r.results))
        self.assertEqual(before, (root / FLEET).read_bytes())

    def test_each_missing_or_duplicated_anchor_refuses_atomically(self):
        for edit in mod.PATCHES[0].edits:
            for duplicate in (False, True):
                with self.subTest(edit=edit.id, duplicate=duplicate):
                    root = self.fixture()
                    text = (root / FLEET).read_text()
                    anchor = re.search(edit.anchor, text).group()
                    (root / FLEET).write_text(text.replace(anchor, anchor + '\n' + anchor if duplicate else '/* gone */', 1))
                    before = (root / FLEET).read_bytes()
                    results = apply_all(mod.PATCHES, root)
                    self.assertTrue(any(not r.ok for r in results), results)
                    self.assertEqual(before, (root / FLEET).read_bytes())

    def test_drifted_output_refuses_without_reinserting(self):
        for edit in mod.PATCHES[0].edits:
            with self.subTest(edit=edit.id):
                root = self.fixture()
                self.assertTrue(all(r.ok for r in apply_all(mod.PATCHES, root)))
                text = (root / FLEET).read_text()
                altered = edit.text[:-1] + 'DRIFT' + edit.text[-1:]
                (root / FLEET).write_text(text.replace(edit.text, altered, 1))
                before = (root / FLEET).read_bytes()
                results = apply_all(mod.PATCHES, root)
                self.assertTrue(any(not r.ok for r in results), results)
                self.assertEqual(before, (root / FLEET).read_bytes())

    def test_all_four_sites_pass_the_model_config_and_stock_partition_remains(self):
        root = self.fixture()
        apply_all(mod.PATCHES, root)
        text = (root / FLEET).read_text()
        self.assertEqual(len(re.findall(r'group_by_arch\((?:may|avail|cards_of\(m\)), ', text)), 4)
        self.assertEqual(len(re.findall(r'group_by_arch\((?:may|avail|cards_of\(m\))\)', text)), 0)
        self.assertIn('if (cfg.rank_devices.empty()) return group_by_arch(cards);', text)

    def test_needs_rank_selection_and_declares_it(self):
        meta = tomllib.loads((PACKAGE / 'patch.toml').read_text())
        self.assertEqual(meta['requires'], ['rad0016_vtp14_rank_code_selection'])
        root = self.fixture(with_rank=False)
        self.assertTrue(all(r.ok for r in apply_all(mod.PATCHES, root)))   # applies, but the field is missing:
        self.assertNotIn('rank_devices', (root / 'core/rad_core.h').read_text())

    @unittest.skipUnless(shutil.which('g++-14') or shutil.which('g++'), 'no C++ compiler')
    def test_composed_fleet_source_compiles(self):
        root = self.fixture()
        apply_all(mod.PATCHES, root)
        cxx = shutil.which('g++-14') or shutil.which('g++')
        done = subprocess.run([cxx, '-std=gnu++20', '-fsyntax-only', '-DRAD_VERSION="t"', '-Icore', '-Iabi', '-Ivendor/yyjson',
                               '-I.', FLEET], cwd=root, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])


if __name__ == '__main__':
    unittest.main()
