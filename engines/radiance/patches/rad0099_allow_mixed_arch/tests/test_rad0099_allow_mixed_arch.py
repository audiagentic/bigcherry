"""rad0099 (--allow-mixed-arch) applies after rad0016 and rad0098, refuses source drift, compiles, and admits the stated configs."""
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
from bigcherry.source.pinned_tree import copy_writable
from bigcherry.patch.pinned_source import pinned_checkout

ROOT = Path(__file__).resolve().parents[5]
NAME = Path(__file__).resolve().parents[1].name
PACKAGE = ROOT / 'engines/radiance/patches' / NAME
CXX = shutil.which('g++-14') or shutil.which('g++')


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'engines/radiance/patches' / name / 'patch.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod = load(NAME)
BASE = [load('rad0016_vtp14_rank_code_selection'), load('rad0098_explicit_rank_arch')]
EDITS = [(p.path, e) for p in mod.PATCHES for e in p.edits]


class AllowMixedArchTests(unittest.TestCase):
    def fixture(self, base=True):
        temp = tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR'))
        self.addCleanup(temp.cleanup)
        root = Path(temp.name) / 'tree'
        shutil.copytree(pinned_checkout('radiance'), root, copy_function=copy_writable)
        if base:
            for m in BASE:
                self.assertTrue(all(r.ok for r in apply_all(m.PATCHES, root)))
        return root

    def test_requires_and_apply_then_replay(self):
        meta = tomllib.loads((PACKAGE / 'patch.toml').read_text())
        self.assertEqual(meta['requires'], ['rad0016_vtp14_rank_code_selection', 'rad0098_explicit_rank_arch'])
        root = self.fixture()
        first = apply_all(mod.PATCHES, root)
        self.assertTrue(all(r.ok for r in first), first)
        self.assertEqual([e.status for r in first for e in r.results], ['applied'] * 4)
        before = {p.path: (root / p.path).read_bytes() for p in mod.PATCHES}
        second = apply_all(mod.PATCHES, root)
        self.assertTrue(all(e.status == 'already-applied' for r in second for e in r.results))
        self.assertEqual(before, {p.path: (root / p.path).read_bytes() for p in mod.PATCHES})

    def test_without_rad0098_it_fails_closed(self):
        root = self.fixture(base=False)
        self.assertTrue(all(r.ok for r in apply_all(BASE[0].PATCHES, root)))
        before = (root / 'core/fleet/fleet.cpp').read_bytes()
        results = apply_all(mod.PATCHES, root)
        self.assertTrue(any(not r.ok for r in results), results)
        self.assertEqual(before, (root / 'core/fleet/fleet.cpp').read_bytes())

    def test_missing_duplicated_or_drifted_anchor_refuses_atomically(self):
        for path, edit in EDITS:
            for how in ('missing', 'duplicate', 'drift'):
                with self.subTest(edit=edit.id, how=how):
                    root = self.fixture()
                    target = root / path
                    if how == 'drift':
                        self.assertTrue(all(r.ok for r in apply_all(mod.PATCHES, root)))
                        text = target.read_text()
                        altered = edit.text[:-1] + 'DRIFT' + edit.text[-1:]
                        target.write_text(text.replace(edit.text, altered, 1))
                    else:
                        text = target.read_text()
                        anchor = re.search(edit.anchor, text).group()
                        target.write_text(text.replace(anchor, anchor + '\n' + anchor if how == 'duplicate' else '/* gone */', 1))
                    before = {p.path: (root / p.path).read_bytes() for p in mod.PATCHES}
                    results = apply_all(mod.PATCHES, root)
                    self.assertTrue(any(not r.ok for r in results), results)
                    self.assertEqual(before, {p.path: (root / p.path).read_bytes() for p in mod.PATCHES})

    @unittest.skipUnless(CXX, 'no C++ compiler')
    def test_composed_sources_compile_and_the_option_is_off_by_default(self):
        root = self.fixture()
        apply_all(mod.PATCHES, root)
        self.assertIn('bool allow_mixed_arch = false;', (root / 'core/rad_core.h').read_text())
        for source in ('core/fleet/fleet.cpp', 'core/config.cpp'):
            done = subprocess.run([CXX, '-std=gnu++20', '-fsyntax-only', '-DRAD_VERSION="t"', '-DRAD_DEFAULT_HOME="t"', '-Icore',
                                   '-Iabi', '-Ivendor/yyjson', '-I.', source], cwd=root, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, source + ': ' + done.stderr[-1500:])

    @unittest.skipUnless(CXX, 'no C++ compiler')
    def test_admitted_config_combinations(self):
        """Runs the composed grouping code on every shape of a tp 3 model over cards 2, 0, 1 (cards 0 and 1 one architecture,
        card 2 another). Admitted means one group holding all three, in the given order; refused means the stock partition,
        whose widest group (2) is smaller than tp. Nothing names a model, an architecture or a card type.
          neither cards:, rank-devices nor allow-mixed-arch -> refused
          cards: given                                       -> admitted
          rank-devices given                                 -> admitted
          allow-mixed-arch on (the planner chooses)          -> admitted"""
        root = self.fixture()
        apply_all(mod.PATCHES, root)
        text = (root / 'core/fleet/fleet.cpp').read_text()
        start = text.index('    /* BigCherry rad0098:')
        end = text.index('    std::vector<CardRoom> rooms();')
        overload = text[start:end]
        harness = r'''
#include <cstdio>
#include <map>
#include <string>
#include <vector>
struct Cfg { std::vector<std::string> rank_devices; bool allow_mixed_arch = false; };
struct ModelEntry { std::vector<int> cards; Cfg cfg; };
struct Fleet {
    std::map<int, std::string> arch{{0, "a"}, {1, "a"}, {2, "b"}};
    std::vector<std::vector<int>> group_by_arch(const std::vector<int>& cards) const {
        std::vector<std::string> order; std::map<std::string, std::vector<int>> by;
        for (int c : cards) { const std::string a = arch.at(c); if (!by.count(a)) order.push_back(a); by[a].push_back(c); }
        std::vector<std::vector<int>> g; for (auto& a : order) g.push_back(by[a]); return g;
    }
''' + overload + r'''
};
int main() {
    Fleet f; const std::vector<int> cards{2, 0, 1};
    ModelEntry none, listed, ranked, mixed;
    listed.cards = cards; ranked.cfg.rank_devices = {"x", "y", "z"}; mixed.cfg.allow_mixed_arch = true;
    for (const ModelEntry* e : {&none, &listed, &ranked, &mixed}) {
        auto g = f.group_by_arch(cards, *e);
        size_t widest = 0; for (auto& x : g) widest = x.size() > widest ? x.size() : widest;
        std::printf("%zu ", widest);
        if (e != &none) { for (int c : g.front()) std::printf("%d", c); }
        std::printf("\n");
    }
}
'''
        temp = tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR'))
        self.addCleanup(temp.cleanup)
        src = Path(temp.name) / 'h.cpp'
        src.write_text(harness)
        built = subprocess.run([CXX, '-std=gnu++20', str(src), '-o', str(Path(temp.name) / 'h')], capture_output=True, text=True)
        self.assertEqual(built.returncode, 0, built.stderr[-1500:])
        out = subprocess.run([str(Path(temp.name) / 'h')], capture_output=True, text=True).stdout.splitlines()
        self.assertEqual(out, ['2 ', '3 201', '3 201', '3 201'])


if __name__ == '__main__':
    unittest.main()
