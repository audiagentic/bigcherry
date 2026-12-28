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

ROOT = Path(__file__).resolve().parents[5]
NAME = Path(__file__).resolve().parents[1].name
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
        self.assertEqual([e.status for r in first for e in r.results], ['applied'] * 7)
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

    def test_all_five_sites_pass_the_model_config_and_stock_partition_remains(self):
        root = self.fixture()
        apply_all(mod.PATCHES, root)
        text = (root / FLEET).read_text()
        self.assertEqual(len(re.findall(r'group_by_arch\((?:may|avail|cards_of\(m\)), (?:m\.entry|e)\)', text)), 5)
        self.assertEqual(len(re.findall(r'group_by_arch\((?:may|avail|cards_of\(m\))\)', text)), 0)
        self.assertIn('if (e.cards.empty() && e.cfg.rank_devices.empty()) return group_by_arch(cards);', text)

    def test_needs_rank_selection_and_declares_it(self):
        meta = tomllib.loads((PACKAGE / 'patch.toml').read_text())
        self.assertEqual(meta['requires'], ['rad0016_vtp14_rank_code_selection'])
        root = self.fixture(with_rank=False)
        self.assertTrue(all(r.ok for r in apply_all(mod.PATCHES, root)))   # applies, but the field is missing:
        self.assertNotIn('rank_devices', (root / 'core/rad_core.h').read_text())

    def test_every_one_architecture_rule_in_the_pinned_core_is_accounted_for(self):
        """The bump guard: a mixed-architecture world (gfx1100 x2 + gfx1201, explicit ranks: qwen27b-tp3-q8, the production
        and the Qwen4 tp2 XTX+R9700 layouts) must stay admitted. Fleet admission needs cards, so this enumerates the sites
        of the rule in the pinned core instead. A new upstream refusal, or a new group_by_arch caller, fails the bump here
        rather than Gate E: add its anchor to rad0098 (or to rad0016's explicit-list admission) and to the table below."""
        core = pinned_checkout('radiance') / 'core'
        calls, refusals = {}, {}
        for path in sorted(core.rglob('*')):
            if path.suffix not in ('.cpp', '.h') or not path.is_file():
                continue
            rel = path.relative_to(core.parent).as_posix()
            text = path.read_text(errors='replace')
            hits = [m.group() for m in re.finditer(r'group_by_arch\([^)]*\)\)?', text)]
            if hits:
                calls[rel] = hits
            n = len(re.findall(r'of one GPU family', text))
            if n:
                refusals[rel] = n
        # The definition plus the five callers (choose, restore, room, reload, startup), all in the fleet; each has an edit in rad0098.
        self.assertEqual(list(calls), [FLEET], calls)
        self.assertEqual(sorted(calls[FLEET]), sorted([
            'group_by_arch(const std::vector<int>& cards)', 'group_by_arch(may)', 'group_by_arch(cards_of(m))',
            'group_by_arch(cards_of(m))', 'group_by_arch(avail))', 'group_by_arch(avail))']), calls[FLEET])
        # Mentions (2.9.0 words the rule as 'of one GPU family'): four in the fleet (the choose, reload and startup refusals and one comment; the restore and room sites have none) and the engine's own
        # device check, which rad0016's explicit rank list replaces before it runs (engine_bringup.cpp, rank-devices).
        self.assertEqual(refusals, {FLEET: 4, 'core/engine_bringup.cpp': 1}, refusals)
        root = self.fixture()
        apply_all(mod.PATCHES, root)
        patched = (root / FLEET).read_text()
        self.assertEqual(re.findall(r'group_by_arch\((?:may|avail|cards_of\(m\))\)', patched), [])
        bringup = (root / 'core/engine_bringup.cpp').read_text()
        self.assertLess(bringup.index('cfg_.rank_devices.empty()'), bringup.index('devices of one GPU family'))

    @unittest.skipUnless(shutil.which('g++-14') or shutil.which('g++'), 'no C++ compiler')
    def test_admitted_config_combinations(self):
        """Run the patch's own overload on the three config shapes. A TP group of 3 over cards 0,1 (gfx1100) and 2 (gfx1201):
        - neither cards: nor rank-devices given (the planner chooses): the stock one-architecture partition, so tp 3 is refused;
        - models.NAME.cards given: one group in the listed order, admitted;
        - rank-devices given: one group, admitted. Nothing here names a model, an architecture or a card type."""
        overload = mod.OVERLOAD
        harness = r'''
#include <cstdio>
#include <map>
#include <string>
#include <vector>
struct Cfg { std::vector<std::string> rank_devices; };
struct ModelEntry { std::vector<int> cards; Cfg cfg; };
struct Fleet {
    std::map<int, std::string> arch{{0, "a"}, {1, "a"}, {2, "b"}, {3, "b"}};
    std::vector<std::vector<int>> group_by_arch(const std::vector<int>& cards) const {
        std::vector<std::string> order; std::map<std::string, std::vector<int>> by;
        for (int c : cards) { const std::string a = arch.at(c); if (!by.count(a)) order.push_back(a); by[a].push_back(c); }
        std::vector<std::vector<int>> g; for (auto& a : order) g.push_back(by[a]); return g;
    }
''' + overload + r'''
};
static size_t widest(const std::vector<std::vector<int>>& g) { size_t m = 0; for (auto& x : g) m = x.size() > m ? x.size() : m; return m; }
int main() {
    Fleet f; const std::vector<int> cards{2, 0, 1};
    ModelEntry implicit_; ModelEntry listed; listed.cards = cards; ModelEntry ranked; ranked.cfg.rank_devices = {"x", "y", "z"};
    auto first = [&](const ModelEntry& e) { auto g = f.group_by_arch(cards, e); return g.empty() ? std::vector<int>{} : g.front(); };
    std::printf("%zu %zu %zu %zu\n", widest(f.group_by_arch(cards, implicit_)), widest(f.group_by_arch(cards, listed)),
                widest(f.group_by_arch(cards, ranked)), f.group_by_arch(std::vector<int>{}, listed).size());
    for (int c : first(listed)) std::printf("%d", c);
    std::printf("\n");
}
'''
        temp = tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR'))
        self.addCleanup(temp.cleanup)
        src = Path(temp.name) / 'h.cpp'
        src.write_text(harness)
        cxx = shutil.which('g++-14') or shutil.which('g++')
        built = subprocess.run([cxx, '-std=gnu++20', str(src), '-o', str(Path(temp.name) / 'h')], capture_output=True, text=True)
        self.assertEqual(built.returncode, 0, built.stderr[-1500:])
        out = subprocess.run([str(Path(temp.name) / 'h')], capture_output=True, text=True).stdout.split('\n')
        self.assertEqual(out[0], '2 3 3 0')   # implicit: widest arch group 2 (< tp 3, refused); cards: and rank-devices: 3
        self.assertEqual(out[1], '201')       # the listed order is kept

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
