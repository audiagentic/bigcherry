"""rad0100 applies and refuses drift; the bump guard: every fused fold the DFlash2 block asks for has a fused row in the pinned tables."""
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

ROOT = Path(__file__).resolve().parents[3]
NAME = 'rad0100_dflash2_fold_kv_rows'
spec = importlib.util.spec_from_file_location(NAME, ROOT / 'engines/radiance/patches' / NAME / 'patch.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
HEADER = 'arch/common/rad_block_dflash2.h'
CXX = shutil.which('g++-14') or shutil.which('g++')
KV_DTYPES = ('bf16', 'i8', 'fp8_e4m3')   # the cache dtypes the pinned fused rows and our configs name
HEAD_DIMS = (64, 96, 128, 192, 256, 384, 512)


def fused_rows(source: Path):
    """(row name, predicate over head_dim and kv_dtype) for each qkv_norm_rope_kv_store row of libgeneric, from its constraint tables."""
    text = (source / 'libgeneric/gen_rows.cpp').read_text()
    tables = {m.group(1): m.group(2) for m in re.finditer(r'static const RadConstraint (\w+)\[\] = \{(.*?)\n\};', text, re.S)}
    rows = []
    for m in re.finditer(r'ROW_DEV_NOTUNE\("(qkv_norm_rope_kv_store\w*)",\s*"qkv_norm_rope_kv_store".*?GEN_PRIO_ONLY,\s*(\w+),', text, re.S):
        body = tables[m.group(2)]
        checks = []
        for c in re.finditer(r'C_(EQ|GE|LE|DIV|IN)\("(head_dim|kv_dtype)",\s*("[^"]*"|\d+)\)', body):
            checks.append((c.group(1), c.group(2), c.group(3).strip('"')))
        rows.append((m.group(1), checks))
    return rows


def serves(checks, head_dim, kv):
    for op, field, value in checks:
        if field == 'head_dim':
            n = int(value)
            if not {'EQ': head_dim == n, 'GE': head_dim >= n, 'LE': head_dim <= n, 'DIV': head_dim % n == 0}[op]:
                return False
        elif op == 'IN' and kv not in value.split():
            return False
    return True


class DFlash2FoldTests(unittest.TestCase):
    def fixture(self):
        temp = tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR'))
        self.addCleanup(temp.cleanup)
        root = Path(temp.name) / 'tree'
        shutil.copytree(pinned_checkout('radiance'), root)
        return root

    def test_apply_replay_and_drift(self):
        root = self.fixture()
        edit = mod.PATCHES[0].edits[0]
        first = apply_all(mod.PATCHES, root)
        self.assertEqual([e.status for r in first for e in r.results], ['applied'])
        before = (root / HEADER).read_bytes()
        self.assertTrue(all(e.status == 'already-applied' for r in apply_all(mod.PATCHES, root) for e in r.results))
        self.assertEqual(before, (root / HEADER).read_bytes())
        for how in ('missing', 'duplicate', 'drift'):
            with self.subTest(how=how):
                root = self.fixture()
                text = (root / HEADER).read_text()
                if how == 'drift':
                    apply_all(mod.PATCHES, root)
                    text = (root / HEADER).read_text()
                    (root / HEADER).write_text(text.replace(edit.text, edit.text.replace('"i8"', '"i9"'), 1))
                else:
                    anchor = re.search(edit.anchor, text).group()
                    (root / HEADER).write_text(text.replace(anchor, anchor + anchor if how == 'duplicate' else '/* gone */', 1))
                before = (root / HEADER).read_bytes()
                self.assertTrue(any(not r.ok for r in apply_all(mod.PATCHES, root)))
                self.assertEqual(before, (root / HEADER).read_bytes())

    @unittest.skipUnless(CXX, 'no C++ compiler')
    def test_every_fold_the_dflash2_block_asks_for_has_a_fused_row(self):
        """Bump guard. Evaluates the composed fold_shape expression over head dims and KV dtypes and requires a fused
        qkv_norm_rope_kv_store row in the pinned tables for each shape that folds. Unpatched 2.6.0 fails at head_dim 128 with
        fp8_e4m3 (the Gate E qwen27b-tp3-q8 refusal); a new upstream fold shape without a row fails the next bump here."""
        for patched in (False, True):
            root = self.fixture()
            if patched:
                apply_all(mod.PATCHES, root)
            text = (root / HEADER).read_text()
            expr = re.search(r'const bool fold_shape = (.*?);\n', text, re.S).group(1)
            harness = ('#include <cstring>\n#include <cstdio>\n#include <initializer_list>\nstruct G { int head_dim; const char* dtype; const char* kv_dtype; };\n'
                       'int main() { const char* kvs[] = {"bf16", "i8", "fp8_e4m3"};\n'
                       ' for (int hd : {%s}) for (const char* kv : kvs) { G g{hd, "bf16", kv};\n'
                       '  if (%s) std::printf("%%d %%s\\n", hd, kv); } }\n') % (','.join(map(str, HEAD_DIMS)), expr)
            src = root / 'h.cpp'
            src.write_text(harness)
            built = subprocess.run([CXX, '-std=gnu++20', str(src), '-o', str(root / 'h')], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr[-800:])
            folds = [(int(a), b) for a, b in (ln.split() for ln in subprocess.run([str(root / 'h')], capture_output=True, text=True).stdout.splitlines())]
            rows = fused_rows(root)
            self.assertEqual(sorted(n for n, _ in rows),
                             ['qkv_norm_rope_kv_store_bf16', 'qkv_norm_rope_kv_store_fp8', 'qkv_norm_rope_kv_store_h128_bf16',
                              'qkv_norm_rope_kv_store_i8'], 'the fused row set changed: review the fold shapes')
            missing = [(hd, kv) for hd, kv in folds if not any(serves(c, hd, kv) for _, c in rows)]
            if patched:
                self.assertEqual(missing, [])
                self.assertIn((128, 'bf16'), folds)
                self.assertNotIn((128, 'fp8_e4m3'), folds)
            else:
                self.assertEqual(missing, [(128, 'fp8_e4m3')])   # the 2.6.0 start refusal, reproduced card-free


if __name__ == '__main__':
    unittest.main()
