"""RUM02: the owned KV row registry has one upstream attachment, which fails closed."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _vtp_promotion_support import CANDIDATE_COMMIT, load_patch_files
from bigcherry.patcher import apply_all
from test_vtp14_n1_rank_code_selection import radiance_checkout

PACKAGES = (
    "rad0049_qwen4exp_e4m3_kv",
    "rad0051_b16_kv_kernels",
    "rad0052_b16_kv_geometries",
    "rad0053_v4_kv_layouts",
)
ROWS = "libr4d/r4d_rows.cpp"
OWNED = "libr4d/bc_kv_rows.h"


class KvRowHelperTest(unittest.TestCase):
    def test_only_one_upstream_kv_attachment_and_explicit_shared_owner(self):
        for name in PACKAGES:
            file_patches = load_patch_files(name)
            source = [fp for fp in file_patches if fp.path == ROWS]
            if name == PACKAGES[0]:
                self.assertEqual(len(source), 1)
                self.assertEqual(len(source[0].edits), 1)
                self.assertEqual(source[0].edits[0].id, "bc-kv-row-registry-hook")
                created = [fp for fp in file_patches if fp.path == OWNED]
                self.assertEqual(len(created), 1)
                self.assertTrue(created[0].create)
            else:
                self.assertEqual(source, [], name)
                table = [fp for fp in file_patches if fp.path == OWNED]
                self.assertEqual(len(table), 1)
                self.assertFalse(table[0].create)

    def test_hook_refuses_missing_or_ambiguous_upstream_anchor(self):
        import tempfile

        checkout = radiance_checkout()
        if checkout is None:
            self.skipTest("Radiance frozen source not available")
        hook = next(p for p in load_patch_files(PACKAGES[0]) if p.path == ROWS)
        pin = CANDIDATE_COMMIT
        source = subprocess.check_output(
            ["git", "-C", str(checkout), "show", f"{pin}:{ROWS}"], text=True
        )
        anchor = "static const RadKernelInfo kKernels[] = {"
        self.assertEqual(source.count(anchor), 1)
        for corrupted in (
            source.replace(anchor, "static const RadKernelInfo kOther[] = {"),
            source + "\n" + anchor + "\n};\n",
        ):
            with (
                self.subTest(mode="missing" if anchor not in corrupted else "ambiguous"),
                tempfile.TemporaryDirectory() as temp,
            ):
                root = Path(temp)
                (root / "libr4d").mkdir()
                target = root / ROWS
                target.write_text(corrupted)
                outcome = apply_all([hook], root)
                self.assertFalse(all(result.ok for result in outcome), outcome)
                self.assertEqual(target.read_text(), corrupted)


if __name__ == "__main__":
    unittest.main()
