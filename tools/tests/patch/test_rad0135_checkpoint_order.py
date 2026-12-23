"""rad0135 on the source it is composed onto: every edit changes the file. An edit whose guard another edit already satisfied
is reported "already-applied" and silently left out (#3610)."""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).parent))
from _vtp_promotion_support import apply_all, load_patch_files
from bigcherry.core import engines
from bigcherry.patch import compose_check
from test_vtp14_n1_rank_code_selection import radiance_checkout


class CheckpointOrderPatch(unittest.TestCase):
    def test_every_edit_is_applied(self):
        source = radiance_checkout()
        if not source:
            self.skipTest("set RADIANCE_SRC")
        production = engines.load(ROOT, "radiance").promotion_source
        base = [i for i in compose_check.production_ids("radiance", production) if i != "rad0135_checkpoint_cost_order"]   # also once promoted
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "tree"
            compose_check.materialize_tree("radiance", base, root, vendor_root=source)
            results = apply_all(load_patch_files("rad0135_checkpoint_cost_order"), root)
        edits = [(e.edit_id, e.status) for f in results for e in f.results]
        self.assertTrue(all(f.ok for f in results), results)
        self.assertEqual([x for x in edits if x[1] != "applied"], [])
        self.assertEqual(len(edits), 26)


if __name__ == "__main__":
    unittest.main()
