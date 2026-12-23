"""KSR09 declaration coverage without opening containers or GPU devices."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from bigcherry.core.paths import REPO_ROOT
from bigcherry.engine_adapters.radiance_kernel_reach import declaration_digest, layouts

CONFIGS = REPO_ROOT / "engines/radiance/configs"


class KernelNeedsTests(unittest.TestCase):
    def test_all_ranks_and_candidates(self):
        inputs = layouts(CONFIGS)
        self.assertEqual({x.path for x in inputs}, set(CONFIGS.rglob("*.yaml")))
        self.assertEqual({x.source for x in inputs}, {"shipped", "candidate"})
        for layout in inputs:
            with self.subTest(path=layout.path):
                ranks = [i for card in set(layout.ranks) for i in layout.ranks_for(card)]
                self.assertCountEqual(ranks, range(len(layout.ranks)))

    def test_rank_order_helpers_and_digest(self):
        data = {
            "models": {"a": {"model": "a.rad", "tp": 3}},
            "server": {"kernels": "a,b"},
            "x-bigcherry": {
                "ranks": [{"arch": "a", "count": 2}, {"arch": "b", "count": 1}],
                "helpers": [{"arch": "a", "count": "all"}],
            },
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "a.yaml"
            path.write_text(yaml.safe_dump(data), encoding="utf-8")
            original = layouts(root)
            self.assertEqual(original[0].ranks_for("a"), (0, 1))
            self.assertEqual(original[0].ranks_for("b"), (2,))
            self.assertEqual(original[0].helpers_for("a"), ({"arch": "a", "count": "all"},))
            self.assertFalse(original[0].helpers_for("b"))
            digest = declaration_digest(original)
            data["server"]["port"] = 8080
            path.write_text(yaml.safe_dump(data), encoding="utf-8")
            self.assertEqual(declaration_digest(layouts(root, [path])), digest)
            data["server"]["kernels"] = "b,a"
            path.write_text(yaml.safe_dump(data), encoding="utf-8")
            self.assertNotEqual(declaration_digest(layouts(root)), digest)
            data["models"]["a"]["tp"] = 2
            path.write_text(yaml.safe_dump(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "rank count"):
                layouts(root)
