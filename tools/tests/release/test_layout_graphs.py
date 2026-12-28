"""Every packed layout with libr3 (or its successor) in its kernel list has a recorded graph in layouts/radiance/graphs.json.

No built library is needed, so the layout check runs this: a layout change starts no engine build (RSC52), and without it a new layout first
fails the libr3d-bc component test on the next pull request that does build.
"""
import json
import unittest

from tools.tests.release import built_rows as cov
from tools.tests.release import shipped_graph_selections as sel

SWAPPED = {"libr3", "libr3d-bc"}


class RecordedGraphs(unittest.TestCase):
    def test_every_layout_with_libr3_has_a_recorded_graph(self):
        lists = {name for name, cfg in cov.shipped_configs().items() if SWAPPED & set(cfg["kernels"])}
        graphs = set(json.loads(sel.FIXTURE.read_text(encoding="utf-8")))
        self.assertEqual((sorted(lists - graphs), sorted(graphs - lists)), ([], []),
                         "(layouts without a graph, graphs without a layout); record one with shipped_graph_selections.py")


if __name__ == "__main__":
    unittest.main()
