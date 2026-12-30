"""CPU oracle for routing invariants. No GPU, model or production files required."""
import math
import random
import struct
import tempfile
import unittest
from pathlib import Path

from placement import partition, plan, read_counts


class Placement(unittest.TestCase):
    def test_replay(self):
        rng = random.Random(29)
        for caps in ([256], [128, 128], [86, 86, 84]):
            for heat in ([1]*256, [100000]+[1]*255, list(range(256))):
                order = partition(heat, caps, [1]*len(caps))
                self.assertEqual(sorted(order), list(range(256)))
                self.assertEqual(order, partition(heat, caps, [1]*len(caps)))
                # Check the row permutation is applied to router and weight alike.
                weights = [[rng.randint(-127, 127) for _ in range(16)] for e in order]
                scales = [(e+1)/256 for e in range(256)]
                for step in range(40):
                    scores = rng.sample(range(1024), 256)
                    x = [rng.randint(-127, 127) for _ in range(16)]
                    def product(e):
                        return sum(a*b for a,b in zip(x, weights[e])) * scales[e]
                    def pick(ids):
                        return sorted(ids, key=lambda e: -scores[e])[:8]
                    target = pick(range(256))
                    labels = sorted(range(256), key=lambda j: -scores[order[j]])[:8]
                    self.assertEqual(target, [order[j] for j in labels])
                    selected = []
                    pieces = []
                    start = 0
                    for n in caps:
                        local = [order[j] for j in labels if start <= j < start+n]
                        selected.extend(local)
                        pieces.append(sum(product(e)*scores[e] for e in local))
                        start += n
                    self.assertCountEqual(target, selected)
                    self.assertEqual(math.fsum(pieces), sum(product(e)*scores[e] for e in target))

    def test_bad_inputs(self):
        for caps in ([127, 129], [100], [128, 0, 128], [2, 254]):
            with self.assertRaises(ValueError):
                plan(caps, [1]*len(caps))
        for speeds in ([], [0], [-1]):
            with self.assertRaises(ValueError):
                plan([256], speeds)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/"capture"
            for content in (b"", bytes(131072), (struct.pack("<I",1)*128 + bytes(512))*40 + bytes(88*1024)):
                p.write_bytes(content)
                with self.assertRaises(ValueError):
                    read_counts(p)
            p.write_bytes(struct.pack("<I",1)*256*40 + bytes(88*1024))
            self.assertEqual(len(plan([128,128], [1,1], p)), 40)


if __name__ == "__main__":
    unittest.main()
