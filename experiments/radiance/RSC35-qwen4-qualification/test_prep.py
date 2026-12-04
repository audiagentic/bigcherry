"""Card-free checks; run with python -m unittest discover -s this directory."""
import pathlib
import tempfile
import unittest
from unittest.mock import patch
import subprocess
import sys

import capacity
import kernel_gate

class PrepTests(unittest.TestCase):
    def test_capacity(self):
        i=capacity.estimate(2,"i8",400000,8,30)
        b=capacity.estimate(2,"bf16",400000,8,30)
        self.assertEqual(i["aggregate_bytes_per_token"],11600)
        self.assertEqual(b["aggregate_bytes_per_token"],21760)
        self.assertEqual(i["trunk_expert_gib"],30.46875)
        self.assertAlmostEqual(i["active_paged_gib"],34.570694)
        self.assertEqual(capacity.estimate(2,"i8",4,1,30,0.75)["trunk_expert_per_rank_gib"],3.80859375)
        self.assertEqual(capacity.estimate(2,"i8",1,1,30)["active_paged_gib"],i["aggregate_bytes_per_token"]*4/capacity.GIB)
        with self.assertRaises(ValueError):
            capacity.estimate(2,"nvfp4",400000,8,30)

    def run_fake(self, mode):
        def fake(args, **kwargs):
            row=args[-1]
            if mode=="skip":
                return subprocess.CompletedProcess(args,2,"  skip  "+row+" -- absent\n","")
            if mode=="empty":
                return subprocess.CompletedProcess(args,0,"","")
            if mode=="fail":
                return subprocess.CompletedProcess(args,1,"  FAIL  "+row+"\n","")
            return subprocess.CompletedProcess(args,0,"  ok    "+row+" numeric\n","")
        with tempfile.TemporaryDirectory() as d:
            root=pathlib.Path(d)/"results"
            with patch.object(sys,"argv",["gate","--selftest","test","--plugin","plugin","--output",str(root)]), patch.object(kernel_gate.subprocess,"run",side_effect=fake):
                rc=kernel_gate.main()
            self.assertEqual(len(list(root.glob("*.log"))),8)
            self.assertTrue((root/"receipt.json").is_file())
            return rc

    def test_gate(self):
        self.assertEqual(self.run_fake("pass"),0)
        for mode in ("skip","empty","fail"):
            self.assertEqual(self.run_fake(mode),1)

if __name__=="__main__":
    unittest.main()
