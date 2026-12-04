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
        i=capacity.estimate(2,"i8",400000,8,30,spec=0)
        b=capacity.estimate(2,"bf16",400000,8,30,spec=0)
        self.assertEqual(i["aggregate_bytes_per_token"],11600)
        self.assertEqual(b["aggregate_bytes_per_token"],21760)
        self.assertEqual(i["trunk_expert_gib"],30.46875)
        self.assertAlmostEqual(i["active_paged_gib"],34.570694)
        self.assertEqual(capacity.estimate(2,"i8",4,1,30,0.75)["trunk_expert_per_rank_gib"],3.80859375)
        self.assertEqual(capacity.estimate(2,"i8",1,1,30,spec=0)["active_paged_gib"],i["aggregate_bytes_per_token"]*4/capacity.GIB)
        with self.assertRaises(ValueError):
            capacity.estimate(2,"nvfp4",400000,8,30)

    def test_mtp_capacity(self):
        i=capacity.estimate(2,"i8",400000,8,48,spec=3)
        self.assertEqual(i["full_attention_layers"],11)
        self.assertEqual(i["aggregate_bytes_per_token"],12760)
        self.assertEqual(i["page_tokens_per_sequence"],400004)
        self.assertEqual(i["total_routed_expert_gib"],31.23046875)
        self.assertAlmostEqual(i["active_paged_gib"],8*400004*12760/capacity.GIB)
        self.assertGreater(i["live_kv_and_state_gib"],i["active_paged_gib"])
        self.assertFalse(capacity.estimate(2,"i8",400000,8,30)["fits_payload_budget"])
        low=capacity.estimate(2,"i4r",400000,8,30)
        self.assertEqual(low["kv_status"],"hypothetical_unqualified")
        self.assertLess(low["live_kv_and_state_gib"],i["live_kv_and_state_gib"])
        self.assertEqual(capacity.estimate(2,"i8",1,8,0)["max_committed_context_per_sequence"],0)
        with self.assertRaises(ValueError):
            capacity.estimate(2,"i8",400000,8,float("nan"))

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
            with patch.object(sys,"argv",["gate","--selftest","test","--plugin","plugin","--output",str(root),"--timeout","180"]), patch.object(kernel_gate.subprocess,"run",side_effect=fake):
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
