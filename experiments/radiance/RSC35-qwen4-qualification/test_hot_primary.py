import array
import copy
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

import audit_placement
import fit_context

class HotPrimaryTests(unittest.TestCase):
    def test_limiting_rank(self):
        balanced=fit_context.fit([15000,15000],8,512,1000000,4096)
        asymmetric=fit_context.fit([24000,6000],8,512,1000000,4096)
        self.assertEqual(asymmetric["limiting_rank"],1)
        self.assertEqual(asymmetric["context"],1000000)
        self.assertEqual(balanced["context"],1000000)
        self.assertLess(asymmetric["estimated_shared_pool_pages"],balanced["estimated_shared_pool_pages"])
        self.assertLessEqual(asymmetric["estimated_live_bytes_per_rank"],(6000-512)*(1<<20))
        self.assertEqual(fit_context.fit([0,24000],8,512,1000000,4096)["context"],0)
        smaller=fit_context.fit([24000,6000],8,512,500000,4096)
        self.assertEqual(smaller["context"],500000)
        self.assertEqual(smaller["sequences"],8)
        self.assertEqual(smaller["estimated_shared_pool_pages"],asymmetric["estimated_shared_pool_pages"])
        self.assertGreater(asymmetric["estimated_single_stream_context_bound"],asymmetric["estimated_equal_share_context"])
        self.assertLess(asymmetric["estimated_single_stream_context_bound"],1000000)
        with self.assertRaises(ValueError):
            fit_context.fit([-1,10000],8,512,1000000,4096)
    def test_candidate_yaml(self):
        with tempfile.TemporaryDirectory() as d:
            root=pathlib.Path(d)
            out=root/"candidate"
            receipt=root/"fixture.json"
            receipt.write_text('{"synthetic":true}')
            cmd=[sys.executable,str(pathlib.Path(fit_context.__file__)),"--rank-room-mib","12000","10000",
                 "--sequences","8","--cap","1000000","--reserve-mib","512","--alignment","4096","--measurement-receipt",str(receipt),
                 "--base","2xtx-mtp-r9700.blocked.yaml","--out",str(out)]
            subprocess.run(cmd,check=True,capture_output=True,text=True)
            r=json.loads((out/"context-proposal.json").read_text())
            yaml=(out/"2xtx-mtp-r9700.blocked.yaml").read_text()
            self.assertEqual(r["context"],1000000)
            self.assertIn("max-model-len: 1000000",yaml)
            self.assertIn("max-num-seqs: 8",yaml)
            self.assertIn("num-speculative-tokens: 3",yaml)
            self.assertIn("kv-cache-dtype: i8",yaml)
            self.assertIn("BLOCKED",yaml)
            self.assertIn("cold-first",yaml)
            self.assertEqual(r["measurement_receipt"]["status"],"operator_supplied_not_validated")
            self.assertNotEqual(subprocess.run(cmd,capture_output=True).returncode,0)
    def test_residency_audit(self):
        a=array.array("I",[0])*(128*256)
        rows=[]
        for l in range(41):
            for e in range(256):
                a[l*256+e]=e+1
                loc="xtx" if e>=192 else "r9700" if e>=64 else "6900xt" if e>=32 else "host"
                rows.append({"layer":l,"expert":e,"location":loc,"resident_ranks":[0,1] if loc=="xtx" else []})
        r=audit_placement.audit(a.tobytes(),rows)
        self.assertEqual(r["summary"]["xtx"]["experts"],41*64)
        self.assertEqual(r["xtx_hot_coverage_gap"],0)
        self.assertAlmostEqual(sum(x["route_fraction"] for x in r["summary"].values()),1)
        bad=copy.deepcopy(rows); bad[-1]["resident_ranks"]=[0]
        with self.assertRaises(ValueError):
            audit_placement.audit(a.tobytes(),bad)
        with self.assertRaises(ValueError):
            audit_placement.audit(a.tobytes(),rows[:-1]+[rows[0]])
        worse=copy.deepcopy(rows)
        worse[0]["location"]="xtx"; worse[0]["resident_ranks"]=[0,1]
        worse[255]["location"]="host"; worse[255]["resident_ranks"]=[]
        self.assertGreater(audit_placement.audit(a.tobytes(),worse)["xtx_hot_coverage_gap"],0)

    def test_blocked_templates_declare_qualification(self):
        import yaml
        templates = list(pathlib.Path(__file__).parent.glob("*.blocked.yaml"))
        self.assertEqual(len(templates), 3)
        for path in templates:
            with self.subTest(path=path.name):
                q = yaml.safe_load(path.read_text())["x-bigcherry"]["qualification"]
                self.assertEqual(q["status"], "blocked")
                self.assertTrue(q["reason-code"])
                self.assertTrue(q["reason"])
