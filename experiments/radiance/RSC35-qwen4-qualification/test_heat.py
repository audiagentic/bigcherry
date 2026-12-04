import array
import importlib.util
import pathlib
import unittest

p=pathlib.Path(__file__).resolve().parents[3]/"tools/lab/radiance/heat-placement/heat-invert.py"
spec=importlib.util.spec_from_file_location("heat_invert",p)
heat=importlib.util.module_from_spec(spec)
spec.loader.exec_module(heat)

class HeatTests(unittest.TestCase):
    def test_qwen4(self):
        a=array.array("I",[0])*(128*256)
        for l in range(41):
            a[l*256+17]=8+l
        out,r=heat.invert(a.tobytes(),256,41)
        b=array.array("I"); b.frombytes(out)
        self.assertEqual(b[40*256+17],0)
        self.assertEqual(b[0],48)
        self.assertEqual(r["layer_totals"][40],48)
        self.assertEqual(len(out),131072)
        cold,cr=heat.invert(a.tobytes(),256,41,"cold-first")
        self.assertEqual(cold,a.tobytes())
        self.assertEqual(cr["helper_order"],"cold-first")
        self.assertEqual(r["helper_order"],"hot-first")
        for bad in (a.tobytes()[:-4],bytes(131072)):
            with self.assertRaises(ValueError):
                heat.invert(bad,256,41)
        a[40*256+17]=0
        with self.assertRaises(ValueError):
            heat.invert(a.tobytes(),256,41)
        a[40*256+17]=1; a[41*256]=1
        with self.assertRaises(ValueError):
            heat.invert(a.tobytes(),256,41)
    def test_legacy_default(self):
        a=array.array("I",[0])*(128*512)
        a[5]=12
        out,r=heat.invert(a.tobytes())
        self.assertEqual(r["route_count"],12)
        b=array.array("I"); b.frombytes(out)
        self.assertEqual((b[0],b[5]),(12,0))
