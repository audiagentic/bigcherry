import json
import tempfile
import unittest
from pathlib import Path
from plan_gate import ENC, SHAPE, compare

class PlanTests(unittest.TestCase):
    def test_good_and_bad(self):
        rows = [dict(name=f"blk.{l}.ffn_{p}_exps.{e}.weight",rows=SHAPE[p][0],cols=SHAPE[p][1],encoding=ENC)
                for l in range(41) for p in SHAPE for e in range(256)]
        rows += [dict(name=f"other.{i}",rows=1,cols=1,encoding="bf16") for i in range(22149-len(rows))]
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            a,b,c=d/"a.jsonl",d/"b.jsonl",d/"receipt.json"
            def write(path):
                path.write_text("".join(json.dumps(r)+"\n" for r in rows))
            write(a)
            write(b)
            self.assertEqual(compare(a,b,c)["routed_projections"],20992)
            for key,value in (("encoding","i8*bf16[1x256]/fwht128"),("name",rows[1]["name"]),("rows",1025),("cols",2049)):
                old=rows[0][key]
                rows[0][key]=value
                write(b)
                with self.assertRaises(ValueError):
                    compare(a,b,c)
                rows[0][key]=old
            rows[-1]["encoding"]="f16"
            write(b)
            with self.assertRaises(ValueError):
                compare(a,b,c)

if __name__=="__main__":
    unittest.main()
