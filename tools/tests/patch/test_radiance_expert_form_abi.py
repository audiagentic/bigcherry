"""The engine writes its expert form as BcMoeRemoteExpert (bc_moe_remote.h) and libr3moe reads it as ExpertForm
(moe_remote_shm.h) through a cast: the two declarations must list the same fields in the same order."""

import re
import unittest
from pathlib import Path

RADIANCE = Path(__file__).resolve().parents[3] / "engines" / "radiance"


def fields(text: str, start: str, end: str) -> list[tuple[str, str]]:
    body = re.sub(r"/\*.*?\*/", "", text[text.index(start) + len(start):].split(end)[0], flags=re.S)
    out = []
    for statement in body.split(";"):
        words = statement.replace(",", " ").split()
        out += [(words[0], name) for name in words[1:]]
    return out


class ExpertFormAbiTests(unittest.TestCase):
    def test_engine_and_helper_declare_the_same_fields(self):
        abi = (RADIANCE / "components/moe-remote/engine/abi/bc_moe_remote.h").read_text(encoding="utf-8")
        shm = (RADIANCE / "components/kernel-shared/mailbox/moe_remote_shm.h").read_text(encoding="utf-8")
        engine = fields(abi, "typedef struct BcMoeRemoteExpert {", "}")
        helper = fields(shm, "struct ExpertForm {", "};")
        self.assertIn(("double", "swiglu_alpha"), engine)
        self.assertEqual(engine, helper)


if __name__ == "__main__":
    unittest.main()
