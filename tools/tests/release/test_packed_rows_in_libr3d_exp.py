"""RSC46: the packed 16/8 rows for H256 / page 4 live in libr3d-exp and nowhere in the production library.

Their descriptors in the built library are held by row_answers.json (libr3d_exp_rows); this pins the source table."""

import unittest

from bigcherry.core import paths
from tools.tests.release import libr4d_rows as lr

COMPONENTS = paths.REPO_ROOT / "engines" / "radiance" / "components"
SOURCE = COMPONENTS / "libr3d-exp" / "packed_rows.cpp"
GQA = {f"attn_{stage}_h256_gqa12_b16i8_bc": "12" for stage in ("prefill", "decode", "decode_gq")}
GQA |= {f"attn_{stage}_h256_gqa8_b16i8_bc": "8" for stage in ("prefill", "decode", "decode_ghq")}
ATTN = set(GQA)
STORE = {"kv_store_b16i8_bc", "qk_norm_rope_gate_kv_store_b16i8_bc"}


class PackedRows(unittest.TestCase):
    def setUp(self):
        self.rows = lr.owned_rows(SOURCE)

    def constraints(self, name):
        return {c[0]: (c[1], c[2], c[3]) for c in self.rows[name]["constraints"]}

    def test_exactly_these_eight_rows(self):
        self.assertEqual(set(self.rows), ATTN | STORE)

    def test_the_attention_rows_limits_gate_and_priority(self):
        text = SOURCE.read_text(encoding="utf-8")
        for name in ATTN:
            got = self.constraints(name)
            prefill = name.startswith("attn_prefill")
            gated = name.startswith(("attn_decode_gq_", "attn_decode_ghq_"))
            if prefill:
                self.assertEqual(got["causal"][:2], ("RAD_C_EQ", "1"), name)
                self.assertNotIn("q_len", got, name)
            else:
                self.assertEqual(got["q_len"][:2], ("RAD_C_LE", "8" if GQA[name] == "8" else "5"), name)
            self.assertEqual("group" in got, gated, name)
            if gated:
                self.assertEqual(got["group"][:2], ("RAD_C_EQ", "128"), name)
                self.assertEqual(got["act"][2], "sigmoid", name)
            # decode outranks prefill, so a short query takes the decode row
            row = text[text.index('{"%s"' % name):]
            self.assertIn("RAD_DOMAIN_DEVICE, %d," % (60 if prefill else 70), row[:400], name)

    def test_the_production_library_has_none_of_them(self):
        for path in (COMPONENTS / "libr3d-bc").rglob("*.cpp"):
            text = path.read_text(encoding="utf-8")
            for name in ATTN | STORE:
                self.assertNotIn(f'"{name}"', text, path.name)
        self.assertFalse((COMPONENTS / "libr3d-bc" / "native" / "packed").exists())

    def test_every_row_takes_only_the_packed_page_four_cache(self):
        for name in ATTN | STORE:
            got = self.constraints(name)
            self.assertEqual(got["block_size"][:2], ("RAD_C_EQ", "4"), name)
            self.assertEqual(got["kv_dtype"][2], "bf16_i8", name)
            self.assertEqual(got["head_dim"][:2], ("RAD_C_EQ", "256"), name)
        for name, gqa in GQA.items():
            self.assertEqual(self.constraints(name)["gqa"][:2], ("RAD_C_EQ", gqa), name)


if __name__ == "__main__":
    unittest.main()
