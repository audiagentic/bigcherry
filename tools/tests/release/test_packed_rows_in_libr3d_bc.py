"""RSC46: the packed 16/8 rows for H256 / page 4: stores and GQA8 readers in libr3d-bc, GQA12 readers in libr3d-exp,
each in one library; all take only the bf16_i8 cache.

This pins the source table."""

import unittest

from bigcherry.core import paths
from tools.tests.release import libr4d_rows as lr

COMPONENTS = paths.REPO_ROOT / "engines" / "radiance" / "components"
SOURCE = COMPONENTS / "libr3d-bc" / "attention/packed_rows.cpp"
EXPERIMENTAL = COMPONENTS / "libr3d-exp" / "packed_rows.cpp"
GQA = {f"attn_{stage}_h256_gqa12_b16i8_bc": "12" for stage in ("prefill", "decode", "decode_gq")}
GQA |= {f"attn_{stage}_h256_gqa8_b16i8_bc": "8" for stage in ("prefill", "decode", "decode_ghq")}
ATTN = set(GQA)
STORE = {"kv_store_b16i8_bc", "qk_norm_rope_gate_kv_store_b16i8_bc"}
# GLM15: the fused q/k norm, rotary and store at head size 128, any page size (Muse Glimmer)
FUSED_H128 = "qkv_norm_rope_kv_store_h128_b16i8_bc"


class PackedRows(unittest.TestCase):
    def setUp(self):
        self.rows = lr.owned_rows(SOURCE)
        self.experimental = lr.owned_rows(EXPERIMENTAL)

    def constraints(self, name):
        row = self.rows.get(name) or self.experimental[name]
        return {c[0]: (c[1], c[2], c[3]) for c in row["constraints"]}

    def test_each_row_is_in_one_library(self):
        production = {name for name, gqa in GQA.items() if gqa == "8"} | STORE | {FUSED_H128}
        self.assertEqual(set(self.rows), production)
        self.assertEqual(set(self.experimental), ATTN - production)

    def test_the_attention_rows_limits_gate_and_priority(self):
        for name in ATTN:
            text = (SOURCE if name in self.rows else EXPERIMENTAL).read_text(encoding="utf-8")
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

    def test_every_row_takes_only_the_packed_page_four_cache(self):
        for name in ATTN | STORE:
            got = self.constraints(name)
            self.assertEqual(got["block_size"][:2], ("RAD_C_EQ", "4"), name)
            self.assertEqual(got["kv_dtype"][2], "bf16_i8", name)
            self.assertEqual(got["head_dim"][:2], ("RAD_C_EQ", "256"), name)
        for name, gqa in GQA.items():
            self.assertEqual(self.constraints(name)["gqa"][:2], ("RAD_C_EQ", gqa), name)

    def test_the_fused_store_takes_only_the_packed_cache_at_head_128(self):
        got = self.constraints(FUSED_H128)
        self.assertEqual(got["head_dim"][:2], ("RAD_C_EQ", "128"))
        self.assertEqual((got["dtype"][2], got["kv_dtype"][2]), ("bf16", "bf16_i8"))

    def test_the_fused_store_is_generated_from_upstreams_unit_and_codec(self):
        """The bytes are kv_store's: the scale and code functions come from r4d_b16_kv.h, never a copy of them."""
        generator = (COMPONENTS / "kernel-shared" / "packed" / "generate.py").read_text(encoding="utf-8")
        self.assertIn('"r4d_b16_scale_bits", "r4d_b16_i8_code"', generator)
        put = (COMPONENTS / "kernel-shared" / "packed" / "qkv_put.inc").read_text(encoding="utf-8")
        self.assertNotIn("uint32_t r4d_b16_scale_bits(", put)


if __name__ == "__main__":
    unittest.main()
