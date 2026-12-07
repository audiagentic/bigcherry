"""The chain-name reader of libr4d_rows (RCS29 S08e review): macro-built names are adjacent string literals and are joined; anything else fails closed."""
import unittest

from tools.tests.release import libr4d_rows as lr


class ParseBcChain(unittest.TestCase):
    def test_adjacent_literals_are_joined_and_plain_names_kept(self):
        got = lr.parse_bc_chain('x; kBcChained[] = { "a_b", "attn_decode_" "h256_gqa12" "_fp8kv", "c", };')
        self.assertEqual(got, {"a_b", "attn_decode_h256_gqa12_fp8kv", "c"})

    def test_separate_comma_names_stay_separate(self):
        self.assertEqual(lr.parse_bc_chain('kBcChained[] = { "attn_decode_", "h256_gqa12" };'), {"attn_decode_", "h256_gqa12"})

    def test_comma_inside_a_literal_is_not_a_separator(self):
        self.assertEqual(lr.parse_bc_chain('kBcChained[] = { "a" "b", "c" };'), {"ab", "c"})

    def test_unsupported_expressions_are_refused(self):
        for entry in ('cond ? "a" : "b"', '"a" + "b"', "name", 'f("a")', '"a" x'):
            with self.assertRaises(AssertionError, msg=entry):
                lr.parse_bc_chain("kBcChained[] = { %s };" % entry)

    def test_only_a_trailing_comma_may_leave_an_empty_entry(self):
        self.assertEqual(lr.parse_bc_chain('kBcChained[] = { "a", "b", };'), {"a", "b"})
        for body in ('"a", , "b"', ', "a"', '"a",, '):
            with self.assertRaises(AssertionError, msg=body):
                lr.parse_bc_chain("kBcChained[] = { %s };" % body)

    def test_absent_array_is_an_error_when_the_patch_is_expected(self):
        with self.assertRaises(AssertionError):
            lr.parse_bc_chain("nothing here", expected=True)
        self.assertEqual(lr.parse_bc_chain("nothing here", expected=False), set())


if __name__ == "__main__":
    unittest.main()
