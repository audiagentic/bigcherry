"""Advisory Radiance patch rules run without upstream source."""

import re
import unittest

from bigcherry.patch.apply import Edit, anchor_advice


def warnings(before, after):
    return " ".join(anchor_advice(Edit("sample", re.escape(before), after, mode="replace")))


class AnchorAdviceTests(unittest.TestCase):
    def test_count_utf8_bytes_without_regex_escapes(self):
        self.assertEqual(warnings("()" * 200, "x"), "")
        self.assertIn("402-byte", warnings("é" * 201, "x"))
        self.assertIn("401-byte", " ".join(anchor_advice(Edit("sample", "^" + "x" * 400, "x"))))

    def test_tidy_only_preserves_literals_operators_and_directives(self):
        self.assertIn("tidy-only", warnings("x=f( y );", "x = f(y);"))
        for before, after in [('f("a b");', 'f("ab");'), ("x+ +y", "x++y"), ("#define X (y)", "#define X(y)")]:
            self.assertEqual(warnings(before, after), "")

    def test_suggest_close_for_appended_fields_only(self):
        self.assertIn("closing line", warnings("int a;\n} Row;", "int a;\nint b;\n} Row;"))
        self.assertEqual(warnings("} Row;", "int b;\n} Row;"), "")
        self.assertEqual(warnings("int a;\n} Row;", "float a;\n} Row;"), "")
