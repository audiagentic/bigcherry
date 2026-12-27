"""RCS29 seam: libr3's gfx11 text for the b16 attention bodies lives in the rad0056 owned headers under BC_LIBR3_NATIVE.

With the macro off the headers must resolve to exactly the pinned text, so no gfx11 form reaches libr4d or another build. The pins move
only with a deliberate change to the shared text, last for the packed 128-wide rows on gfx1201 (GLM15);
with it on they carry libr3's accumulate-once decode and its prefill forms. No checkout is needed: the headers are plain files.
"""
import hashlib
import unittest
from pathlib import Path

P = Path(__file__).resolve().parents[3] / "engines" / "radiance" / "patches" / "rad0056_b16i8_kv"
BEFORE = {
    "bc_b16_prefill_impl.h": "a00c6ab1f34432ca03910d2b48169a137de9161decd87046bdfa44890e7cb923",
    "bc_b16_decode_impl.h": "f44997e187c1bf644adf3746606b3495b03e73cd68953abf7ff0fd208bef7739",
}


def evaluate(text: str, native: bool) -> str:
    out, state = [], "plain"
    for line in text.splitlines(keepends=True):
        tag = line.strip()
        if tag == "#ifdef BC_LIBR3_NATIVE":
            state = "on"
        elif tag == "#else" and state == "on":
            state = "off"
        elif tag == "#endif" and state in ("on", "off"):
            state = "plain"
        elif state == "plain" or (state == "on") == native:
            out.append(line)
    return "".join(out)


class NativeFoldTests(unittest.TestCase):
    def test_macro_off_is_the_text_before_the_fold(self):
        for name, digest in BEFORE.items():
            text = (P / name).read_text()
            self.assertEqual(hashlib.sha256(evaluate(text, False).encode()).hexdigest(), digest, name)

    def test_macro_on_carries_the_gfx11_forms(self):
        decode = evaluate((P / "bc_b16_decode_impl.h").read_text(), True)
        self.assertIn("constexpr bool R3_ACC_ONCE", decode)
        self.assertIn("r3_product11", decode)
        self.assertIn("bool R3_CHAINED = false", decode)
        prefill = evaluate((P / "bc_b16_prefill_impl.h").read_text(), True)
        self.assertIn("constexpr int R3N   = (OPT & O_R3NATIVE) ? 1 : 0;", prefill)

    def test_the_rules_they_replace_are_gone(self):
        native = Path(__file__).resolve().parents[3] / "engines" / "radiance" / "components" / "libr3" / "native"
        for name in BEFORE:
            self.assertFalse((native / (name + ".rw")).exists(), name)

    def test_every_guard_is_balanced(self):
        for name in BEFORE:
            depth = 0
            for line in (P / name).read_text().splitlines():
                tag = line.strip()
                if tag == "#ifdef BC_LIBR3_NATIVE":
                    depth += 1
                elif tag == "#endif" and depth:
                    depth -= 1
            self.assertEqual(depth, 0, name)


if __name__ == "__main__":
    unittest.main()
