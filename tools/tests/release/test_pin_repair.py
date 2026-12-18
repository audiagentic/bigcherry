"""pin-triage's repair pass: anchor projection, the no-guess merge and the real rewrite and patch checks (no device)."""

from __future__ import annotations

import re
import shutil
import tempfile
import unittest
from pathlib import Path

from bigcherry.engine_adapters import radiance_bump
from bigcherry.patch.apply import Edit, FilePatch
from bigcherry.release import pin_repair


def _tmp(case: unittest.TestCase) -> Path:
    root = Path(tempfile.mkdtemp())
    case.addCleanup(lambda: shutil.rmtree(root, ignore_errors=True))
    return root


class CoreTests(unittest.TestCase):
    def test_upstream_edit_beside_ours_is_carried_over(self):
        old = "a\nfind me\nkeep\nz\n"
        new = "a\nfind me\nkeep CHANGED\nz\n"
        start = old.index("find me")
        proposal = pin_repair.propose(old, new, start, start + len("find me\nkeep\n"), "ours first\nfind me\nkeep\n", 1)
        self.assertEqual(proposal.status, "candidate")
        self.assertEqual(proposal.new_find, "find me\nkeep CHANGED\n")
        self.assertEqual(proposal.new_replace, "ours first\nfind me\nkeep CHANGED\n")

    def test_overlapping_edits_are_manual(self):
        old, new = "a\nint k;\nx = 1;\nz\n", "a\nint k;\nx = 2;\nz\n"
        start = old.index("int k;")
        proposal = pin_repair.propose(old, new, start, start + len("int k;\nx = 1;\n"), "int k;\nx = 7;\n", 1)
        self.assertEqual(proposal.status, "manual")
        self.assertIn("combine them by hand", proposal.reason)
        self.assertIn("-x = 1;", proposal.hunk)
        self.assertIn("+x = 2;", proposal.hunk)

    def test_insertions_at_one_point_are_manual(self):
        self.assertIsNone(pin_repair.merge(["a\n", "b\n"], ["a\n", "ours\n", "b\n"], ["a\n", "theirs\n", "b\n"]))
        self.assertEqual(pin_repair.merge(["a\n", "b\n"], ["ours\n", "a\n", "b\n"], ["a\n", "b\n", "theirs\n"]),
                         ["ours\n", "a\n", "b\n", "theirs\n"])

    def test_duplicate_anchor_is_widened_with_unchanged_context(self):
        old = "head\nint k = 0;\ntail\n"
        new = "head\nint k = 0;\ntail\nother\nint k = 0;\nend\n"
        start = old.index("int k")
        proposal = pin_repair.propose(old, new, start, start + len("int k = 0;\n"), "int k = 1;\n", 1)
        self.assertEqual(proposal.status, "candidate")
        self.assertEqual(new.count(proposal.new_find), 1)
        self.assertTrue(proposal.new_find.startswith("head\n"))
        self.assertEqual(proposal.new_replace, "head\nint k = 1;\n")

    def test_insertion_point_does_not_move_when_widening(self):
        old = "int k = 0;\ntail\n"
        new = "int k = 0;\ntail\nint k = 0;\n"
        proposal = pin_repair.propose(old, new, 0, len("int k = 0;\n"), "int k = 0;\nadded\n", 1, widen_after=False)
        self.assertEqual(proposal.status, "manual")
        self.assertEqual(len(proposal.candidates), 2)

    def test_character_level_projection_inside_a_line(self):
        old, new = "x launch(a); y\n", "x launch(a, b); y\n"
        start = old.index("launch")
        proposal = pin_repair.propose(old, new, start, start + len("launch(a);"), "launch_gfx11(a);", None)
        self.assertEqual(proposal.status, "candidate")
        self.assertEqual((proposal.new_find, proposal.new_replace), ("launch(a, b);", "launch_gfx11(a, b);"))

    def test_literal_anchor_detection(self):
        self.assertEqual(pin_repair.literal(re.escape("a (b) * c;\n")), "a (b) * c;\n")
        self.assertIsNone(pin_repair.literal(r"a.*b"))
        self.assertIsNone(pin_repair.literal(r"^\s+x"))


class RewriteAdapterTests(unittest.TestCase):
    """The real rewrite script checks every candidate and the complete modified rule set."""

    def setUp(self):
        self.root = _tmp(self)
        self.rw = radiance_bump.rewriter_module()
        self.component = self.root / "comp"
        (self.component / "native").mkdir(parents=True)

    def _sources(self, old: dict[str, str], new: dict[str, str]) -> tuple[Path, Path]:
        dirs = []
        for side, files in (("old", old), ("new", new)):
            d = self.root / side / "libr4d"
            d.mkdir(parents=True)
            for name, text in files.items():
                (d / name).write_text(text)
            dirs.append(d)
        return dirs[0], dirs[1]

    def _run(self, rules: str, native: dict[str, str], old: dict[str, str], new: dict[str, str]):
        (self.component / "rewrites.txt").write_text(rules)
        for name, text in native.items():
            (self.component / "native" / name).write_text(text)
        old_dir, new_dir = self._sources(old, new)
        return pin_repair.rewrite_repairs(self.rw, "comp", self.component / "rewrites.txt", self.component / "native",
                                          old_dir, new_dir, self.root / "scratch")

    def test_chained_blocks_see_earlier_output_and_pass_the_real_check(self):
        native = (
            "@@ find 1\nline one\n@@ replace\nline 1 native\n@@ end\n"
            "@@ find 1\nline 1 native\nline two\n@@ replace\nnative prefix\nline 1 native\nline two\n@@ end\n"
        )
        verified, manual = self._run("", {"k.hip.rw": native},
                                     {"k.hip": "a\nline one\nline two\nz\n"}, {"k.hip": "a\nline one\nline TWO\nz\n"})
        self.assertEqual(manual, [])
        self.assertEqual([v["anchor"] for v in verified], ["comp/native/k.hip.rw block 2"])
        self.assertEqual(verified[0]["new_find"], "line 1 native\nline TWO\n")
        self.assertEqual(verified[0]["new_replace"], "native prefix\nline 1 native\nline TWO\n")

    def test_block_that_needs_a_manual_block_is_manual(self):
        native = (
            "@@ find 1\nx = 1;\n@@ replace\nx = 7;\n@@ end\n"
            "@@ find 1\nx = 7;\n@@ replace\nx = 8;\n@@ end\n"
        )
        verified, manual = self._run("", {"k.hip.rw": native}, {"k.hip": "a\nx = 1;\nz\n"}, {"k.hip": "a\nx = 2;\nz\n"})
        self.assertEqual(verified, [])
        reasons = {m["anchor"]: m["reason"] for m in manual}
        self.assertIn("nothing of it is left", reasons["comp/native/k.hip.rw block 1"])
        self.assertIn("does not apply at the current pin", reasons["comp/native/k.hip.rw block 2"])

    def test_duplicate_anchor_block_is_widened_and_verified(self):
        native = "@@ find 1\nint k = 0;\n@@ replace\nint k = 1;\n@@ end\n"
        verified, manual = self._run("", {"k.hip.rw": native}, {"k.hip": "head\nint k = 0;\ntail\n"},
                                     {"k.hip": "head\nint k = 0;\ntail\nother\nint k = 0;\nend\n"})
        self.assertEqual(manual, [])
        self.assertEqual(verified[0]["new_find"], "head\nint k = 0;\n")

    def test_textual_rule_across_the_rewriters_source_selection(self):
        old = {"a.hip": "launch(a);\n", "skip.txt": "launch(a);\n"}
        new = {"a.hip": "launch(a, b);\n", "skip.txt": "launch(a);\n"}   # .txt is not a rewritten source
        verified, manual = self._run("launch(a); ==> launch_gfx11(a);\n", {}, old, new)
        self.assertEqual(manual, [])
        self.assertEqual((verified[0]["new_find"], verified[0]["new_replace"]), ("launch(a, b);", "launch_gfx11(a, b);"))

    def test_candidate_the_real_check_rejects_is_manual(self):
        # The projected find holds an upstream line the block format cannot carry: the real rewriter refuses the
        # repaired file, so the candidate is downgraded rather than reported verified.
        native = "@@ find 1\na\nkeep\n@@ replace\na\nkeep\nmore\n@@ end\n"
        verified, manual = self._run("", {"k.hip.rw": native}, {"k.hip": "a\nkeep\n"}, {"k.hip": "a\n@@ odd\nkeep\n"})
        self.assertEqual(verified, [])
        self.assertIn("rejected candidate", manual[0]["reason"])
        self.assertIn("refused", manual[0]["reason"])


class PatchAdapterTests(unittest.TestCase):
    OLD = "void f() {\n    int a = 1;\n    int b = 2;\n}\n"

    def _trees(self, new: str) -> None:
        self.root = _tmp(self)
        self.old, self.new = self.root / "old", self.root / "new"
        for side, text in ((self.old, self.OLD), (self.new, new)):
            (side / "src").mkdir(parents=True)
            (side / "src" / "f.cpp").write_text(text)

    def test_literal_anchor_is_repaired_and_the_whole_sequence_applies(self):
        target = "void f() {\n    int a = 0;\n    int b = 2;\n}\n"
        self._trees(target)
        edit = Edit(id="after-b", anchor=re.escape("    int a = 1;\n    int b = 2;\n"), text="    int c = 4;\n")
        follow = Edit(id="after-c", anchor=re.escape("    int c = 4;\n"), text="    int d = 5;\n")
        verified, manual = pin_repair.patch_repairs([("p1", FilePatch("src/f.cpp", (edit,))),
                                                     ("p2", FilePatch("src/f.cpp", (follow,)))], self.old, self.new)
        self.assertEqual(manual, [])
        self.assertEqual(verified[0]["new_find"], re.escape("    int a = 0;\n    int b = 2;\n"))
        self.assertEqual((self.new / "src" / "f.cpp").read_text(), target)     # read-only on the trees

    def test_upstream_change_at_the_insertion_point_is_manual(self):
        self._trees("void f() {\n    int a = 1;\n    int b = 3;\n}\n")
        edit = Edit(id="after-b", anchor=re.escape("    int a = 1;\n    int b = 2;\n"), text="    int c = 4;\n")
        verified, manual = pin_repair.patch_repairs([("p1", FilePatch("src/f.cpp", (edit,)))], self.old, self.new)
        self.assertEqual(verified, [])
        self.assertIn("combine them by hand", manual[0]["reason"])

    def test_overlapping_replace_is_manual(self):
        self._trees("void f() {\n    int a = 1;\n    int b = 3;\n}\n")
        edit = Edit(id="b", anchor=re.escape("    int a = 1;\n    int b = 2;\n"), text="    int a = 1;\n    int b = 9;\n",
                    mode="replace", guard=re.escape("int b = 9;"))
        verified, manual = pin_repair.patch_repairs([("p1", FilePatch("src/f.cpp", (edit,)))], self.old, self.new)
        self.assertEqual(verified, [])
        self.assertIn("combine them by hand", manual[0]["reason"])

    def test_regex_anchor_is_manual_with_the_upstream_hunk(self):
        self._trees("void f() {\n    int a = 1;\n    int b = 3;\n}\n")
        edit = Edit(id="b", anchor=r"^\s+int b = 2;\n", text="    int c = 4;\n")
        verified, manual = pin_repair.patch_repairs([("p1", FilePatch("src/f.cpp", (edit,)))], self.old, self.new)
        self.assertEqual(verified, [])
        self.assertIn("regex anchor", manual[0]["reason"])
        self.assertIn("+    int b = 3;", manual[0]["hunk"])


if __name__ == "__main__":
    unittest.main()
