"""RCS12 model-constant execution guard: the real tree is clean, and the checker fails on each kind of mistake."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from bigcherry import model_constants as guard

ROOT = Path(__file__).resolve().parents[3]

CONFIG = """
[scope]
roots = ["engines/radiance/components"]
extensions = [".h", ".cpp"]
literals = [2560, 640]
symbols = ["kHidden"]
test_patterns = ["_test\\\\.cpp$"]
"""


def entry(path, anchor, category, reason="because", owner=None):
    lines = ["", "[[allow]]", f'path = "{path}"', f'anchor = "{anchor}"', f'category = "{category}"', f'reason = "{reason}"']
    if owner:
        lines.append(f'owner = "{owner}"')
    return "\n".join(lines)


class RealTree(unittest.TestCase):
    def test_every_model_shaped_literal_is_classified_and_owned(self):
        self.assertEqual(guard.check(ROOT), [])

    def test_no_execution_path_entry_is_unowned(self):
        config = guard.load(ROOT)
        owned = [e for e in config["allow"] if e["category"] in guard.OWNED]
        self.assertTrue(owned, "the audit's execution-path findings are listed, not hidden")
        self.assertTrue(all(e.get("owner") for e in owned))


class Synthetic(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "docs/planning/active/build-x").mkdir(parents=True)
        (self.root / "docs/planning/active/build-x/RCS99.md").write_text("open item")
        (self.root / "engines/radiance/components/c").mkdir(parents=True)

    def source(self, name, text):
        (self.root / "engines/radiance/components/c" / name).write_text(text)

    def config(self, *entries):
        (self.root / "engines/radiance").mkdir(parents=True, exist_ok=True)
        (self.root / guard.CONFIG).write_text(CONFIG + "\n".join(entries) + "\n")

    def problems(self):
        return guard.check(self.root)

    def test_clean_when_everything_is_listed(self):
        self.source("a.h", "constexpr int kW = 2560;\n")
        self.config(entry("engines/radiance/components/c/a.h", "kW = 2560", "C", owner="RCS99"))
        self.assertEqual(self.problems(), [])

    def test_an_unlisted_literal_fails(self):
        self.source("a.h", "constexpr int kW = 640;\n")
        self.config()
        found = self.problems()
        self.assertEqual(len(found), 1)
        self.assertIn("not in the allowlist", found[0])

    def test_an_unlisted_symbol_fails(self):
        self.source("a.cpp", "int x = kHidden * 2;\n")
        self.config()
        self.assertEqual(len(self.problems()), 1)

    def test_comments_and_test_files_are_not_scanned(self):
        self.source("a.h", "// 2560 in a comment\n/* 640 */ int x = 1;\n* 2560 doc line\n")
        self.source("a_test.cpp", "int x = 2560;\n")
        self.config()
        self.assertEqual(self.problems(), [])

    def test_archived_patches_are_not_scanned(self):
        archived = self.root / "engines/radiance/patches/archive/rad9999_x"
        archived.mkdir(parents=True)
        (archived / "patch.py").write_text("X = 2560\n")
        self.config()
        self.assertEqual(self.problems(), [])

    def test_archived_lab_code_is_excluded_but_live_lab_code_is_scanned(self):
        lab = self.root / "tools/lab/radiance"
        archived = lab / "archive/ngram-helper"
        archived.mkdir(parents=True)
        (archived / "host.cpp").write_text("int x = 640;\n")
        self.config()
        cfg = self.root / guard.CONFIG
        cfg.write_text(cfg.read_text().replace('roots = ["engines/radiance/components"]', 'roots = ["engines/radiance/components", "tools/lab/radiance"]'))
        self.assertEqual(self.problems(), [])
        (lab / "live.cpp").write_text("int x = 640;\n")
        self.assertEqual(len(self.problems()), 1)

    def test_a_stale_entry_fails(self):
        self.source("a.h", "int x = 1;\n")
        self.config(entry("engines/radiance/components/c/a.h", "kW = 2560", "B"))
        self.assertIn("stale", self.problems()[0])

    def test_an_execution_path_entry_needs_an_open_owner(self):
        self.source("a.h", "constexpr int kW = 2560;\n")
        for owner in (None, "RCS00"):
            self.config(entry("engines/radiance/components/c/a.h", "kW = 2560", "C", owner=owner))
            self.assertIn("open plan item", self.problems()[0])
        (self.root / "docs/planning/active/build-x/RCS99.md").unlink()
        self.config(entry("engines/radiance/components/c/a.h", "kW = 2560", "D", owner="RCS99"))
        self.assertIn("open plan item", self.problems()[0], "completing the owner invalidates the entry")

    def test_bounded_and_diagnostic_entries_need_no_owner(self):
        self.source("a.h", "constexpr int kW = 2560;\nint y = 640;\n")
        self.config(entry("engines/radiance/components/c/a.h", "kW = 2560", "A"),
                    entry("engines/radiance/components/c/a.h", "y = 640", "B"))
        self.assertEqual(self.problems(), [])

    def test_unknown_category_and_missing_reason_fail(self):
        self.source("a.h", "int x = 2560;\n")
        self.config(entry("engines/radiance/components/c/a.h", "2560", "Z"))
        self.assertTrue(any("category must be" in p for p in self.problems()))


NAMES = """
[names]
roots = ["engines/radiance/components", "tools/bigcherry"]
extensions = [".h", ".cpp", ".py", ".toml"]
tokens = ["qwen4"]
prose_keys = ["summary"]
excluded = []
"""


def name_entry(path, match, category, reason="because", owner=None):
    lines = ["", "[[name_allow]]", f'path = "{path}"', f"match = '{match}'", f'category = "{category}"', f'reason = "{reason}"']
    if owner:
        lines.append(f'owner = "{owner}"')
    return "\n".join(lines)


class Names(Synthetic):
    def names(self, *entries):
        (self.root / "engines/radiance").mkdir(parents=True, exist_ok=True)
        (self.root / guard.CONFIG).write_text(CONFIG + NAMES + "\n".join(entries) + "\n")

    def tool(self, name, text):
        directory = self.root / "tools/bigcherry"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / name).write_text(text)

    def config_yaml(self, stem):
        directory = self.root / "engines/radiance/configs"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{stem}.yaml").write_text("x: 1\n")

    def test_a_model_name_in_code_fails(self):
        self.source("a.cpp", 'const char* kModel = "qwen4-moe";\n')
        self.names()
        found = self.problems()
        self.assertEqual(len(found), 1)
        self.assertIn("model or config name", found[0])

    def test_names_in_comments_docstrings_and_prose_are_not_code(self):
        self.source("a.cpp", "// qwen4 note\n/* qwen4 */ int x = 1;\n")
        self.tool("m.py", '"""Qwen4 module doc."""\n# qwen4 comment\nX = 1  # qwen4 trailing\n\n\ndef f():\n    """qwen4 doc"""\n    return 1\n')
        self.source("c.toml", 'summary = "qwen4 prose"\nid = "x"\n')
        self.names()
        self.assertEqual(self.problems(), [])

    def test_a_python_string_is_code(self):
        self.tool("m.py", 'PATH = "qwen4/power"\n')
        self.names()
        self.assertEqual(len(self.problems()), 1)

    def test_a_config_stem_from_the_configs_directory_is_a_name(self):
        self.source("a.cpp", 'const char* k = "zz-newmodel-tp2";\n')
        self.names()
        self.assertEqual(self.problems(), [])
        self.config_yaml("zz-newmodel-tp2")
        self.assertEqual(len(self.problems()), 1)
        (self.root / "engines/radiance/configs/zz-newmodel-tp2.yaml").unlink()
        self.assertEqual(self.problems(), [])

    def test_an_allow_entry_with_a_reason_clears_the_hit_and_goes_stale_with_it(self):
        self.tool("m.py", 'PATH = "qwen4/power"\n')
        entry = name_entry("tools/bigcherry/m.py", "qwen4/power", "T", "one per architecture")
        self.names(entry)
        self.assertEqual(self.problems(), [])
        self.tool("m.py", "PATH = 1\n")
        self.assertIn("stale", self.problems()[0])

    def test_a_glob_path_entry_covers_the_files_it_names_only(self):
        self.tool("a_x.py", 'A = "qwen4"\n')
        self.tool("b_y.py", 'B = "qwen4"\n')
        self.names(name_entry("tools/bigcherry/a_*.py", "qwen4", "T"))
        found = self.problems()
        self.assertEqual(len(found), 1)
        self.assertIn("b_y.py", found[0])

    def test_a_patch_may_name_the_architectures_it_declares_and_no_other_model(self):
        directory = self.root / "engines/radiance/patches/rad0001_x"
        directory.mkdir(parents=True)
        (directory / "patch.toml").write_text('architectures = ["qwen4exp_fp8"]\n')
        (directory / "patch.py").write_text('A = "arch/qwen4exp_fp8/qwen4exp_fp8.cpp"\nB = "Qwen4-Exp norms"\nC = "qwen4 elsewhere"\n')
        (self.root / guard.CONFIG).parent.mkdir(parents=True, exist_ok=True)
        (self.root / guard.CONFIG).write_text(CONFIG + NAMES.replace('excluded = []', 'excluded = []\npatch_roots = ["engines/radiance/patches"]\narchitecture_key = "architectures"')
                                              .replace('roots = ["engines/radiance/components", "tools/bigcherry"]', 'roots = ["engines/radiance/patches"]')
                                              .replace('tokens = ["qwen4"]', 'tokens = ["qwen4", "flash-?next"]'))
        self.assertEqual(self.problems(), [])
        (directory / "patch.py").write_text('A = "Flash-Next"\n')
        self.assertEqual(len(self.problems()), 1)
        (directory / "patch.toml").write_text('architectures = []\n')
        (directory / "patch.py").write_text('A = "qwen4exp_fp8"\n')
        self.assertEqual(len(self.problems()), 1)

    def test_a_debt_entry_needs_an_open_owner_like_the_constants(self):
        self.tool("m.py", 'A = "qwen4"\n')
        self.names(name_entry("tools/bigcherry/m.py", "qwen4", "D", owner="RCS00"))
        self.assertIn("open plan item", self.problems()[0])
        self.names(name_entry("tools/bigcherry/m.py", "qwen4", "D", owner="RCS99"))
        self.assertEqual(self.problems(), [])


if __name__ == "__main__":
    unittest.main()
