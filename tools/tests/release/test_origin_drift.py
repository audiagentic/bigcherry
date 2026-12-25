"""pin-triage origin drift (RCS23): the upstream units a component owns whole, against the last integrated commit."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bigcherry.release import pin_triage


def git(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                          capture_output=True, text=True, check=True).stdout.strip()


class OriginDriftTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.work = Path(self.tmp.name) / "work"
        self.work.mkdir()
        git(self.work, "init", "-q", "-b", "main")
        (self.work / "libr4d").mkdir()
        (self.work / "libr4d" / "r4d_unit.hip").write_text("// v1\n" * 40)
        git(self.work, "add", "-A")
        git(self.work, "commit", "-qm", "base")
        self.base = git(self.work, "rev-parse", "HEAD")
        self.component = Path(self.tmp.name) / "comp"
        self.component.mkdir()
        (self.component / "bc_unit.hip").write_text("// owned\n")

    def origins(self, **over):
        unit = {"name": "r4d_unit", "upstream-path": "libr4d/r4d_unit.hip", "owned-source": "bc_unit.hip", "base-commit": self.base,
                "last-integrated": self.base, "strategy": "whole-unit"}
        unit.update(over)
        body = "[[unit]]\n" + "".join(f'{k} = "{v}"\n' for k, v in unit.items())
        (self.component / "origins.toml").write_text(body)

    def drift(self):
        target = git(self.work, "rev-parse", "HEAD")
        with mock.patch.object(pin_triage, "_origin_roots", return_value={"bc-test": self.component}):
            return pin_triage.origin_drift("radiance", self.work / ".git", target, root=Path("/unused"))

    def test_an_unchanged_origin_is_clean(self):
        self.origins()
        (self.work / "other.txt").write_text("x")
        git(self.work, "add", "-A")
        git(self.work, "commit", "-qm", "elsewhere")
        (item,) = self.drift()
        self.assertEqual((item["state"], item["commits"]), ("clean", []))

    def test_a_changed_origin_is_a_candidate_with_its_commits(self):
        self.origins()
        (self.work / "libr4d" / "r4d_unit.hip").write_text("// v2\n" * 40)
        git(self.work, "commit", "-qam", "libr4d: tune the unit")
        (item,) = self.drift()
        self.assertEqual(item["state"], "candidate")
        self.assertIn("libr4d: tune the unit", item["commits"][0])

    def test_a_missing_base_commit_blocks(self):
        self.origins(**{"base-commit": "0" * 40})
        (item,) = self.drift()
        self.assertEqual(item["state"], "blocked")
        self.assertIn("not in the upstream mirror", item["reason"])

    def test_a_wrong_path_blocks(self):
        self.origins(**{"upstream-path": "libr4d/r4d_nothing.hip"})
        (item,) = self.drift()
        self.assertEqual(item["state"], "blocked")
        self.assertIn("wrong path", item["reason"])

    def test_a_rename_blocks_and_names_the_new_path(self):
        self.origins()
        git(self.work, "mv", "libr4d/r4d_unit.hip", "libr4d/r4d_unit_renamed.hip")
        git(self.work, "commit", "-qm", "rename")
        (item,) = self.drift()
        self.assertEqual(item["state"], "blocked")
        self.assertIn("renamed libr4d/r4d_unit.hip to libr4d/r4d_unit_renamed.hip", item["reason"])

    def test_a_target_that_is_not_a_descendant_blocks_not_clean(self):
        self.origins()
        (self.work / "libr4d" / "r4d_unit.hip").write_text("// v2\n" * 40)
        git(self.work, "commit", "-qam", "change")
        newer = git(self.work, "rev-parse", "HEAD")
        self.origins(**{"last-integrated": newer})
        with mock.patch.object(pin_triage, "_origin_roots", return_value={"bc-test": self.component}):
            (item,) = pin_triage.origin_drift("radiance", self.work / ".git", self.base, root=Path("/unused"))
        self.assertEqual(item["state"], "blocked")
        self.assertIn("not an ancestor", item["reason"])

    def test_a_change_that_was_reverted_is_clean(self):
        self.origins()
        path = self.work / "libr4d" / "r4d_unit.hip"
        path.write_text("// v2\n" * 40)
        git(self.work, "commit", "-qam", "change")
        path.write_text("// v1\n" * 40)
        git(self.work, "commit", "-qam", "revert")
        (item,) = self.drift()
        self.assertEqual(item["state"], "clean")

    def test_a_missing_owned_source_or_field_blocks(self):
        self.origins(**{"owned-source": "nope.hip"})
        self.assertIn("owned source", self.drift()[0]["reason"])
        self.origins(strategy="")
        self.assertIn("lacks strategy", self.drift()[0]["reason"])

    def test_the_real_origins_files_name_files_that_exist(self):
        from bigcherry.core import engines, paths
        import tomllib
        roots = pin_triage._origin_roots(paths.REPO_ROOT, engines.RADIANCE)
        for name in ("libr4d-bc", "kv-cache"):
            for unit in tomllib.loads((roots[name] / "origins.toml").read_text())["unit"]:
                self.assertTrue((roots[name] / unit["owned-source"]).is_file())
                self.assertIn(unit["strategy"], ("whole-unit", "extracted-family", "replaced-function", "edited-function"))
                self.assertIsInstance(unit.get("functions", []), list)


SOURCE = """#include "mem/prefix.h"

namespace rad {

/* Prefix reuse. */
int64_t PrefixCache::evict_lru(int64_t n) {
    lru_.pop_front();
    return n;
}

int64_t PrefixCache::trim_sparing(int64_t n) { return n; }

int64_t PrefixCache::trim_sparing(int64_t n, const Spare* spare, bool restore) {
    if (restore) return 0;
    return n;
}

int64_t PrefixCache::size() const {
    return map_.size();
}

}  // namespace rad
"""


class FunctionDriftTests(unittest.TestCase):
    """RUM74 step 4: a unit that lists functions is judged on their text only."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.work = Path(self.tmp.name) / "work"
        (self.work / "core" / "mem").mkdir(parents=True)
        git(self.work, "init", "-q", "-b", "main")
        self.write(SOURCE)
        git(self.work, "add", "-A")
        git(self.work, "commit", "-qm", "base")
        self.base = git(self.work, "rev-parse", "HEAD")
        self.component = Path(self.tmp.name) / "comp"
        (self.component / "engine").mkdir(parents=True)
        (self.component / "engine" / "prefix_bc.cpp").write_text("// ours\n")

    def write(self, text, message=None):
        (self.work / "core" / "mem" / "prefix.cpp").write_text(text)
        if message:
            git(self.work, "commit", "-qam", message)

    def drift(self, functions, pattern=None):
        lines = ['[[unit]]', 'name = "policies"', 'upstream-path = "core/mem/prefix.cpp"',
                 'functions = [' + ", ".join(f'"{f}"' for f in functions) + ']',
                 'owned-source = "engine/prefix_bc.cpp"', 'strategy = "replaced-function"',
                 f'base-commit = "{self.base}"', f'last-integrated = "{self.base}"']
        if pattern:
            lines.append(f"pattern = '{pattern}'")
        (self.component / "origins.toml").write_text("\n".join(lines) + "\n")
        target = git(self.work, "rev-parse", "HEAD")
        with mock.patch.object(pin_triage, "_origin_roots", return_value={"kv-cache": self.component}):
            (item,) = pin_triage.origin_drift("radiance", self.work / ".git", target, root=Path("/unused"))
        return item

    def test_function_text_finds_each_definition_and_skips_declarations(self):
        self.assertEqual([len(t.splitlines()) for t in pin_triage.function_text(SOURCE, "PrefixCache::trim_sparing")], [1, 4])
        self.assertEqual(pin_triage.function_text("int64_t PrefixCache::evict_lru(int64_t n);\n", "PrefixCache::evict_lru"), [])
        self.assertEqual(pin_triage.function_text(SOURCE, "Cache::size"), [])
        self.assertEqual(pin_triage.defined_functions(SOURCE),
                         ["PrefixCache::evict_lru", "PrefixCache::trim_sparing", "PrefixCache::size"])

    def test_unchanged_functions_are_clean(self):
        item = self.drift(["PrefixCache::evict_lru", "PrefixCache::trim_sparing"])
        self.assertEqual((item["state"], item["commits"]), ("clean", []))

    def test_a_change_elsewhere_in_the_file_stays_clean(self):
        self.write(SOURCE.replace("return map_.size();", "return int64_t(map_.size());"), "size: cast")
        self.assertEqual(self.drift(["PrefixCache::evict_lru"])["state"], "clean")

    def test_a_changed_function_is_a_candidate_with_its_commits(self):
        self.write(SOURCE.replace("lru_.pop_front();", "lru_.pop_front();\n    ++stats_.evictions;"), "evict: count")
        item = self.drift(["PrefixCache::evict_lru", "PrefixCache::trim_sparing"])
        self.assertEqual(item["state"], "candidate")
        self.assertIn("PrefixCache::evict_lru", item["reason"])
        self.assertNotIn("trim_sparing", item["reason"])
        self.assertIn("evict: count", item["commits"][0])

    def test_a_changed_overload_is_a_candidate(self):
        self.write(SOURCE.replace("if (restore) return 0;", "if (restore) return n / 2;"), "trim: restore")
        self.assertEqual(self.drift(["PrefixCache::trim_sparing"])["state"], "candidate")

    def test_a_removed_function_blocks(self):
        self.write(SOURCE.replace("int64_t PrefixCache::evict_lru(int64_t n) {\n    lru_.pop_front();\n    return n;\n}\n", ""),
                   "evict: removed")
        item = self.drift(["PrefixCache::evict_lru"])
        self.assertEqual(item["state"], "blocked")
        self.assertIn("1 definition(s) at the last integrated commit, 0 at the target", item["reason"])

    def test_a_removed_overload_blocks(self):
        self.write(SOURCE.replace("int64_t PrefixCache::trim_sparing(int64_t n) { return n; }\n", ""), "trim: one")
        self.assertEqual(self.drift(["PrefixCache::trim_sparing"])["state"], "blocked")

    def test_a_function_that_starts_matching_the_pattern_is_a_candidate(self):
        pattern = r"\blru_\.|\bmap_\.(emplace|erase)\b"
        self.assertEqual(self.drift(["PrefixCache::evict_lru"], pattern)["state"], "clean")
        self.write(SOURCE.replace("return map_.size();", "map_.erase(map_.begin());\n    return map_.size();"), "size: erase")
        item = self.drift(["PrefixCache::evict_lru"], pattern)
        self.assertEqual(item["state"], "candidate")
        self.assertIn("PrefixCache::size", item["reason"])

    def test_an_empty_function_list_blocks(self):
        self.assertIn("non-empty list", self.drift([])["reason"])


if __name__ == "__main__":
    unittest.main()
