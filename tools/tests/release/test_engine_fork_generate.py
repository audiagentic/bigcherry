"""Local Git object and publication checks. No remotes or GPU."""

import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from bigcherry.release import engine_fork as fork


class Generator(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.repo = self.root / "out"
        self.repo.mkdir()
        for path in (self.root, self.repo):
            fork.git(path, "init", "-q")
        terms = patch.object(
            fork.forbidden_terms, "configured_terms", return_value=["forbiddenword"]
        )
        terms.start()
        self.addCleanup(terms.stop)
        self.base = self.snapshot(self.repo, "upstream", "pristine")
        self.release = self.snapshot(self.root, "tool", "public")

    def snapshot(self, path, name, text):
        (path / name).write_text(text)
        fork.git(path, "add", name)
        tree = fork.oid(path, "write-tree")
        return fork.commit(path, tree, [], "1700000000", "test")

    def generate(self, previous=None, patched=None, notes="no bundle"):
        p = patched or self.base
        tree = fork.product_tree(
            self.repo,
            self.root,
            self.release,
            p,
            {"own": ["tool"], "prefix": "bigcherry"},
            {},
        )
        return fork.release_objects(
            self.root,
            self.repo,
            self.release,
            "bc-radiance-1.0.0",
            "bc/v1",
            previous,
            p,
            tree,
            "https://example.org",
            notes,
            "BC Radiance 2.12.1-r4",
        )

    def test_deterministic_and_parent_order(self):
        first = self.generate()
        self.assertEqual(first, self.generate())
        second, _ = self.generate(first[0])
        self.assertEqual(
            fork.oid(self.repo, "show", "-s", "--format=%P", second), first[0]
        )
        fork.git(self.repo, "read-tree", self.base)
        changed = self.snapshot(self.repo, "new", "another patch")
        third, _ = self.generate(second, changed)
        self.assertEqual(
            fork.oid(self.repo, "show", "-s", "--format=%P", third),
            f"{second} {changed}",
        )
        fourth, _ = self.generate(third)
        self.assertFalse(fork.git(self.repo, "ls-tree", fourth, "new"))

    def test_modes_and_links(self):
        (self.root / "tool").chmod(0o755)
        (self.root / "link").symlink_to("tool")
        fork.git(self.root, "add", "tool", "link")
        tree = fork.oid(self.root, "write-tree")
        result = fork.product_tree(
            self.repo,
            self.root,
            tree,
            self.base,
            {"own": ["tool", "link"], "prefix": "bigcherry"},
            {},
        )
        modes = fork.git(self.repo, "ls-tree", result + ":bigcherry")
        self.assertIn(b"100755", modes)
        self.assertIn(b"120000", modes)

    def test_private_content_and_missing_list(self):
        with self.assertRaises(ValueError):
            self.generate(notes="forbiddenword")
        self.release = self.snapshot(self.root, "tool", "forbiddenword")
        with self.assertRaises(ValueError):
            self.generate()
        with (
            patch.object(fork.forbidden_terms, "configured_terms", return_value=[]),
            self.assertRaises(ValueError),
        ):
            fork.check_public(self.root, "public")

    def test_settings_cover_build(self):
        path = Path(__file__).resolve().parents[3] / "engines/radiance" / "engine.toml"
        declaration = tomllib.loads(path.read_text())
        fork.settings(declaration)
        declaration["components"]["extra"] = "other/code"
        with self.assertRaises(ValueError):
            fork.settings(declaration)

    def test_public_tree_omits_layouts_and_heat(self):
        root = Path(__file__).resolve().parents[3]
        declaration = tomllib.loads((root / "engines/radiance/engine.toml").read_text())
        tree = fork.product_tree(
            self.repo, root, "HEAD", self.base, fork.settings(declaration), {}
        )
        names = (
            fork.git(self.repo, "ls-tree", "-rz", "--name-only", tree + ":bigcherry")
            .decode()
            .split("\0")
        )
        self.assertIn("engines/radiance/components/serving/config_loader.cpp", names)
        self.assertIn(
            "engines/radiance/components/serving/contract/serving.toml", names
        )
        for name in names:
            self.assertFalse(name.startswith("tools/tests/fixtures/calibration/"), name)
            self.assertFalse(
                {"configs", "heat", "release_testdata", "calibration"}.intersection(Path(name).parts),
                name,
            )
            self.assertFalse(
                name.endswith(
                    (
                        ".heat",
                        ".hot-first",
                        ".tar.gz",
                        "test_config_presets.inc",
                        "layout_manifests.txt",
                        "live_policy_derive.golden",
                        "live_policy_derive.golden",
                        "rsc02_resource_parity.json",
                        "example.flashnext-4gpu.json",
                        "example.lab-experiment.json",
                    )
                ),
                name,
            )
            if name.endswith((".yaml", ".yml")):
                self.assertIn(name, declaration["build"]["repo-inputs"])

    def test_source_must_match_build_and_receipt(self):
        receipt = {
            "source_slice_id": fork.source_slice_id(
                upstream_revision="pin", tree_oid="good"
            ),
            "release_tag": "earlier",
        }
        fork.check_tree("good", {"source_tree_oid": "good"}, "pin", receipt)
        for actual, receipt in (("bad", None), ("good", {"source_slice_id": "bad"})):
            with self.assertRaises(ValueError):
                fork.check_tree(actual, {"source_tree_oid": "good"}, "pin", receipt)

    def test_own_byte_change_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "own file mismatch"):
            fork.product_tree(
                self.repo,
                self.root,
                self.release,
                self.base,
                {"own": ["tool"], "prefix": "bigcherry"},
                {"tool": "publix"},
            )

    def test_unconfigured_release_is_ineligible(self):
        with self.assertRaises(ValueError):
            fork.settings({})

    def test_color_cannot_hide_added_text(self):
        fork.git(self.repo, "config", "color.ui", "always")
        self.release = self.snapshot(self.root, "tool", "forbiddenword")
        with self.assertRaisesRegex(ValueError, "private text"):
            self.generate()

    def test_carriage_return_cannot_hide_added_text(self):
        self.release = self.snapshot(self.root, "tool", "visible\rforbiddenword")
        with self.assertRaisesRegex(ValueError, "private text"):
            self.generate()

    def test_shallow_refused(self):
        fork.require_full(self.repo)
        (self.repo / ".git/shallow").write_text(self.base + "\n")
        with self.assertRaisesRegex(ValueError, "shallow"):
            fork.require_full(self.repo)
