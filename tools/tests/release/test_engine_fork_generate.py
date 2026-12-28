"""Local Git object and publication checks. No remotes or GPU."""

import inspect
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from bigcherry.release import engine_fork as fork
from bigcherry.release import engine_fork_sync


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

    def packaged_base(self):
        """An "upstream" with an executable build script and a readme, and one edit of the script."""
        (self.repo / "README.md").write_text("upstream words\n")
        (self.repo / "build.sh").write_text("#!/bin/sh\none\n")
        fork.git(self.repo, "add", "README.md", "build.sh")
        fork.git(self.repo, "update-index", "--chmod=+x", "build.sh")
        base = fork.commit(self.repo, fork.oid(self.repo, "write-tree"), [], "1700000000", "base")
        return base, [{"file": "build.sh", "name": "bc", "old": "one\n", "new": "two\n"}]

    def test_packaging_is_the_declared_edits_and_nothing_else(self):
        base, edits = self.packaged_base()
        head = fork.packaging_commit(self.root, self.repo, base, edits, "1700000000")
        front = "front\n"
        settings = {"own": ["tool"], "prefix": "bigcherry"}
        tree = fork.product_tree(self.repo, self.root, self.release, head, settings, {}, front)
        fork.check_packaging(self.repo, base, tree, edits, "bigcherry", front)
        self.assertTrue(fork.git(self.repo, "ls-tree", tree, "--", "build.sh").startswith(b"100755"))
        self.assertEqual(fork.git(self.repo, "show", f"{tree}:build.sh"), b"#!/bin/sh\ntwo\n")

        def altered(path, data, mode):
            fork.git(self.repo, "read-tree", tree)
            fork.git(self.repo, "update-index", "--add", "--cacheinfo", mode, fork.oid_of(self.repo, data), path)
            return fork.oid(self.repo, "write-tree")

        for bad, message in ((altered("build.sh", b"#!/bin/sh\ntwo\nmore\n", "100755"), "differs from its declaration"),
                             (altered("build.sh", b"#!/bin/sh\ntwo\n", "100644"), "differs from its declaration"),
                             (altered("other", b"x", "100644"), "changed other files")):
            with self.assertRaisesRegex(fork.PublicationError, message):
                fork.check_packaging(self.repo, base, bad, edits, "bigcherry", front)
        # An edit that was not applied is a failure too.
        with self.assertRaisesRegex(fork.PublicationError, "changed other files"):
            fork.check_packaging(self.repo, base, altered("build.sh", b"#!/bin/sh\none\n", "100755"), edits,
                                 "bigcherry", front)

    def test_a_default_generate_adds_no_packaging(self):
        """The publisher takes the default: no packaging commit, no README section, no publication.json key."""
        base, edits = self.packaged_base()
        declared = 'x/fork/packaging.toml'
        (self.root / "x/fork").mkdir(parents=True)
        (self.root / declared).write_text('[[edit]]\nfile = "build.sh"\nname = "bc"\nold = "one\\n"\nnew = "two\\n"\n')
        fork.git(self.root, "add", declared)
        release = fork.commit(self.root, fork.oid(self.root, "write-tree"), [], "1700000000", "tool")
        step = lambda asked: fork.packaging_step(self.root, self.repo, release, "x", base, base, asked)
        self.assertEqual(step(False), ([], base, "", {}))
        found, head, note, info = step(True)
        self.assertEqual((found, fork.oid(self.repo, "show", "-s", "--format=%P %s", head)),
                         (edits, f"{base} BigCherry packaging"))
        self.assertIn("`build.sh`", note)
        self.assertEqual(info["packaging"]["commit"], head)
        self.assertRegex(info["packaging"]["sha256"], "^[0-9a-f]{64}$")
        self.assertIs(inspect.signature(fork.generate).parameters["packaging"].default, False)
        self.assertNotIn("packaging", inspect.getsource(engine_fork_sync))

    def test_front_page_goes_above_upstreams_readme_only(self):
        (self.repo / "README.md").write_text("upstream words\n")
        base = self.snapshot(self.repo, "upstream", "with a readme")
        fork.git(self.repo, "add", "README.md")
        base = fork.commit(self.repo, fork.oid(self.repo, "write-tree"), [base], "1700000000", "readme")
        settings = {"own": ["tool"], "prefix": "bigcherry"}
        front = fork.front_page("bc-radiance-1.2.3", "v1", "abc", "gfx1201;gfx906", True)
        tree = fork.product_tree(self.repo, self.root, self.release, base, settings, {}, front)
        page = fork.git(self.repo, "show", f"{tree}:README.md").decode()
        self.assertEqual(page, front + "upstream words\n")
        for text in ("BC Radiance 1.2.3", "bigcherry/docs/BIGCHERRY_FEATURES.md", "gfx1201;gfx906"):
            self.assertIn(text, page)
        self.assertEqual(
            fork.git(self.repo, "diff", "--name-only", base, tree).decode().split(), ["README.md", "bigcherry/tool"]
        )
        with self.assertRaises(ValueError):
            fork.product_tree(self.repo, self.root, self.release, base, settings, {}, "forbiddenword\n")
        self.assertNotIn("FEATURES", fork.front_page("bc-radiance-1.2.3", "v1", "abc", "gfx1201", False))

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
            {"build.sh": "#!/bin/bash\n"},
        )
        modes = fork.git(self.repo, "ls-tree", result + ":bigcherry")
        self.assertRegex(modes, rb"100755 blob [0-9a-f]+\tbuild.sh")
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
        components = fork.release_components(path.parents[2], "HEAD", declaration)
        fork.settings(declaration, components)
        components["extra"] = {}
        declaration["components"]["extra"] = "other/code"
        with self.assertRaises(ValueError):
            fork.settings(declaration, components)

    def test_experiment_flag_is_read_from_each_release(self):
        declaration = {
            "components": {"test": "src/test"},
            "build": {"repo-inputs": []},
            "fork": {"branch": "bc/{tag}", "own": ["src"], "prefix": "bigcherry"},
        }
        (self.root / "src/test").mkdir(parents=True)
        self.snapshot(self.root, "src/common", "shared")
        self.snapshot(self.root, "src/test/LICENSE.private", "private")
        first = self.snapshot(
            self.root, "src/test/component.toml", "experimental = true"
        )
        second = self.snapshot(self.root, "src/test/component.toml", "name = 'test'")
        for release, visible in ((first, False), (second, True)):
            components = fork.release_components(self.root, release, declaration)
            settings = fork.settings(declaration, components)
            notes = fork.licence_notes(self.root, release, settings)
            self.assertEqual("LICENSE.private" in notes, visible)
            tree = fork.product_tree(
                self.repo, self.root, release, self.base, settings, {}
            )
            entries = fork.git(
                self.repo, "ls-tree", "-r", tree, "--", "bigcherry/src/test"
            )
            self.assertEqual(bool(entries), visible)
        declaration["fork"]["exclude"] = ["src/test"]
        with self.assertRaisesRegex(fork.PublicationError, "missing build input"):
            fork.settings(declaration, components)

    def test_patch_file_sections(self):
        start = self.snapshot(self.repo, "gone", "same contents")
        self.snapshot(self.repo, "upstream", "modified")
        (self.repo / "gone").unlink()
        fork.git(self.repo, "add", "gone")
        end = self.snapshot(self.repo, "new file", "same contents")
        self.assertEqual(
            fork.patch_file_lists(self.repo, start, end),
            "## Modified upstream files\n\n- `upstream`\n\n"
            "## Files added by the patches\n\n- `new file`\n\n"
            "## Removed upstream files\n\n- `gone`",
        )
        self.assertEqual(fork.patch_file_lists(self.repo, end, end), "")
        self.assertEqual(
            fork.patch_file_lists(self.repo, self.base, start),
            "## Files added by the patches\n\n- `gone`",
        )

    def test_public_tree_omits_layouts_and_heat(self):
        root = Path(__file__).resolve().parents[3]
        declaration = tomllib.loads((root / "engines/radiance/engine.toml").read_text())
        components = fork.release_components(root, "HEAD", declaration)
        settings = fork.settings(declaration, components)
        notes = fork.licence_notes(root, "HEAD", settings)
        self.assertIn("Apache License 2.0", notes)
        self.assertIn("third_party/LICENSE.tomlplusplus", notes)
        self.assertIn("third_party/nlohmann/LICENSE.MIT", notes)
        script = fork.engine_fork_build.render(declaration, components)
        tree = fork.product_tree(
            self.repo, root, "HEAD", self.base, settings, {"build.sh": script}
        )
        names = (
            fork.git(self.repo, "ls-tree", "-rz", "--name-only", tree + ":bigcherry")
            .decode()
            .split("\0")
        )
        for name, path in declaration["components"].items():
            if components[name].get("experimental"):
                self.assertFalse(any(file.startswith(path + "/") for file in names))
                self.assertNotIn(path, script)
        self.assertIn("engines/radiance/components/serving/config_loader.cpp", names)
        self.assertIn(
            "engines/radiance/components/serving/contract/serving.toml", names
        )
        for name in names:
            self.assertFalse(name.startswith("tools/tests/fixtures/calibration/"), name)
            self.assertFalse(
                {"configs", "heat", "release_testdata"}.intersection(Path(name).parts),
                name,
            )
            self.assertFalse(
                name.endswith(
                    (
                        ".heat",
                        ".hot-first",
                        ".tar.gz",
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

    def test_build_script_for_a_release_without_a_build_table(self):
        """Releases up to 2130.5.0: moe-remote declares no [build]; the publisher still renders them."""
        root = Path(__file__).resolve().parents[3]
        declaration = tomllib.loads((root / "engines/radiance/engine.toml").read_text())
        components = fork.release_components(root, "HEAD", declaration)
        del components["moe-remote"]["build"]
        script = fork.engine_fork_build.render(declaration, components)
        self.assertIn('cmake --build "$out" --target r3_moe_worker libr3moe\n', script)
        self.assertNotIn('dir="$out/components/"moe-remote', script)

    def test_feature_page_links_are_absolute(self):
        path = self.root / "docs/reference/engines/radiance/BIGCHERRY_FEATURES.md"
        self.assertIsNone(fork.public_page(self.root, self.release, "radiance", "bc-radiance-1.0.0"))  # an older release
        path.parent.mkdir(parents=True)

        def page(text):
            path.write_text(text)
            fork.git(self.root, "add", "docs")
            release = fork.commit(self.root, fork.oid(self.root, "write-tree"), [], "1700000000", "page")
            return fork.public_page(self.root, release, "radiance", "bc-radiance-1.0.0")

        base = "https://github.com/audiagentic/bigcherry/blob/bc-radiance-1.0.0/docs/"
        self.assertEqual(page("[a](../../../evidence/e.md) [b](SETTINGS.md#x) [c](#y) [d](https://example.org)"),
                         f"[a]({base}evidence/e.md) [b]({base}reference/engines/radiance/SETTINGS.md#x) [c](#y) "
                         "[d](https://example.org)")
        with self.assertRaisesRegex(fork.PublicationError, "cannot be published"):
            page("[a](../../../../../secret)")

    def test_private_text_in_a_generated_file_is_refused(self):
        with self.assertRaisesRegex(fork.PublicationError, "private text"):
            self.generate(notes="forbiddenword")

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
            fork.settings({}, {})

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
