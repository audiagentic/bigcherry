"""Release notes generator and the release-please wiring it feeds."""

from __future__ import annotations

import json
import re
import sys
import tempfile
import tomllib
import unittest
from unittest import mock
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bigcherry.core import engines  # noqa: E402
from bigcherry.release import notes, release_line  # noqa: E402

_REPO = Path(__file__).resolve().parents[3]


class ReleaseNotesTests(unittest.TestCase):
    def test_radiance_public_notes_match_the_four_released_records(self):
        for pin in ("v1.7.0", "v1.8.0", "v1.14.0", "v1.16.0"):
            with self.subTest(pin=pin):
                record = json.loads((_REPO / "releases" / f"{pin}.json").read_text(encoding="utf-8"))
                major = int(pin[1:].replace(".", ""))
                label = f"bc-radiance-{major}.0.0"
                expected = (_REPO / "docs" / "releases" / "notes" / f"{label}.md").read_text(encoding="utf-8")
                output = notes.render_radiance_release(label, pin, record)
                self.assertEqual(output, expected)
                self.assertLess(len(output), 1500)
                self.assertNotIn("Bump record", output)
                self.assertNotIn("completion gate", output)
                self.assertNotIn("binary_sha256", output)
                self.assertNotIn("pin-status:", output)

    def test_radiance_summary_is_required_and_rejects_gate_output(self):
        record = {"revision": "123456789abcdef0", "notes": "completion gate: PRIVATE LOG"}
        with self.assertRaisesRegex(notes.ReleaseNotesError, "public_summary"):
            notes.render_radiance_release("bc-radiance-1160.0.0", "v1.16.0", record)
        for body in ("text without a Markdown heading",
                     "## Measurements\n" + "a" * 2500,
                     "## Validation\n\npin-status: local\n  vendor HEAD something",
                     "## Validation\n\nbuild_plan_id=abcdef",
                     "## Validation\n\nbinary_sha256=abcdef"):
            with self.subTest(body=body[:30]):
                with self.assertRaises(notes.ReleaseNotesError):
                    notes.render_radiance_release(
                        "bc-radiance-1160.0.0", "v1.16.0", {**record, "public_summary": body})
        clean = {"revision": "123456789abcdef0", "notes": "completion gate: PRIVATE LOG",
                 "public_summary": "## Changes\n\n- Ported kernel components."}
        text = notes.render_radiance_release("bc-radiance-1160.0.0", "v1.16.0", clean)
        self.assertIn("Ported kernel components", text)
        self.assertNotIn("PRIVATE LOG", text)

    def test_radiance_release_major_keeps_old_tags_and_orders_v2_pins(self):
        config = notes.load_config(_REPO, "radiance")
        revision = "123456789abcdef0"
        pins = {"1.17.0": 1170, "2.2.0": 2020, "2.2.1": 2021, "2.10.0": 2100, "3.0.0": 3000}
        for upstream, expected in pins.items():
            with self.subTest(upstream=upstream), mock.patch.object(
                notes, "_show", return_value=f'pinned = "{revision}"\npinned-version = "{upstream}"\n'
            ):
                pin = notes.pin_version(_REPO, config, revision)
                self.assertEqual(pin, notes.PinVersion(expected, upstream))
                self.assertEqual(notes.release_version(pin), f"{expected}.0.0")

    def test_radiance_release_major_refuses_versions_that_would_collide(self):
        config = notes.load_config(_REPO, "radiance")
        revision = "123456789abcdef0"
        for upstream in ("2.2.10", "2.100.0", "2.2", "2.2.0.1"):
            with self.subTest(upstream=upstream), mock.patch.object(
                notes, "_show", return_value=f'pinned = "{revision}"\npinned-version = "{upstream}"\n'
            ):
                with self.assertRaises(notes.ReleaseNotesError):
                    notes.pin_version(_REPO, config, revision)

    def test_radiance_render_does_not_read_ledger_or_dump_record_notes(self):
        config = notes.load_config(_REPO, "radiance")
        record = {"revision": "123456789abcdef0", "notes": "secret audit material",
                  "public_summary": "## Changes\n\n- Updated upstream pin."}
        with mock.patch.object(notes, "pin_version", return_value=notes.PinVersion(1160, "1.16.0")), \
                mock.patch.object(notes, "_show", return_value=json.dumps(record)), \
                mock.patch.object(notes, "previous_release_tag", side_effect=AssertionError("unexpected tag scan")), \
                mock.patch.object(notes, "ledger_events", side_effect=AssertionError("unexpected ledger read")):
            rendered = notes.render(_REPO, config, "v1.16.0")
        self.assertIn("Updated upstream pin", rendered)
        self.assertNotIn("secret audit material", rendered)

    def test_config_loads_and_names_the_llamacpp_release_line(self):
        config = notes.load_config(_REPO, "llamacpp")
        self.assertEqual(config.tag_prefix, "bc-llamacpp-")
        self.assertIn("validated-enhancements", config.build_patch_sets)
        self.assertTrue(config.ledger_sections)
        # the engine's own recipes file and patch tree, from its engine.toml
        self.assertEqual((config.recipes, config.patches, config.upstream_name),
                         ("config/recipes.toml", "engines/llamacpp/patches", "llama.cpp"))

    def test_radiance_has_its_own_release_line(self):
        config = notes.load_config(_REPO, "radiance")
        self.assertEqual(config.tag_prefix, "bc-radiance-")
        recipe = tomllib.loads((_REPO / config.recipes).read_text(encoding="utf-8"))
        self.assertEqual(config.build_patch_sets, tuple(recipe["source"]["radiance"]["patch-sets"]))
        self.assertEqual((config.recipes, config.patches, config.upstream_name),
                         ("engines/radiance/recipes.toml", "engines/radiance/patches", "radiance"))
        self.assertIn("engines/radiance", config.owned_paths)

    def test_an_engine_without_a_release_line_is_refused_clearly(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "config").mkdir()
            text = (_REPO / "config" / "release.toml").read_text(encoding="utf-8")
            (root / "config" / "release.toml").write_text(
                text.replace("[engine.radiance]", "[engine.other]"), encoding="utf-8")
            with self.assertRaisesRegex(notes.ReleaseNotesError, r"no \[engine.radiance\] release line"):
                notes.load_config(root, "radiance")

    def test_events_belong_to_the_engine_whose_files_they_list(self):
        llama, radiance = notes.load_config(_REPO, "llamacpp"), notes.load_config(_REPO, "radiance")
        cases = {
            "radiance": {"files": ["engines/radiance/patches/rad0001/patch.py", "tools/tests/x.py"]},
            "radiance-lab": {"files": ["tools/lab/radiance/helper-ab.json"]},
            "radiance-docs": {"files": ["docs/reference/engines/radiance/README.md"]},
            "llamacpp": {"files": ["engines\\llamacpp\\patches\\1340_x\\patch.py"]},
            "llamacpp-recipes": {"files": ["config/recipes.toml"]},
            "both": {"files": ["engines/llamacpp/overlay/a.h", "engines/radiance/recipes.toml"]},
            "platform": {"files": ["tools/bigcherry/release/notes.py", ".github/workflows/x.yml"]},
            "no-files": {"files": []},
            "sibling-prefix": {"files": ["engines/radiance-extra/a.py"]},
        }
        got = {name: (notes.event_belongs(e, llama), notes.event_belongs(e, radiance)) for name, e in cases.items()}
        self.assertEqual(got, {
            "radiance": (False, True), "radiance-lab": (False, True), "radiance-docs": (False, True),
            "llamacpp": (True, False), "llamacpp-recipes": (True, False), "both": (True, True),
            "platform": (False, False), "no-files": (False, False), "sibling-prefix": (False, False),
        })

    def test_ledger_events_for_an_engine_keep_only_its_events_after_the_previous_release(self):
        ledger = "\n".join(json.dumps(e) for e in (
            {"event-id": "chg_20260901_000000_a_1", "files": ["engines/radiance/a.py"]},
            {"event-id": "chg_20261001_000000_b_2", "files": ["engines/radiance/b.py"]},
            {"event-id": "chg_20261002_000000_c_3", "files": ["engines/llamacpp/c.py"]},
            {"event-id": "chg_20261003_000000_d_4", "files": ["tools/d.py"]},
        ))
        config = notes.load_config(_REPO, "radiance")
        after = datetime(2026, 9, 15, tzinfo=timezone.utc)
        with mock.patch.object(notes, "_show", return_value=ledger):
            events = notes.ledger_events(Path("/repo"), config, "HEAD", after)
        self.assertEqual([e["event-id"] for e in events], ["chg_20261001_000000_b_2"])

    def test_patch_changes_read_the_engines_own_patch_tree(self):
        config = notes.ReleaseConfig(
            engine="radiance", upstream_name="radiance", tag_prefix="bc-radiance-", notes_dir="notes",
            ledger="ledger", release_records="releases", recipes="engines/radiance/recipes.toml",
            patches="engines/radiance/patches", build_patch_sets=(), fallback_prefixes=(), version_source="build-tag", owned_paths=(), ledger_sections=(),
        )
        seen = []

        def fake_git(repo_root, *args, check=True):
            seen.append(args)
            return ""

        with mock.patch.object(notes, "_git", side_effect=fake_git), mock.patch.object(notes, "_show", return_value=None):
            notes.patch_changes(Path("/repo"), config, "old", "new")
        self.assertIn(("ls-tree", "-d", "--name-only", "old:engines/radiance/patches"), seen)
        self.assertIn(("diff", "--name-only", "old", "new", "--", "engines/radiance/patches"), seen)

    def test_event_time_uses_the_timestamp_and_falls_back_to_the_event_id(self):
        self.assertEqual(notes._event_time({"timestamp-utc": "2026-10-05T08:25:39Z", "event-id": "chg_x"}),
                         datetime(2026, 10, 5, 8, 25, 39, tzinfo=timezone.utc))
        self.assertEqual(notes._event_time({"event-id": "chg_20260813_093846_some-slug_1234"}),
                         datetime(2026, 8, 13, 9, 38, 46, tzinfo=timezone.utc))

    def test_ledger_filter_keeps_only_events_after_the_previous_release(self):
        events = [{"event-id": "chg_20260901_000000_a_1", "change-class": "feature"},
                  {"event-id": "chg_20261001_000000_b_2", "change-class": "feature"}]
        after = datetime(2026, 9, 15, tzinfo=timezone.utc)
        kept = [e for e in events if notes._event_time(e) > after]
        self.assertEqual([e["event-id"] for e in kept], ["chg_20261001_000000_b_2"])

    def test_previous_release_uses_newest_creator_date_across_tag_families(self):
        config = notes.ReleaseConfig(
            engine="llamacpp", upstream_name="llama.cpp",
            tag_prefix="bc-llamacpp-", notes_dir="notes", ledger="ledger", release_records="releases",
            recipes="recipes", patches="patches", build_patch_sets=(), fallback_prefixes=("bc-llamacpp-b",),
            version_source="build-tag", owned_paths=(), ledger_sections=(),
        )
        listing = "bc-llamacpp-11552.1.1\nbc-llamacpp-b11474-r9\n"
        with mock.patch.object(notes, "_git", return_value=listing) as git:
            self.assertEqual(
                notes.previous_release_tag(Path("/repo"), config, "bc-llamacpp-11552.2.0", "HEAD"),
                "bc-llamacpp-11552.1.1",
            )
        git.assert_called_once_with(
            Path("/repo"), "tag", "--merged", "HEAD", "--sort=-creatordate", "--list",
            "bc-llamacpp-*", "bc-llamacpp-b*",
        )


class ReleasePleaseWiringTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((_REPO / "release-please-config.json").read_text(encoding="utf-8"))
        self.manifest = json.loads((_REPO / ".release-please-manifest.json").read_text(encoding="utf-8"))
        self.workflow = (_REPO / ".github/workflows/release-please.yml").read_text(encoding="utf-8")

    def test_each_release_line_has_its_own_component_and_tag(self):
        packages = self.config["packages"]
        self.assertEqual(sorted(packages), [".", "engines/llamacpp", "engines/radiance"])
        self.assertEqual(packages["engines/llamacpp"]["component"], "bc-llamacpp")
        self.assertEqual(packages["."]["component"], "bc-platform")
        # an engine-only commit must not also move the platform line, and neither may an engine's generated release notes
        # (committed outside engines with a Release-As footer: they once forced the platform PR to 11552.0.0)
        self.assertEqual(packages["."]["exclude-paths"], ["engines", "layouts", "docs/releases/notes"])
        self.assertTrue(self.config["separate-pull-requests"])
        self.assertTrue(self.config["include-component-in-tag"])
        self.assertFalse(self.config["include-v-in-tag"])
        self.assertEqual(self.config["tag-separator"], "-")
        # the release tooling and release-please must agree on the llama.cpp line's tag
        self.assertEqual(notes.load_config(_REPO, "llamacpp").tag_prefix, packages["engines/llamacpp"]["component"] + "-")
        # an engine's release-please package is derived from its layout, and has to exist in the config
        self.assertEqual(engines.load(_REPO, "llamacpp").release_package(), "engines/llamacpp")
        self.assertIn(engines.load(_REPO, "llamacpp").release_package(), packages)
        # radiance has its own line, with the same changelog sections and settings as llama.cpp's
        radiance = packages[engines.load(_REPO, "radiance").release_package()]
        self.assertEqual(radiance["component"], "bc-radiance")
        self.assertEqual(notes.load_config(_REPO, "radiance").tag_prefix, radiance["component"] + "-")
        # release-as is present only between pin-release's notes and unpin phases (a release in flight)
        transient = ("component", "release-as")
        self.assertEqual({k: v for k, v in radiance.items() if k not in transient},
                         {k: v for k, v in packages["engines/llamacpp"].items() if k not in transient})
        self.assertTrue((_REPO / "engines" / "radiance" / radiance["changelog-path"]).is_file())

    def test_manifest_versions(self):
        self.assertEqual(sorted(self.manifest), [".", "engines/llamacpp", "engines/radiance"])
        # This manifest records the last published line. The recipe may be ahead during a pin bump.
        pinned = tomllib.loads((_REPO / "engines" / "radiance" / "recipes.toml").read_text(encoding="utf-8"))["pinned"]
        pin = notes.pin_version(_REPO, notes.load_config(_REPO, "radiance"), pinned)
        self.assertRegex(self.manifest["engines/radiance"], r"^\d+\.\d+\.\d+$")
        # a major already published past the pin is accepted only for that major (release_line.ACCEPTED_OVERRUN_MAJORS)
        major = int(self.manifest["engines/radiance"].split(".")[0])
        if major != release_line.ACCEPTED_OVERRUN_MAJORS.get("engines/radiance"):
            self.assertLessEqual(major, pin.major)
        # the llama.cpp line's major is a llama build number; the platform line is a plain semantic version
        self.assertRegex(self.manifest["engines/llamacpp"], r"^\d{4,6}\.\d+\.\d+$")
        self.assertRegex(self.manifest["."], r"^\d{1,3}\.\d+\.\d+$")

    def test_workflow_adds_the_readable_tag_and_publishes_the_generated_notes(self):
        prefix = notes.load_config(_REPO, "llamacpp").tag_prefix
        self.assertIn("steps.release.outputs['engines/llamacpp--release_created'] == 'true'", self.workflow)
        self.assertIn("steps.release.outputs['engines/llamacpp--major']", self.workflow)
        # readable tag: <prefix>b<build>-r<N>, N = releases at that build before this one
        self.assertIn(f'count=$(git tag --list "{prefix}${{LLAMA_BUILD}}.*" | wc -l)', self.workflow)
        self.assertIn(f'readable="{prefix}b${{LLAMA_BUILD}}-r$((count - 1))"', self.workflow)
        self.assertIn('notes="docs/releases/notes/${RP_TAG}.md"', self.workflow)
        self.assertIn('--title "${readable}" --notes-file "${notes}"', self.workflow)
        self.assertIn("steps.release.outputs['.--release_created'] == 'true'", self.workflow)
        self.assertTrue(re.search(r"branches:\s*\[main\]", self.workflow))
        self.assertEqual(notes.load_config(_REPO, "llamacpp").notes_dir, "docs/releases/notes")


if __name__ == "__main__":
    unittest.main()
