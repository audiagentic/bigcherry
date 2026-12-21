"""GLM10 patch mechanics, composed against the pinned serving source in memory."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tomllib
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bigcherry.patch import patchset, registry
from bigcherry.patcher import apply_patch
from _vtp_promotion_support import CANDIDATE_COMMIT, recipe
from test_vtp14_n1_rank_code_selection import radiance_checkout

NAME = "rad0128_glm10_pipelined_prefill"
PACKAGES = REPO / "engines/radiance/patches"


class GlimmerPipelineTests(unittest.TestCase):
    def test_registration(self):
        with (PACKAGES / NAME / "patch.toml").open("rb") as handle:
            meta = tomllib.load(handle)
        data = recipe()
        self.assertEqual(meta["state"], "validated")
        self.assertEqual(meta["order"], 128)
        self.assertIn("GLM10", meta["plan-ids"])
        self.assertIn("rad0121_glm04_museglimmer_owned", meta["requires"])
        self.assertIn("rad0052_b16_kv_geometries", meta["requires"])
        self.assertEqual(data["experiment"]["glm10-pipelined-prefill"]["patches"], [])
        self.assertIn(NAME, data["patch-set"]["serving-core"]["patches"])

    def test_composition_replay_and_fail_closed_anchors(self):
        checkout = radiance_checkout()
        if checkout is None:
            self.skipTest("set RADIANCE_SRC to a checkout containing the pinned source")
        data = recipe()
        selected = list(dict.fromkeys(
            patch
            for group in data["source"]["radiance"]["patch-sets"]
            for patch in data["patch-set"][group]["patches"]
        ))
        selected.append(NAME)
        resolved = patchset.resolve_exact(
            "radiance", tuple(dict.fromkeys(selected)), directory=PACKAGES
        )
        reg = registry.load_registry("radiance", PACKAGES)
        groups = [
            (
                module.patch_id,
                registry.load_implementation(
                    "radiance", reg.get(module.patch_id), root=PACKAGES
                ),
            )
            for module in resolved.modules
        ]
        names = [name for name, _ in groups]
        self.assertGreater(
            names.index(NAME), names.index("rad0121_glm04_museglimmer_owned")
        )
        self.assertGreater(
            names.index(NAME), names.index("rad0052_b16_kv_geometries")
        )

        texts = {}
        created = {
            item.path for _, files in groups for item in files if item.create
        }
        for _, files in groups:
            for item in files:
                if item.path in texts:
                    continue
                shown = subprocess.run(
                    ["git", "-C", os.fspath(checkout), "show",
                     f"{CANDIDATE_COMMIT}:{item.path}"],
                    capture_output=True,
                    check=False,
                )
                if shown.returncode:
                    self.assertIn(item.path, created, shown.stderr.decode(errors="replace"))
                else:
                    texts[item.path] = shown.stdout.decode("utf-8")

        focal_before = None
        focal_files = None
        for name, files in groups:
            if name == NAME:
                focal_before = dict(texts)
                focal_files = files
            for item in files:
                result = apply_patch(item, REPO, dry_run=True, texts=texts)
                self.assertTrue(result.ok, (name, result))
                if name == NAME:
                    self.assertTrue(
                        all(e.status == "applied" for e in result.results),
                        (name, result),
                    )
        self.assertIsNotNone(focal_before)
        self.assertIsNotNone(focal_files)
        final = dict(texts)

        # Later prerequisites may replace an earlier patch's guarded output
        # (rad0114 changes rad0113's AQL hunk). Replay the focal patch on the
        # completed composition; the first pass above tests the entire chain.
        for item in focal_files:
            result = apply_patch(item, REPO, dry_run=True, texts=texts)
            self.assertTrue(result.ok, (NAME, result))
            self.assertTrue(
                all(e.status == "already-applied" for e in result.results),
                (NAME, result),
            )
        self.assertEqual(final, texts)

        plugin = next(
            item for item in focal_files
            if item.path == "arch/museglimmer/museglimmer.cpp"
        )
        original = focal_before[plugin.path]
        first = plugin.edits[0]
        matches = list(re.finditer(first.anchor, original, re.MULTILINE))
        self.assertEqual(len(matches), 1)
        match = matches[0]
        for mutated in (
            original[:match.start()] + original[match.end():],
            original + "\n" + match.group(0),
        ):
            trial = dict(focal_before)
            trial[plugin.path] = mutated
            result = apply_patch(plugin, REPO, dry_run=True, texts=trial)
            self.assertFalse(result.ok)
        self.assertEqual(final, texts)


if __name__ == "__main__":
    unittest.main()
