"""GLM03 (rad0120): `kvfirst` in --tp-ownership, a KV head copied to two ranks.

Card-free. Applies the serving chain and rad0120 to the pinned Radiance source (set RADIANCE_SRC when the checkout is not
found), then compiles geom_from's ownership block, as patched, around a minimal Geom and runs specs through it.
"""
from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import unittest
from pathlib import Path

from glm03_harness import GLIMMER, HARNESS

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _vtp_promotion_support import CANDIDATE_COMMIT, apply_all, load_patch_files, recipe as read_recipe
from _vtp_promotion_support import radiance_checkout

NAME = "rad0120_glm03_kvfirst"


class Glimmer3RankSpecTests(unittest.TestCase):
    def test_metadata_and_experiment(self):
        with (REPO / "engines/radiance/patches" / NAME / "patch.toml").open("rb") as f:
            meta = tomllib.load(f)
        with (REPO / "engines/radiance/recipes.toml").open("rb") as f:
            recipe = tomllib.load(f)
        self.assertEqual((meta["order"], meta["state"]), (120, "validated"))
        self.assertEqual(recipe["experiment"]["glm03-kvfirst"]["patches"], [])
        self.assertIn(NAME, recipe["patch-set"]["serving-core"]["patches"])

    def test_no_model_is_built_in(self):
        for f in load_patch_files(NAME):
            for e in f.edits:
                if e.id == "glm03-config-test":
                    continue
                for literal in ("glimmer", "7424", "19968", "202048"):
                    self.assertNotIn(literal, e.text.lower(), (e.id, literal))

    def test_specs_through_the_patched_geometry(self):
        checkout, cxx = radiance_checkout(), shutil.which("g++") or shutil.which("clang++")
        if checkout is None or cxx is None:
            self.skipTest("needs the pinned Radiance checkout (RADIANCE_SRC) and a C++ compiler")
        # rad0120 is in the production chain: the pinned source, the whole chain, then rad0120 again (already applied)
        chain = read_recipe()["patch-set"]["serving-core"]["patches"]
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as temp:
            root = Path(temp)
            tar = subprocess.run(["git", "-C", str(checkout), "archive", "--format=tar", CANDIDATE_COMMIT], check=True,
                                 capture_output=True).stdout
            with tarfile.open(fileobj=io.BytesIO(tar)) as archive:
                archive.extractall(root, filter="data")
            for name in chain:
                done = apply_all(load_patch_files(name), root)
                self.assertTrue(all(f.ok for f in done), (name, done))
            mine = load_patch_files(NAME)
            again = apply_all(mine, root)
            self.assertTrue(all(f.ok and all(e.status == "already-applied" for e in f.results) for f in again), again)
            arch = (root / "arch/common/rad_arch.h").read_text()
            self.assertIn("if (target.kv_copied)", arch)
            self.assertIn('"kvfirst", "shx" }', arch)
            helpers = arch[arch.index("inline bool bc_own_spec_ok"):arch.index("/* BC_VTP14_N2_LINEAR_HEADS")]
            start = arch.index("    /* BC_VTP14_N2_GEOM_OWNED")
            block = arch[start:arch.index("    int s;\n    /* The attention world", start)]
            with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
                src, exe = Path(d) / "own.cpp", Path(d) / "own"
                src.write_text(HARNESS % (helpers, block))
                built = subprocess.run([cxx, "-std=c++17", "-O0", "-o", str(exe), str(src)], capture_output=True, text=True)
                self.assertEqual(built.returncode, 0, built.stderr[-4000:])

                def run(spec, world=3, heads=32, kv=2, ffn=19968):
                    return subprocess.run([str(exe), spec, str(world), str(heads), str(kv), str(ffn)],
                                          capture_output=True, text=True, timeout=10)

                got = run(GLIMMER)
                self.assertEqual(got.stdout.splitlines(), [
                    "q=8@0 kv=1@0 kvoff=0 ff=7424@0 copied=1 firsts=0,0,1",
                    "q=8@8 kv=1@0 kvoff=0 ff=7424@7424 copied=1 firsts=0,0,1",
                    "q=16@16 kv=1@1 kvoff=128 ff=5120@14848 copied=1 firsts=0,0,1",
                ], got.stderr)
                # a spec without kvfirst splits exactly as before: the dense 27B's (64 query / 4 KV heads here, 17408 rows)
                got = run("kv=1,1,2;ffn=5120,4864,7424", heads=16, kv=4, ffn=17408)
                self.assertEqual(got.stdout.splitlines(), [
                    "q=4@0 kv=1@0 kvoff=0 ff=5120@0 copied=0 firsts=0,1,2",
                    "q=4@4 kv=1@1 kvoff=128 ff=4864@5120 copied=0 firsts=0,1,2",
                    "q=8@8 kv=2@2 kvoff=256 ff=7424@9984 copied=0 firsts=0,1,2",
                ], got.stderr)
                ffn = "ffn=7424,7424,5120"
                refused = {
                    f"kv=1,1,1;{ffn}": "must sum",                 # without kvfirst the Glimmer shape has no split
                    f"kv=1,1;q=8,24;ffn=9984,9984": "need one count a rank",
                    f"kv=1,0,1;q=16,8,8;{ffn}": "every share must be positive",
                    f"kv=1,1,1;kvfirst=0,0,1;{ffn}": "q beside it",
                    f"kv=1,1,1;kvfirst=0,1;q=8,8,16;{ffn}": "one first KV head a rank",
                    f"kv=1,1,1;kvfirst=0,0,2;q=8,8,16;{ffn}": "run past",
                    f"kv=1,1,1;kvfirst=0,1,1;q=8,8,16;{ffn}": "lie outside",
                    f"kv=1,1,1;kvfirst=0,0,0;q=8,8,16;{ffn}": "lie outside",   # head 1 held by no rank
                    f"kv=2,1,1;kvfirst=0,0,1;q=8,8,16;{ffn}": "none of its query heads reads",
                    f"kv=1,1,1;kvfirst=0,0,1;q=8,8,8;{ffn}": "must sum",
                    f"kv=1,1,1;kvfirst=0,0,1;q=8,8,999999999999999999999;{ffn}": "lie outside",
                    f"kv=1,1,1;kvfirst=;q=8,8,16;{ffn}": "whole head numbers",
                    f"kv=1,1,1;kvfirst=0,0,1;kvfirst=0,0,1;q=8,8,16;{ffn}": "whole head numbers",
                }
                for spec, reason in refused.items():
                    got = run(spec)
                    self.assertEqual(got.stdout.strip(), "refused -1", spec)
                    self.assertIn(reason, got.stderr, spec)


if __name__ == "__main__":
    unittest.main()
