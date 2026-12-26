"""The runtime reuse digest changes with what can change the shipped bytes, and with nothing else."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bigcherry.core import engines, paths
from bigcherry.release import runtime_inputs as ri

ENV = {**os.environ, "GIT_AUTHOR_NAME": "Test", "GIT_AUTHOR_EMAIL": "test@example.invalid",
       "GIT_COMMITTER_NAME": "Test", "GIT_COMMITTER_EMAIL": "test@example.invalid"}
RELEASE_TAGS = ("bc-radiance-2110.11.0", "bc-radiance-2110.12.0", "bc-radiance-2110.12.1")


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env=ENV).stdout.strip()


def write(repo: Path, rel: str, text: str) -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def commit(repo: Path) -> None:
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "change")


def patch_toml(patch_id: str, order: int) -> str:
    return (f'schema = 1\nid = "{patch_id}"\norder = {order}\nstate = "validated"\nkind = "enhancement"\n'
            'origin = "local"\nbackend = "agnostic"\nplan-ids = ["T1"]\nrequires = []\nconflicts = []\n')


def patch_py(path: str, before: str, after: str) -> str:
    return ("import re\nfrom bigcherry.patcher import Edit, FilePatch\n"
            f"PATCH = FilePatch(path={path!r}, language='none', description='t', edits=(Edit(id='e', anchor=re.escape({before!r}), "
            f"mode='replace', text={after!r}, guard=re.escape({after!r}), expect_matches=1, rationale='t'),))\n")


class RuntimeInputsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        upstream = base / "upstream"
        upstream.mkdir()
        git(upstream, "init", "-q")
        git(upstream, "config", "uploadpack.allowReachableSHA1InWant", "true")
        write(upstream, "core/engine.cpp", "int engine = 1;\n")
        write(upstream, "tests/arch_test.cpp", "int test = 1;\n")
        write(upstream, "tests/selftest_util.h", "int util = 1;\n")
        write(upstream, "tools/selftest.cpp", '#include "../tests/selftest_util.h"\n')
        commit(upstream)
        pinned = git(upstream, "rev-parse", "HEAD")
        self.repo = repo = base / "repo"
        repo.mkdir()
        git(repo, "init", "-q")
        e = "engines/radiance"
        write(repo, f"{e}/engine.toml", f'upstream = "{upstream.as_posix()}"\n[components]\nkern = "{e}/components/kern"\n')
        write(repo, f"{e}/recipes.toml", self.recipes(pinned))
        self.pinned = pinned
        write(repo, f"{e}/components/kern/kernel.hip", "kernel v1\n")
        write(repo, f"{e}/shim/shim.h", "shim v1\n")
        write(repo, "layouts/radiance/production/a.yaml", 'cards: [0]\nheat: "@layouts/heat/a.bin"\n')
        write(repo, "layouts/radiance/test/b.yaml", "cards: [0]\n")
        write(repo, "layouts/radiance/heat/a.bin", "heat v1\n")
        write(repo, "layouts/radiance/index.toml", "[test.b]\npacked = false\n")
        write(repo, f"{e}/archs.yaml", "a: 1\n")
        write(repo, "config/release.toml", "x = 1\n")
        write(repo, f"{e}/patches/rad0001_lane/patch.toml", patch_toml("rad0001_lane", 1))
        write(repo, f"{e}/patches/rad0001_lane/patch.py", patch_py("core/engine.cpp", "int engine = 1;", "int engine = 2;"))
        commit(repo)
        self.before = ri.runtime_digest(repo)

    def recipes(self, pinned: str, patches: str = '"rad0001_lane"', experiment: str = "") -> str:
        return (f'pinned = "{pinned}"\npinned-version = "1.0.0"\n'
                f"[patch-set.core]\npatches = [{patches}]\n"
                '[source.radiance]\noverlay = false\npatch-sets = ["core"]\n'
                '[build.stock]\noptions = {}\n[stack.s]\nsdk = "7.2"\n'
                '[platform.linux-radiance]\nstack = "s"\noptions = { RAD_BUILD_TESTS = "OFF" }\n' + experiment)

    def digest(self) -> str:
        commit(self.repo)
        return ri.runtime_digest(self.repo)

    def test_docs_experiments_and_upstream_test_edits_reuse(self):
        e = "engines/radiance"
        write(self.repo, f"{e}/README.md", "read me\n")
        write(self.repo, f"{e}/components/kern/README.md", "read me\n")
        write(self.repo, f"{e}/components/kern/tests/t.cpp", "int t;\n")
        write(self.repo, f"{e}/components/loose/origins.toml", "# pin-triage record\n")
        write(self.repo, "config/README.md", "read me\n")
        self.assertEqual(self.digest(), self.before)
        write(self.repo, f"{e}/patches/rad0002_experiment/patch.toml", patch_toml("rad0002_experiment", 2))
        write(self.repo, f"{e}/patches/rad0002_experiment/patch.py", patch_py("core/engine.cpp", "int engine = 2;", "int engine = 3;"))
        write(self.repo, f"{e}/recipes.toml", self.recipes(self.pinned, experiment='[experiment.x]\npatches = ["rad0002_experiment"]\n'))
        self.assertEqual(self.digest(), self.before)
        # a lane patch that only edits an upstream test
        write(self.repo, f"{e}/patches/rad0003_test/patch.toml", patch_toml("rad0003_test", 3))
        write(self.repo, f"{e}/patches/rad0003_test/patch.py", patch_py("tests/arch_test.cpp", "int test = 1;", "int test = 2;"))
        write(self.repo, f"{e}/recipes.toml", self.recipes(self.pinned, '"rad0001_lane", "rad0003_test"'))
        with_test_patch = self.digest()
        write(self.repo, f"{e}/patches/rad0003_test/patch.py", patch_py("tests/arch_test.cpp", "int test = 1;", "int test = 5;"))
        self.assertEqual(self.digest(), with_test_patch)

    def test_a_layout_the_release_does_not_carry_reuses(self):
        write(self.repo, "layouts/radiance/test/b.yaml", "cards: [1]\n")
        self.assertEqual(self.digest(), self.before)

    def test_a_ref_from_before_the_layouts_folder_still_counts_its_configs_and_heat(self):
        write(self.repo, "engines/radiance/configs/c.yaml", 'heat: "@bundle/heat/c.bin"\n')
        write(self.repo, "tools/lab/radiance/heat/c.bin", "heat v1\n")
        first = self.digest()
        self.assertNotEqual(first, self.before)
        write(self.repo, "tools/lab/radiance/heat/c.bin", "heat v2\n")
        self.assertNotEqual(self.digest(), first)

    def test_kernel_config_and_lane_changes_do_not_reuse(self):
        e = "engines/radiance"
        seen = {self.before}
        for rel, text in ((f"{e}/components/kern/kernel.hip", "kernel v2\n"), (f"{e}/shim/shim.h", "shim v2\n"),
                          ("layouts/radiance/production/a.yaml", 'cards: [1]\nheat: "@layouts/heat/a.bin"\n'),
                          ("layouts/radiance/heat/a.bin", "heat v2\n"), (f"{e}/archs.yaml", "a: 2\n"), ("config/release.toml", "x = 2\n"),
                          (f"{e}/patches/rad0001_lane/patch.py", patch_py("core/engine.cpp", "int engine = 1;", "int engine = 4;"))):
            write(self.repo, rel, text)
            now = self.digest()
            self.assertNotIn(now, seen, rel)
            seen.add(now)

    def test_a_patched_test_header_that_a_built_file_includes_counts(self):
        e = "engines/radiance"
        write(self.repo, f"{e}/patches/rad0004_util/patch.toml", patch_toml("rad0004_util", 4))
        write(self.repo, f"{e}/patches/rad0004_util/patch.py", patch_py("tests/selftest_util.h", "int util = 1;", "int util = 2;"))
        write(self.repo, f"{e}/recipes.toml", self.recipes(self.pinned, '"rad0001_lane", "rad0004_util"'))
        self.assertNotEqual(self.digest(), self.before)

    def test_what_cannot_be_classified_is_refused(self):
        for rel in ("engines/radiance/newthing/file.cpp", "engines/radiance/components/kern/blob.bin",
                    "engines/radiance/components/stray/file.cpp"):
            write(self.repo, rel, "x\n")
            commit(self.repo)
            with self.assertRaises(ri.RuntimeInputsError, msg=rel):
                ri.runtime_digest(self.repo)
            (self.repo / rel).unlink()
            commit(self.repo)

    def test_a_platform_that_builds_upstream_tests_is_refused(self):
        write(self.repo, "engines/radiance/recipes.toml", self.recipes(self.pinned).replace('RAD_BUILD_TESTS = "OFF"', 'RAD_BUILD_TESTS = "ON"'))
        commit(self.repo)
        with self.assertRaisesRegex(ri.RuntimeInputsError, "RAD_BUILD_TESTS"):
            ri.runtime_digest(self.repo)


class RealReleaseTagTests(unittest.TestCase):
    def test_three_releases_of_the_same_bytes_have_one_digest(self):
        root = paths.REPO_ROOT
        vendor = engines.load(root, engines.RADIANCE).vendor_root(paths.primary_root())
        present = all(subprocess.run(["git", "-C", str(root), "rev-parse", "-q", "--verify", f"refs/tags/{t}"],
                                     capture_output=True).returncode == 0 for t in RELEASE_TAGS)
        if not present or not (vendor / ".git").exists():
            self.skipTest("needs the release tags and the radiance vendor checkout")
        self.assertEqual(len({ri.runtime_digest(root, f"refs/tags/{t}") for t in RELEASE_TAGS}), 1)


class UpstreamTreeTests(unittest.TestCase):
    """The pinned source comes from a clone that holds it; a fetch is retried, and an absent commit fails clearly."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        upstream = self.root / "upstream"
        upstream.mkdir()
        git(upstream, "init", "-q")
        write(upstream, "core/a.cpp", "int a;\n")
        commit(upstream)
        git(upstream, "config", "uploadpack.allowAnySHA1InWant", "true")
        self.upstream, self.pinned = upstream, git(upstream, "rev-parse", "HEAD")
        self.engine_dir = self.root / "engine"
        write(self.engine_dir, "engine.toml", f'upstream = "{upstream.as_uri()}"\n')
        vendor = mock.patch.object(engines, "load")
        vendor.start().return_value.vendor_root.return_value = self.root / "no-vendor"
        self.addCleanup(vendor.stop)
        sleep = mock.patch.object(ri.time, "sleep")
        self.sleep = sleep.start()
        self.addCleanup(sleep.stop)

    def tree(self, pinned: str) -> Path:
        scratch = self.root / "scratch"
        scratch.mkdir(exist_ok=True)
        return ri.upstream_tree(self.root, self.engine_dir, pinned, scratch)

    def test_the_workflow_clone_is_used_without_a_fetch(self):
        clone = self.root / ri.WORKFLOW_CLONE
        clone.parent.mkdir(parents=True)
        subprocess.run(["git", "clone", "-q", "--bare", str(self.upstream), str(clone)], check=True)
        write(self.engine_dir, "engine.toml", 'upstream = "file:///nowhere"\n')
        self.assertEqual((self.tree(self.pinned) / "core/a.cpp").read_text(), "int a;\n")
        self.sleep.assert_not_called()

    def test_a_failed_fetch_is_tried_again(self):
        real, calls = ri._git, []

        def flaky(repo, *args):
            if args[0] == "fetch":
                calls.append(args)
                if len(calls) < 3:
                    raise ri.RuntimeInputsError("HTTP 504")
            return real(repo, *args)

        with mock.patch.object(ri, "_git", flaky):
            self.assertTrue((self.tree(self.pinned) / "core/a.cpp").is_file())
        self.assertEqual(["--depth" in c for c in calls], [True, False, False])
        self.assertEqual([c.args[0] for c in self.sleep.call_args_list], list(ri.FETCH_PAUSES[:2]))

    def test_an_absent_commit_fails_and_is_named(self):
        with self.assertRaisesRegex(ri.RuntimeInputsError, "cannot fetch the pinned commit 0{40}"):
            self.tree("0" * 40)
        self.assertEqual(self.sleep.call_count, len(ri.FETCH_PAUSES))


if __name__ == "__main__":
    unittest.main()
