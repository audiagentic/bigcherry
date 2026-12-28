"""RUM72: the fork's packaging edits against the pinned upstream files, and their refusals."""

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path

from bigcherry.release import engine_fork_packaging as packaging

ROOT = Path(__file__).resolve().parents[3]
EDITS = packaging.load((ROOT / "engines/radiance/fork/packaging.toml").read_text())
PIN = tomllib.loads((ROOT / "engines/radiance/recipes.toml").read_text())["pinned"]


def upstream(path):
    source = os.environ.get("RADIANCE_SRC")
    if not source:
        raise unittest.SkipTest("RADIANCE_SRC is not set")
    return subprocess.check_output(["git", "-C", source, "show", f"{PIN}:{path}"]).decode()


class Refusals(unittest.TestCase):
    EXACT = {"file": "f", "name": "e", "old": "two\n", "new": "2\n"}

    def test_a_missing_and_a_duplicate_anchor_are_refused(self):
        for text in ("one\nthree\n", "two\ntwo\n"):
            with self.assertRaisesRegex(packaging.PackagingError, "e: anchor found [02] times"):
                packaging.apply(text, self.EXACT)
        self.assertEqual(packaging.apply("one\ntwo\n", self.EXACT), "one\n2\n")

    def test_a_span_is_replaced_only_while_its_text_is_unchanged(self):
        edit = {"file": "f", "name": "s", "from": "[a]\n", "to": "[b]\n", "new": "",
                "sha256": hashlib.sha256(b"[a]\nold\n").hexdigest()}
        self.assertEqual(packaging.apply("x\n[a]\nold\n[b]\ny\n", edit), "x\n[b]\ny\n")
        for text, message in (("[a]\nnew\n[b]\n", "upstream changed"), ("[b]\n[a]\n", "upstream changed"),
                              ("[a]\nold\n", "found 0 times"), ("[a]\nold\n[b]\n[b]\n", "found 2 times")):
            with self.assertRaisesRegex(packaging.PackagingError, message):
                packaging.apply(text, edit)

    def test_a_declaration_with_a_wrong_key_or_a_repeated_name_is_refused(self):
        one = '[[edit]]\nfile = "f"\nname = "e"\nold = "a"\nnew = "b"\n'
        for text in (one + one, one.replace("old", "match")):
            with self.assertRaises(packaging.PackagingError):
                packaging.load(text)


class Pinned(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = packaging.packaged(upstream, EDITS)

    def test_every_edit_applies_to_the_pin(self):
        self.assertEqual(set(self.files), {"Dockerfile", "docker/build.sh", "docker/licenses.sh", "build.sh"})

    def test_the_image_installs_the_release_and_strips_nothing(self):
        text = self.files["Dockerfile"]
        code = "\n".join(line for line in text.splitlines() if not line.startswith("#"))
        stages = re.findall(r"^FROM (\S+) AS (\S+)", code, re.M)
        self.assertEqual([name for _, name in stages], ["ffmpeg", "base", "build", "release", "rootfs", "runtime"])
        # The runtime image does not depend on the comparison build.
        self.assertEqual(dict((name, parent) for parent, name in stages)["release"], "base")
        self.assertNotIn("--from=build", code)
        for absent in ("strip --strip", "llvm", "pdfium", "10.1.0"):
            self.assertNotIn(absent, code)
        self.assertIn("bc-release install", code)
        self.assertIn('ENTRYPOINT ["bc-serve", "front"]', code)

    def stage(self, name):
        (body,) = re.findall(rf"^FROM \S+ AS {name}\n(.*?)(?=^FROM |\Z)", self.files["Dockerfile"], re.M | re.S)
        return body

    def test_the_image_can_start_as_its_own_user(self):
        rootfs, runtime = self.stage("rootfs"), self.stage("runtime")
        # bc-serve opens the release lock for writing at every start; the install left it root's alone.
        self.assertIn("chmod 0666 $R/opt/bc/.bc-release.lock", rootfs)
        self.assertIn("chroot --userspec=65532:65532 $R /opt/radiance/radiance_home/bin/bc-release verify", rootfs)
        # A folder that already exists keeps root as its owner: /work comes only from the step that owns it.
        self.assertNotIn("$R/work", rootfs)
        self.assertIn("COPY --from=rootfs --chown=65532:65532 /work-owned /work", runtime)

    def test_the_build_has_a_folder_and_the_libraries_are_named(self):
        build = self.stage("build")
        self.assertLess(build.index("WORKDIR /src"), build.index("COPY . ."))
        self.assertIn("libnuma1 libgomp1", self.stage("base"))

    def test_every_run_step_is_valid_shell(self):
        steps = re.findall(r"^RUN (?:--\S+ )*((?:.*\\\n)*.*)\n", self.files["Dockerfile"], re.M)
        self.assertGreaterEqual(len(steps), 6)
        for step in steps:
            subprocess.run(["sh", "-n"], input=step.replace("\\\n", " "), text=True, check=True)

    def test_the_scripts_parse_and_the_build_script_wants_a_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for name, text in self.files.items():
                if name.endswith(".sh"):
                    subprocess.run(["sh", "-n"], input=text, text=True, check=True)
            (tmp / "docker").mkdir()
            (tmp / "docker/build.sh").write_text(self.files["docker/build.sh"])
            (tmp / "CMakeLists.txt").write_text("project(radiance VERSION 2.13.0\n")
            (tmp / "release").mkdir()
            (tmp / "release/a.receipt.json").write_text('{"release_tag": "bc-radiance-1.2.3"}\n')
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            (bin_dir / "docker").write_text('#!/bin/sh\ncat > /dev/null\necho "$@"\n')
            (bin_dir / "docker").chmod(0o755)
            env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "GIT_CEILING_DIRECTORIES": str(tmp.parent),
                   **{f"GIT_{role}_{key}": "test" for role in ("AUTHOR", "COMMITTER") for key in ("NAME", "EMAIL")}}
            for args in (["init", "-q"], ["add", "CMakeLists.txt"], ["commit", "-qm", "c"]):
                subprocess.run(["git", "-C", tmp, *args], env=env, check=True)
            if not shutil.which("sh") or subprocess.run([bin_dir / "docker"], input="", text=True,
                                                        capture_output=True).returncode:
                self.skipTest("the temporary folder cannot run programs")

            def build(*args):
                return subprocess.run(["sh", tmp / "docker/build.sh", "-j", "1", *args], env=env,
                                      capture_output=True, text=True)

            refused = build()
            self.assertEqual(refused.returncode, 2, refused.stderr)
            self.assertIn("-R DIR", refused.stderr)
            done = build("-R", str(tmp / "release"))
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn(f"--build-context release-files={(tmp / 'release').resolve()}", done.stdout)
            self.assertIn("-t bigcherry-radiance:1.2.3", done.stdout)
            self.assertIn("--build-arg VERSION=1.2.3", done.stdout)
            self.assertIn("--build-arg UPSTREAM_VERSION=2.13.0", done.stdout)
            for stage in ("release", "rootfs", "runtime"):
                staged = build("--target", stage, "-R", str(tmp / "release"))
                self.assertEqual(staged.returncode, 0, staged.stderr)
                self.assertIn("--build-context release-files=", staged.stdout)
                self.assertIn(f"-t bigcherry-radiance-{stage} --target {stage}", staged.stdout)
            compare = build("--target", "build")
            self.assertEqual(compare.returncode, 0, compare.stderr)
            self.assertNotIn("release-files", compare.stdout)

    def test_the_root_script_hands_the_bc_mode_to_our_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "build.sh").write_text(self.files["build.sh"])
            (tmp / "bigcherry").mkdir()
            (tmp / "bigcherry/build.sh").write_text('#!/bin/sh\necho "bc $*"\n')
            (tmp / "bigcherry/build.sh").chmod(0o755)
            done = subprocess.run(["sh", tmp / "build.sh", "--bc", "--out", "o"], capture_output=True, text=True)
            if done.returncode == 126:
                self.skipTest("the temporary folder cannot run programs")
            self.assertEqual(done.stdout, "bc --out o\n", done.stderr)


if __name__ == "__main__":
    unittest.main()
