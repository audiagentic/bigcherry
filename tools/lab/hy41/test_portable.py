"""Offline checks on private runtime assembly and relocation."""

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from portable import prepare, run, verify


class Relocation(unittest.TestCase):
    def test_refuse_unrelated_build(self):
        with tempfile.TemporaryDirectory() as root:
            prefix = Path(root)
            (prefix / "bigcherry-build-metadata-radiance.json").write_text('{"kind":"release"}')
            with self.assertRaisesRegex(ValueError, "independent"):
                prepare(prefix)

    @unittest.skipUnless(all(shutil.which(cmd) for cmd in ("cc", "patchelf", "strip")), "ELF build tools")
    def test_relative_lookup_and_diagnostics(self):
        with tempfile.TemporaryDirectory() as root:
            prefix = Path(root) / "dev"
            prefix.mkdir()
            (prefix / "bigcherry-build-metadata-radiance.json").write_text(json.dumps({"kind": "hy41-private"}))
            source = Path(root) / "trial.c"
            source.write_text('const char* where(void) { return __FILE__; }')
            member = prefix / "trial.so"
            cmd = ["cc", "-g", "-shared", "-fPIC", source, "-o", member]
            subprocess.run([*cmd, "-Wl,-rpath,$ORIGIN/../helpers:" + root], check=True)
            with self.assertRaisesRegex(ValueError, "non-relocatable"):
                verify(member, Path(root))
            with self.assertRaisesRegex(ValueError, "host path"):
                prepare(prefix)
            subprocess.run([*cmd, "-ffile-prefix-map=" + root + "=.", "-Wl,-rpath,$ORIGIN/../helpers:" + root],
                           check=True)
            prepare(prefix)
            self.assertEqual(run("patchelf", "--print-rpath", member), "$ORIGIN/../helpers")
            self.assertNotIn(root.encode(), member.read_bytes())
            address = "%04x:%02x:%02x.%d" % (1, 2, 3, 4)
            source.write_text('const char* example(void) { return "' + address + '"; }')
            subprocess.run(cmd, check=True)
            with self.assertRaisesRegex(ValueError, "PCI address"):
                prepare(prefix)
