"""The pages of a release on its fork branch (RUM81). Local git objects only."""
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from bigcherry.core.paths import REPO_ROOT
from bigcherry.release import engine_fork as fork
from bigcherry.release import engine_fork_pages

SETTINGS = {"upstream-docs": "https://example.org/src/tag/{tag}/README.md"}


def build(release="HEAD", engine="radiance"):
    return engine_fork_pages.build(fork.git, REPO_ROOT, release, engine, SETTINGS,
                                   "bc-radiance-2140.1.0", "v2.14.0", None)


class Pages(unittest.TestCase):
    def test_a_release_builds_its_own_pages_the_same_way_every_time(self):
        pages = build()
        self.assertEqual(pages, build())
        front = pages["README.md"]
        self.assertEqual(front.count("(https://example.org/src/tag/v2.14.0/README.md)"), 1)
        self.assertIn("Radiance 2.14.0,", front)
        self.assertIn("release 2140.1.0", front)
        for token in ("UPSTREAM_", "release RELEASE"):
            self.assertNotIn(token, front)
        self.assertIn("models/qwen3.8-27b.md", pages)
        self.assertIn("<svg ", pages["models/qwen3.8-27b.svg"])
        self.assertIn("without-p2p.md", pages)

    def test_no_token_of_the_publish_job_reaches_the_releases_code(self):
        seen = []
        real = subprocess.run

        def run(command, **kwargs):
            seen.append(kwargs.get("env"))
            return real(command, **kwargs)

        with patch.dict(engine_fork_pages.os.environ, {"RADIANCE_HOST_TOKEN": "x", "GH_TOKEN": "y"}), \
                patch.object(engine_fork_pages.subprocess, "run", run):
            build()
        env = [e for e in seen if e is not None][-1]
        self.assertLessEqual(set(env), {"PATH", "LD_LIBRARY_PATH", "PYTHONDONTWRITEBYTECODE", "PYTHONPATH"})

    def test_no_pages_for_another_engine_or_a_release_without_them(self):
        self.assertIsNone(build(engine="llamacpp"))
        self.assertIsNone(engine_fork_pages.build(lambda *a: b"", Path("."), "old", "radiance", SETTINGS,
                                                  "bc-radiance-1.0.0", "v1", None))


if __name__ == "__main__":
    unittest.main()
