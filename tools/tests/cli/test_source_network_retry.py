"""A remote git operation that fails is retried; a persistent failure is raised."""
from __future__ import annotations

import subprocess
import unittest
from unittest import mock

from bigcherry.cli import source


class NetworkRetryTests(unittest.TestCase):
    def test_transient_failures_are_retried_then_succeed(self) -> None:
        calls = []

        def fake_run(args, cwd=None, *, check=True):
            calls.append(args)
            if len(calls) < 3:
                raise subprocess.CalledProcessError(128, args)
            return subprocess.CompletedProcess(args, 0)

        with mock.patch.object(source, "_run", side_effect=lambda a, cwd=None: fake_run(a, cwd)), \
                mock.patch.object(source.time, "sleep") as sleep:
            source._run_network(["git", "clone", "u", "d"])
        self.assertEqual(len(calls), 3)
        self.assertEqual(sleep.call_count, 2)

    def test_a_persistent_failure_is_raised_after_the_last_attempt(self) -> None:
        def always(args, cwd=None):
            raise subprocess.CalledProcessError(128, args)

        with mock.patch.object(source, "_run", side_effect=always) as run, \
                mock.patch.object(source.time, "sleep"):
            with self.assertRaises(subprocess.CalledProcessError):
                source._run_network(["git", "fetch"])
        self.assertEqual(run.call_count, source.NETWORK_ATTEMPTS)


if __name__ == "__main__":
    unittest.main()
