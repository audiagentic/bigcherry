"""Card-free checks of the Gate E runner (tools/lab/radiance/gate-e.sh): syntax and argument handling only."""
from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "tools" / "lab" / "radiance" / "gate-e.sh"


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True, timeout=60)


class GateERunnerTests(unittest.TestCase):
    def test_script_parses(self) -> None:
        self.assertEqual(subprocess.run(["bash", "-n", str(SCRIPT)]).returncode, 0)

    def test_no_tag_prints_usage(self) -> None:
        r = run()
        self.assertEqual(r.returncode, 2)
        self.assertIn("gate-e.sh TAG", r.stderr)

    def test_unknown_option_and_bad_timeout_are_refused(self) -> None:
        self.assertEqual(run("2020.11.2", "--bogus").returncode, 2)
        r = run("2020.11.2", "--wait", "--wait-timeout", "0")
        self.assertEqual(r.returncode, 2)
        self.assertIn("positive integer", r.stderr)

    def test_run_is_kept_by_default_and_load_is_captured(self) -> None:
        text = SCRIPT.read_text()
        self.assertIn('RESULT="" KEEP=1', text)
        self.assertIn("--discard) KEEP=0", text)
        self.assertIn("host_load before-start", text)
        self.assertIn("host_load after-decode", text)
        self.assertEqual(run("2020.11.2", "--discard", "--bogus").returncode, 2)

    def test_a_passed_payload_is_skipped_before_any_lease_and_recorded_only_on_pass(self) -> None:
        text = SCRIPT.read_text()
        self.assertIn("--force) FORCE=1", text)
        self.assertLess(text.index("SKIP: the runtime files and layouts equal"), text.index("agent-lease acquire gpu --ttl"))
        record = text.index('>"$STATE/last-pass"')
        self.assertLess(text.index('if [ ${#FAILS[@]} -eq 0 ] && [ -n "$PAYLOAD" ]'), record)
        self.assertEqual(run("2020.11.2", "--force", "--bogus").returncode, 2)

    def test_layouts_come_from_the_checkout_and_cover_production(self) -> None:
        text = SCRIPT.read_text()
        self.assertNotIn('releases/$TAG/configs', text)
        self.assertIn("LAYOUT_ROOT=$PWD/layouts/radiance", text)
        self.assertIn("$LAYOUT_DIGEST", text)
        listed = text.split("\nLAYOUTS=(", 1)[1].split(")", 1)[0].split()
        production = {p.stem for p in (ROOT / "layouts/radiance/production").glob("*.yaml")}
        self.assertLessEqual(production, set(listed))
        for name in listed:
            self.assertTrue(any((ROOT / "layouts/radiance" / d / f"{name}.yaml").is_file() for d in ("production", "test")), name)

    def test_the_install_root_is_a_real_path(self) -> None:
        # bc-serve refuses an installed release whose stored prefix differs from the real one (a symlinked work root)
        text = SCRIPT.read_text(encoding="utf-8")
        resolved = text.index('TMP=$(realpath -- "$TMP")')
        self.assertLess(text.index("TMP=$(mktemp -d"), resolved)
        self.assertLess(resolved, text.index("ROOT=$TMP/root"))

    def test_script_deletes_only_its_own_temp_directory(self) -> None:
        text = SCRIPT.read_text()
        self.assertEqual(text.count("rm -rf"), 1)
        self.assertIn('rm -rf -- "${TMP:?}"', text)


if __name__ == "__main__":
    unittest.main()
