"""The lab arms vary whole-expert ownership and helper presence independently."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[2] / "lab/radiance/qwen4-multigpu/prepare_arms.py"


def check_matched_arms(tmp_path):
    heat = tmp_path / "seed.hot-first"
    heat.write_bytes(b"fixture")
    out = tmp_path / "arms"
    subprocess.run(
        [sys.executable, "-B", str(SCRIPT), "--output", str(out),
         "--model", "fixture.rad", "--heat", str(heat), "--split", "128,128", "--host-pool-mib", "45056",
         "--helper-budget-mib", "1024"],
        check=True,
    )
    arms = {p.stem: p.read_text() for p in out.glob("*.yaml")}
    assert set(arms) == {"width-local", "whole-local", "width-helper", "whole-helper"}
    def model_and_server(s):
        return s.split("x-bigcherry:", 1)[0]
    width = model_and_server(arms["width-local"])
    whole = width + '    expert-split: "128,128"\n'
    assert model_and_server(arms["width-helper"]) == width
    assert model_and_server(arms["whole-local"]) == whole
    assert model_and_server(arms["whole-helper"]) == whole
    for name, arm in arms.items():
        assert "kernels: libexchange_gfx11,libexchange,libr4d-bc,libr3d-bc,libgeneric_gfx11,libgeneric,libr3d,libref" in arm
        assert ",libr3," not in arm, "Qwen4 replay must not restore the retired kernel library"
        assert ("  helpers:\n" in arm) == name.endswith("-helper")
        assert ("budget-mib: 1024" in arm) == name.endswith("-helper")
        assert ("  handoff:" in arm) == name.endswith("-helper")
        assert "host-pool-mib: 45056" in arm
    receipt = json.loads((out / "arms.json").read_text())
    assert receipt["heat_sha256"] == hashlib.sha256(heat.read_bytes()).hexdigest()
    assert receipt["model"] == "fixture.rad"
    assert all('model: "fixture.rad"' in arm for arm in arms.values())
    assert receipt["expert_split"] == "128,128"
    assert receipt["helper_budget_mib"] == 1024


class MatchedArmsTest(unittest.TestCase):
    def test_measured_replay_overrides_and_heat_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            heat = root / "measured.heat"
            heat.write_bytes(b"fixture")
            digest = hashlib.sha256(heat.read_bytes()).hexdigest()
            common = [
                sys.executable, "-B", str(SCRIPT),
                "--model", "fixture.rad", "--heat", str(heat),
                "--split", "128,128", "--host-pool-mib", "45056",
                "--helper-budget-mib", "1024",
                "--context", "8192", "--helper-small-rows", "16",
                "--histogram-off", "--expected-heat-sha256", digest,
            ]
            good = root / "good"
            subprocess.run([*common, "--output", str(good)], check=True)
            for stem in ("width-local", "whole-local"):
                arm = (good / f"{stem}.yaml").read_text()
                self.assertNotIn("histogram: ", arm)
                self.assertNotIn("small-rows: ", arm)
                self.assertIn("max-model-len: 8192", arm)
            for stem in ("width-helper", "whole-helper"):
                arm = (good / f"{stem}.yaml").read_text()
                self.assertIn('histogram: "off"', arm)
                self.assertIn("small-rows: 16", arm)
                self.assertIn("max-model-len: 8192", arm)
            receipt = json.loads((good / "arms.json").read_text())
            self.assertEqual(receipt["heat_sha256"], digest)
            self.assertTrue(receipt["histogram_off"])
            self.assertEqual(receipt["helper_small_rows"], 16)

            wrong_heat = root / "wrong-heat"
            bad = subprocess.run(
                [*common, "--output", str(wrong_heat), "--expected-heat-sha256", "0" * 64],
                capture_output=True, text=True,
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("SHA256", bad.stderr)
            self.assertFalse(wrong_heat.exists())

            invalid_rows = root / "invalid-rows"
            bad = subprocess.run(
                [*common, "--output", str(invalid_rows), "--helper-small-rows", "0"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertFalse(invalid_rows.exists())

    def test_matched_arms(self):
        with tempfile.TemporaryDirectory() as d:
            check_matched_arms(Path(d))


if __name__ == "__main__":
    unittest.main()
