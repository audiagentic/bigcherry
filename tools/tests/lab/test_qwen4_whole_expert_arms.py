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
    def test_matched_arms(self):
        with tempfile.TemporaryDirectory() as d:
            check_matched_arms(Path(d))


if __name__ == "__main__":
    unittest.main()
