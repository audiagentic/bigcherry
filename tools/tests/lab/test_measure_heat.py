"""measure_heat: a stored, keyed heat for whole-helper arms. Card-free: key, store, reuse and arm rewrite."""
import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "lab/radiance/qwen4-multigpu"
sys.path.insert(0, str(TOOLS))
import measure_heat  # noqa: E402

ARM = """cards: [0, 1]
models:
  qwen4:
    model: "fx/model.rad"
    expert-split: "128,128"
x-bigcherry:
  schema: 1
  helpers:
    - {arch: "gfx1201", count: 1, placement: "head"}
  handoff: {heat: "/gone/seed", histogram-period-s: 5, histogram: "off", small-rows: 16}
"""


def container(root: Path, body: bytes = b"a" * 3000) -> Path:
    path = root / "fx" / "model.rad"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return path


def counts(*values: int) -> bytes:
    return struct.pack(f"<{len(values)}I", *values)


def test_key_follows_container_split_and_set_only(tmp_path):
    model = container(tmp_path)
    key = measure_heat.store_key(model, "128,128")
    assert key == measure_heat.store_key(model, "128,128")           # stable; no build, path or time in it
    assert key != measure_heat.store_key(model, "100,156")
    other = container(tmp_path / "other", b"b" * 3000)
    assert key != measure_heat.store_key(other, "128,128")
    moved = tmp_path / "moved.rad"
    moved.write_bytes(model.read_bytes())
    assert key == measure_heat.store_key(moved, "128,128")           # where the file sits is not identity
    changed = dict(measure_heat.CALIBRATION_SET, id="another-set")
    assert key != measure_heat.store_key(model, "128,128", changed)


def test_store_is_complete_and_refuses_an_empty_histogram(tmp_path):
    key = "k"
    with pytest.raises(ValueError):
        measure_heat.write_store(tmp_path, key, counts(0, 0, 0), {})
    with pytest.raises(ValueError):
        measure_heat.write_store(tmp_path, key, b"123", {})
    assert not measure_heat.heat_path(tmp_path, key).exists()
    path = measure_heat.write_store(tmp_path, key, counts(1, 2, 3), {"model": "m"})
    assert path.read_bytes() == counts(1, 2, 3)
    receipt = json.loads(path.with_suffix(".json").read_text())
    assert receipt["model"] == "m" and receipt["bytes"] == 12 and receipt["key"] == key
    assert not [p for p in path.parent.iterdir() if p.suffix not in (".heat", ".json")]


def test_print_path_reuses_a_stored_heat_and_fails_when_absent(tmp_path):
    container(tmp_path / "models")
    arm = tmp_path / "arm.yaml"
    arm.write_text(ARM)
    work = tmp_path / "work"
    args = [sys.executable, "-B", str(TOOLS / "measure_heat.py"), "--arm", str(arm), "--work-root", str(work),
            "--model-root", str(tmp_path / "models"), "--print-path"]
    absent = subprocess.run(args, capture_output=True, text=True)
    assert absent.returncode == 1
    key = measure_heat.store_key(tmp_path / "models/fx/model.rad", "128,128")
    expected = measure_heat.heat_path(work, key)
    assert absent.stdout.strip() == str(expected)
    measure_heat.write_store(work, key, counts(5, 6), {})
    stored = subprocess.run(args, capture_output=True, text=True)
    assert stored.returncode == 0 and stored.stdout.strip() == str(expected)


def test_rewrite_arm_points_the_arm_at_an_empty_seed_and_a_histogram(tmp_path):
    arm = tmp_path / "arm.yaml"
    arm.write_text(ARM)
    out = tmp_path / "out.yaml"
    measure_heat.rewrite_arm(arm, out, tmp_path / "seed", tmp_path / "live.hist")
    text = out.read_text()
    assert f'heat: "{tmp_path / "seed"}"' in text and f'histogram: "{tmp_path / "live.hist"}"' in text
    assert ('heat-form: "counts"') in text
    assert "histogram-period-s: 1" in text and "small-rows: 16" in text and 'histogram: "off"' not in text


def test_prepare_arms_takes_the_stored_heat(tmp_path):
    models = tmp_path / "models"
    model = container(models)
    work = tmp_path / "work"
    stored = measure_heat.write_store(work, measure_heat.store_key(model, "128,128"), counts(9, 9), {})
    out = tmp_path / "arms"
    cmd = [sys.executable, "-B", str(TOOLS / "prepare_arms.py"), "--output", str(out), "--model", "fx/model.rad",
           "--split", "128,128", "--host-pool-mib", "1024", "--heat-from-store", str(work), "--model-root", str(models)]
    subprocess.run(cmd, check=True)
    assert json.loads((out / "arms.json").read_text())["heat"] == str(stored.resolve())
    missing = subprocess.run(cmd[:-4] + ["--heat-from-store", str(tmp_path / "empty"), "--model-root", str(models),
                                         "--output", str(tmp_path / "arms2")], capture_output=True, text=True)
    assert missing.returncode != 0 and "run measure_heat.py first" in missing.stderr
