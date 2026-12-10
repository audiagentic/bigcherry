"""bump-sweep: slot order, noise verdicts, early stop and the result files. Card-free: the runner is injected."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / "tools/lab/radiance/bump_sweep.py"
sys.path.insert(0, str(ROOT / "tools/lab/radiance"))
import bump_sweep as bs  # noqa: E402


def test_slots_run_a_b_b_a():
    plan = bs.slots("27b")
    assert [s["build"] for s in plan] == ["old", "new", "new", "old"]
    assert [s["pair"] for s in plan] == [1, 1, 2, 2]
    assert set(bs.GROUPS["27b"]) == {"decode-1stream", "cold-8k-ttft"}   # decode and prefill, one start, reported apart
    assert bs.GROUPS["qwen4"] == ("decode-multiprompt-1stream",)


def test_verdicts_follow_the_metric_direction_and_the_band():
    # tok/s: higher is better, band 2.2 tok/s absolute
    assert bs.verdict("decode-1stream", 200.0, 201.9)["verdict"] == "inside noise"
    assert bs.verdict("decode-1stream", 200.0, 203.0)["verdict"] == "better"
    assert bs.verdict("decode-1stream", 200.0, 196.0)["verdict"] == "worse"
    # ms/step: lower is better, band 0.5%
    assert bs.verdict("decode-multiprompt-1stream", 13.50, 13.54)["verdict"] == "inside noise"
    assert bs.verdict("decode-multiprompt-1stream", 13.50, 13.20)["verdict"] == "better"
    assert bs.verdict("decode-multiprompt-1stream", 13.50, 13.90)["verdict"] == "worse"
    row = bs.verdict("cold-8k-ttft", 400.0, 460.0)
    assert row["verdict"] == "worse" and row["delta_pct"] == 15.0 and row["old"] == 400.0


def fake(values):
    """A runner returning the next value of each workload for the build, and counting its starts."""
    calls = []

    def run(group, build):
        calls.append((group, build))
        return {w: values[(w, build)] for w in bs.GROUPS[group]}
    return run, calls


def test_inside_noise_skips_the_second_pair():
    run, calls = fake({("decode-1stream", "old"): 200.0, ("decode-1stream", "new"): 200.5,
                       ("cold-8k-ttft", "old"): 400.0, ("cold-8k-ttft", "new"): 401.0})
    done, results = bs.run_group("27b", run)
    assert calls == [("27b", "old"), ("27b", "new")]
    assert [s.get("skipped") is not None for s in done] == [False, False, True, True]
    assert bs.compare(results)["decode-1stream"]["verdict"] == "inside noise"


def test_one_workload_outside_noise_runs_both_pairs_and_averages():
    run, calls = fake({("decode-1stream", "old"): 200.0, ("decode-1stream", "new"): 200.5,
                       ("cold-8k-ttft", "old"): 400.0, ("cold-8k-ttft", "new"): 480.0})
    done, results = bs.run_group("27b", run)
    assert [b for _, b in calls] == ["old", "new", "new", "old"]
    assert not any("skipped" in s for s in done)
    comparison = bs.compare(results)
    assert comparison["cold-8k-ttft"]["verdict"] == "worse"
    assert comparison["cold-8k-ttft"]["old_slots"] == [400.0, 400.0]
    assert comparison["decode-1stream"]["verdict"] == "inside noise"


def test_outputs_have_the_schema_and_a_row_per_workload(tmp_path):
    run, _ = fake({("decode-multiprompt-1stream", "old"): 13.5, ("decode-multiprompt-1stream", "new"): 13.0})
    done, results = bs.run_group("qwen4", run)
    comparison = bs.compare(results)
    bs.write_outputs(tmp_path / "ev", "bc-radiance-A", "bc-radiance-B", {"qwen4": done}, comparison, 0.0)
    record = json.loads((tmp_path / "ev/sweep.json").read_text())
    assert record["schema"] == "bigcherry.bump-sweep.v1" and record["order"] == ["old", "new", "new", "old"]
    assert record["comparison"]["decode-multiprompt-1stream"]["verdict"] == "better"
    assert set(record["bands"]) == set(bs.WORKLOADS)
    text = (tmp_path / "ev/README.md").read_text()
    assert "| `decode-multiprompt-1stream` |" in text and "bc-radiance-A" in text and "better" in text
    assert "never a gate" in text


def test_dry_run_prints_the_plan_and_refuses_a_non_release_root(tmp_path):
    base = [sys.executable, str(TOOL), "--old", str(tmp_path), "--new", str(tmp_path), "--out", str(tmp_path / "o"),
            "--work-root", str(tmp_path), "--qwen4-arm", str(tmp_path / "a.yaml")]
    dry = subprocess.run(base + ["--dry-run"], capture_output=True, text=True)
    assert dry.returncode == 0 and "old" in dry.stdout and "decode-multiprompt-1stream" in dry.stdout
    bad = subprocess.run(base, capture_output=True, text=True)
    assert bad.returncode != 0 and "not an installed release root" in bad.stderr
