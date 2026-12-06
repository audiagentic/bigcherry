"""The issued-row check: a trace that lacks an expected kernel, or holds a forbidden one, fails."""
import csv
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "lab" / "radiance" / "issued_rows.py"
COLUMNS = ["Kernel_Name", "Start_Timestamp", "End_Timestamp", "Agent_Id", "VGPR_Count", "SGPR_Count", "Scratch_Size"]


def trace(tmp_path, kernels):
    path = tmp_path / "t_kernel_trace.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for i, name in enumerate(kernels):
            w.writerow([name, 1000 * i, 1000 * i + 500, "1", 32, 16, 0])
    return path


def run(path, *args):
    return subprocess.run([sys.executable, str(TOOL), str(path), *args], capture_output=True, text=True)


def test_expected_kernel_ran(tmp_path):
    r = run(trace(tmp_path, ["lane_moe_rows_w4_quaddpp", "other"] * 3), "--expect", "lane_moe_rows_w4")
    assert r.returncode == 0 and "lane_moe_rows_w4_quaddpp" in r.stdout and "       3 launches" in r.stdout


def test_hand_back_fails(tmp_path):
    r = run(trace(tmp_path, ["lane_moe_gemv_w4", "other"]), "--expect", "lane_moe_rows_w4")
    assert r.returncode == 1 and "expected kernel did not run: lane_moe_rows_w4" in r.stderr


def test_forbidden_kernel_fails(tmp_path):
    r = run(trace(tmp_path, ["lane_moe_rows_w4_outputlane", "lane_moe_gemv_w4"]), "--forbid", "lane_moe_gemv")
    assert r.returncode == 1 and "forbidden kernel ran" in r.stderr


def test_empty_trace_fails(tmp_path):
    r = run(trace(tmp_path, []), "--expect", "x")
    assert r.returncode == 2 and "no kernel launch" in r.stderr
