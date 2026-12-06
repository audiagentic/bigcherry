"""kbench_compare pairs two reports by geometry and bands the ratios by row count."""
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "lab" / "radiance" / "kbench_compare.py"


def report(path, library, rows):
    lines = ["| op | kernel | library | geometry | device us | host us |", "|---|---|---|---|---|---|"]
    for m, us in rows:
        lines.append(f"| `gemm_nt_q` | `k_{library}` | {library} | `N=8192 K=5120 group=256 dtype=i8a8h M={m}` | {us} | - |")
    path.write_text("\n".join(lines) + "\n")
    return path


def test_ratio_and_bands(tmp_path):
    ref = report(tmp_path / "a.md", "libr3", [(1, 10.0), (65, 200.0), (512, 400.0)])
    cand = report(tmp_path / "b.md", "libr3d", [(1, 10.0), (65, 100.0), (512, 400.0), (2048, 5.0)])
    r = subprocess.run([sys.executable, str(TOOL), str(ref), str(cand), "--op", "gemm_nt_q"], capture_output=True, text=True)
    assert r.returncode == 0
    assert "0.500" in r.stdout and "M 65-up: n=2 ref 600.0 us cand 500.0 us" in r.stdout
    assert "common 3, only reference 0, only candidate 1" in r.stdout


def test_no_common_geometry_fails(tmp_path):
    ref = report(tmp_path / "a.md", "libr3", [(1, 10.0)])
    cand = report(tmp_path / "b.md", "libr3d", [(2, 10.0)])
    assert subprocess.run([sys.executable, str(TOOL), str(ref), str(cand), "--op", "gemm_nt_q"], capture_output=True).returncode == 1
