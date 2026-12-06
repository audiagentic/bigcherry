"""kbench_sweep's table and profile_diff's window difference, on synthetic input."""
import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1] / "lab" / "radiance"


def report(path, rows, correctness):
    lines = ["## Correctness", "| op | kernel | library | domain | geometry | tuned | n | verdict | rel_l2 | tol |", "|---|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| `{op}` | `k` | lib | device | `{g}` | - | 2 | ok | {e} | 3e-2 |" for op, g, e in correctness]
    lines += ["## Speed", "| op | kernel | library | geometry | device us | host us |", "|---|---|---|---|---|---|"]
    lines += [f"| `{op}` | `k` | lib | `{g}` | {us} | - |" for op, g, us in rows]
    path.write_text("\n".join(lines) + "\n")


def test_table_pairs_by_op_and_geometry(tmp_path):
    g = lambda m: f"N=8 K=8 M={m}"
    report(tmp_path / "m-ref.md", [("gemm_nt_q", g(1), 10.0), ("gemm_nt_q", g(100), 200.0), ("attn_paged", "q=1 ctx=8", 5.0)],
           [("gemm_nt_q", g(1), "1e-5")])
    report(tmp_path / "m-cand.md", [("gemm_nt_q", g(1), 10.0), ("gemm_nt_q", g(100), 100.0)], [("gemm_nt_q", g(1), "2e-5")])
    out = subprocess.run([sys.executable, str(LAB / "kbench_sweep.py"), "table", "--out", str(tmp_path), "--model", "m", "--ref", "ref", "--cand", "cand"],
                         capture_output=True, text=True, check=True).stdout
    assert "| `gemm_nt_q` (cand) | 65-up | 1 | 200 | 100 | 0.500 |" in out and "cand wins" in out
    assert "| `gemm_nt_q` (cand) | 1-1 | 1 | 10 | 10 | 1.000 |" in out and "tie" in out
    assert "`attn_paged`" in out.split("no matching case")[1]


def dump(rank, rows):
    body = "\n".join(f"  {c:>10} {ms:>12.3f} {ms * 1000 / c:>10.2f}   dev          - {w:>10.2f}  {op}  {geo}  #3 w.name" for op, geo, c, ms, w in rows)
    return f"\nper-op timing, rank {rank}. Not comparable with an unprofiled run:\n\n  {'calls':>10} {'total ms':>12}\n{body}\n  {'total':>10} {sum(r[3] for r in rows):>12.3f}   (waited 0.000 ms besides)\n"


def test_profile_diff_subtracts_first_dump(tmp_path):
    log = tmp_path / "engine.log"
    log.write_text(dump(0, [("gemm_iq8r_tiled", "M=2048", 10, 100.0, 5.0)]) + dump(1, [("gemm_iq8r_tiled", "M=2048", 10, 120.0, 9.0)])
                   + dump(0, [("gemm_iq8r_tiled", "M=2048", 30, 300.0, 5.0)]) + dump(1, [("gemm_iq8r_tiled", "M=2048", 30, 360.0, 9.0)]))
    out = subprocess.run([sys.executable, str(LAB / "profile_diff.py"), str(log)], capture_output=True, text=True, check=True).stdout
    assert "rank 0: window total 200.0 ms" in out and "rank 1: window total 240.0 ms" in out
    assert "rank 1: band total 240.0 ms (1.20x the lowest)" in out
