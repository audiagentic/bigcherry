"""Check per-engine exchange hooks without loading a GPU runtime."""
from pathlib import Path
import subprocess


def test_exchange_park(tmp_path):
    lib = Path(__file__).resolve().parents[3] / "components/libexchange"
    exe = tmp_path / "exchange-park"
    subprocess.run(["c++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-I", str(lib),
                    str(lib / "tests/exchange_park.cpp"), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
