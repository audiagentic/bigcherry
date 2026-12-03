"""CPU-only W4 pilot: clean pipelines, seeded replay, and externally visible mutations."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[3]
LAB = ROOT / "tools/lab/radiance"
ENV = {**os.environ, "ROCR_VISIBLE_DEVICES": "99", "HIP_VISIBLE_DEVICES": "99"}


@pytest.fixture(scope="module")
def checker(tmp_path_factory):
    cxx = shutil.which("g++")
    if not cxx:
        pytest.skip("requires g++ with C++20 support")
    exe = tmp_path_factory.mktemp("w4") / "w4-decode-check"
    result = subprocess.run(
        ["nice", "-n", "15", cxx, "-O2", "-std=c++20", "-Wall", "-Wextra", "-Werror",
         str(LAB / "w4-decode-check.cpp"), "-o", str(exe)],
        capture_output=True, text=True, env=ENV, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    return exe


def run(checker, *args):
    return subprocess.run(["nice", "-n", "15", str(checker), *args],
                          capture_output=True, text=True, env=ENV, timeout=120)


def test_selftest(checker):
    result = run(checker, "--selftest")
    assert result.returncode == 0, result.stdout + result.stderr
    for name in ("layout-hand", "layout-roundtrip", "e4m3-hand", "bf16-rounding",
                 "bound-sparse-tight", "oracle-not-tautology", "mut-coef-1pct-gu",
                 "mut-coef-1pct-dn", "mut-redzone-gu", "mut-redzone-dn"):
        assert "st-" + name in result.stdout
    assert "0 failed" in result.stdout


def test_default_fake(checker):
    result = run(checker, "--fake")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "RESULT PASS" in result.stdout


@pytest.mark.parametrize("seed", [0, 1, 17, 20261203])
def test_replay(checker, tmp_path, seed):
    hashes = []
    for i in range(2):
        path = tmp_path / f"hash-{i}.txt"
        result = run(checker, "--fake", "--seed", str(seed), "--tokens", "1,4,9",
                     "--n-expert", "6", "--top-k", "3", "--hash-out", str(path))
        assert result.returncode == 0, result.stdout + result.stderr
        hashes.append(path.read_bytes())
    assert hashes[0] == hashes[1]
    assert len(hashes[0].splitlines()) == 18  # two projections x three sizes x three routing variants


@pytest.mark.parametrize("fault,category", [
    ("nibble", "ref-bound"), ("sign", "ref-bound"), ("parity", "ref-bound"),
    ("expert", "ref-bound"), ("group", "ref-bound"), ("unit", "ref-bound"),
    ("part", "ref-bound"), ("coefficient", "ref-bound"),
    ("unwritten", "rows-written"), ("redzone", "margin-intact"),
])
def test_mutation_rejected(checker, fault, category):
    result = run(checker, "--fake", "--tokens", "4", "--fake-fault", fault)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "FAIL " + category in result.stdout
    assert "RESULT FAIL" in result.stdout


@pytest.mark.parametrize("args", [
    ["--rows-only"], ["--fixture", "absent"], ["--fake-fault", "unknown"],
    ["--tokens", ""], ["--tokens", "1,"], ["--tokens", "0"],
    ["--tokens", "130"], ["--n-expert", "3"], ["--n-expert", "66"],
    ["--top-k", "5"], ["--hash-out", "missing-directory/hash.txt"],
])
def test_refusal(checker, args):
    result = run(checker, *args)
    assert result.returncode == 2, result.stdout + result.stderr


def test_wrapper_and_disposition():
    result = subprocess.run(["bash", "-n", str(LAB / "w4-decode-check.sh")], capture_output=True)
    assert result.returncode == 0
    registry = (ROOT / "docs/reference/tooling/TOOL_DISPOSITION.md").read_text()
    for suffix in ("cpp", "sh"):
        assert f"| `tools/lab/radiance/w4-decode-check.{suffix}` | **TRANSITIONAL** |" in registry


@pytest.mark.parametrize("reader", ["fake", "oracle"])
def test_scale_row_source_mutation_rejected(checker, tmp_path, reader):
    source = (LAB / "w4-decode-check.cpp").read_text()
    if reader == "fake":
        before = "(size_t)n * t.K[cls] / 64];"
        after = "(size_t)(n ? n - 1 : 0) * t.K[cls] / 64];"
    else:
        before = "const size_t logical_row = (size_t)ix * t.N[cls] + n;"
        after = "const size_t logical_row = (size_t)ix * t.N[cls] + (n ? n - 1 : 0);"
    assert source.count(before) == 1
    mutant = tmp_path / "scale-row.cpp"
    mutant.write_text(source.replace(before, after))
    exe = tmp_path / "scale-row"
    build = subprocess.run(
        ["nice", "-n", "15", "g++", "-O2", "-std=c++20", "-Wall", "-Wextra", "-Werror",
         str(mutant), "-o", str(exe)], capture_output=True, text=True, env=ENV, timeout=120)
    assert build.returncode == 0, build.stderr
    result = run(exe, "--selftest")
    assert result.returncode == 1, result.stdout + result.stderr
    # The first displayed failures are limited, but every named check is summarized.
    for toy in ("gu", "dn"):
        for cls in range(2):
            for entry in range(3):
                name = f"st-scale-{reader}-{toy}-class{cls}-entry{entry}-row1"
                line = next(line for line in result.stdout.splitlines() if line.strip().startswith(name))
                assert line.split()[-2:] == ["1", "failed"], line
    result = run(exe, "--fake")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "FAIL ref-bound" in result.stdout
