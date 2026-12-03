"""CPU-only RUM19 H05: the W4NL64 scalar host reference and layout adapter, seeded replay,
externally visible faults, and source-mutation reds."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[3]
LAB = ROOT / "tools/lab/radiance"
ENV = {**os.environ, "ROCR_VISIBLE_DEVICES": "99", "HIP_VISIBLE_DEVICES": "99"}


@pytest.fixture(scope="module")
def hostref(tmp_path_factory):
    cxx = shutil.which("g++")
    if not cxx:
        pytest.skip("requires g++ with C++20 support")
    exe = tmp_path_factory.mktemp("h05") / "w4nl64-hostref"
    result = subprocess.run(
        ["nice", "-n", "15", cxx, "-O2", "-std=c++20", "-Wall", "-Wextra", "-Werror",
         str(LAB / "w4nl64-hostref.cpp"), "-o", str(exe)],
        capture_output=True, text=True, env=ENV, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    return exe


def run(hostref, *args):
    return subprocess.run(["nice", "-n", "15", str(hostref), *args],
                          capture_output=True, text=True, env=ENV, timeout=120)


def test_selftest(hostref):
    result = run(hostref, "--selftest")
    assert result.returncode == 0, result.stdout + result.stderr
    for name in ("f16-exact", "bf16-rounding", "codes256-e4m3", "codes256-hand", "codes256-tk04",
                 "codes256-tk04-denormal", "codes256-tk04-finite", "codes256-tk04-packed",
                 "codes256-level", "layout-hand", "layout-roundtrip", "layout-steps",
                 "layout-wrongorder", "planes-table", "planes-second", "planes-dims", "refuse-k",
                 "two-group-hand", "bound-accepts-model", "bound-rejects-2x", "bound-sparse-tight",
                 "fixture-decode-agree", "fixture-roundtrip", "fixture-scale-unchanged",
                 "fixture-canary", "fixture-digest", "fixture-envelope", "long-k", "refuse-unstaged-scale",
                 "refuse-noscale", "refuse-nocodes", "refuse-rowrange",
                 "nonfinite-reference", "pipeline-clean", "sensitive-clean"):
        assert "st-" + name in result.stdout
    for name in ("st-mut-" + m for m in
                 ("nibble", "sign", "ftz", "e4m3nan", "group", "ascale", "unit", "parity",
                  "expert", "part", "coef", "canonical", "noscale", "nocodes", "unwritten", "redzone")):
        assert name in result.stdout
    assert "0 failed" in result.stdout


def test_pipeline(hostref):
    result = run(hostref, "--pipeline")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "RESULT PASS" in result.stdout


@pytest.mark.parametrize("seed", [0, 1, 17, 20261203])
def test_replay(hostref, tmp_path, seed):
    hashes = []
    for i in range(2):
        path = tmp_path / f"hash-{i}.txt"
        result = run(hostref, "--pipeline", "--seed", str(seed), "--tokens", "1,4,9",
                     "--n-expert", "6", "--top-k", "3", "--hash-out", str(path))
        assert result.returncode == 0, result.stdout + result.stderr
        hashes.append(path.read_bytes())
    assert hashes[0] == hashes[1]
    assert len(hashes[0].splitlines()) == 18  # two projections x three sizes x three routing variants


@pytest.mark.parametrize("fault,category", [
    ("nibble", "ref-bound"), ("sign", "ref-bound"), ("ftz", "ref-bound"),
    ("e4m3nan", "ref-bound"), ("group", "ref-bound"), ("ascale", "ref-bound"),
    ("unit", "ref-bound"), ("parity", "ref-bound"), ("expert", "ref-bound"),
    ("part", "ref-bound"), ("coef", "ref-bound"), ("canonical", "ref-bound"),
    ("noscale", "rows-written"), ("nocodes", "rows-written"),
    ("unwritten", "rows-written"), ("redzone", "margin-intact"),
])
def test_mutation_rejected(hostref, fault, category):
    result = run(hostref, "--pipeline-fault", fault, "--tokens", "4")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "FAIL " + category in result.stdout
    assert "RESULT FAIL" in result.stdout


@pytest.mark.parametrize("args", [
    [], ["--bogus"], ["--selftest", "--pipeline"], ["--pipeline-fault", "unknown"],
    ["--tokens", ""], ["--tokens", "1,"], ["--tokens", "0"], ["--tokens", "130"],
    ["--n-expert", "3"], ["--n-expert", "66"], ["--top-k", "5"],
    ["--seed", "abc"], ["--hash-out", "missing-directory/hash.txt"],
])
def test_refusal(hostref, args):
    result = run(hostref, *args)
    assert result.returncode == 2, result.stdout + result.stderr


def test_wrapper_and_disposition():
    result = subprocess.run(["bash", "-n", str(LAB / "w4nl64-hostref.sh")], capture_output=True)
    assert result.returncode == 0
    registry = (ROOT / "docs/reference/tooling/TOOL_DISPOSITION.md").read_text()
    for suffix in ("cpp", "sh"):
        assert registry.count(f"| `tools/lab/radiance/w4nl64-hostref.{suffix}` | **TRANSITIONAL** |") == 1


def build_mutant(tmp_path, before, after, name):
    source = (LAB / "w4nl64-hostref.cpp").read_text()
    assert source.count(before) == 1, name
    mutant = tmp_path / f"{name}.cpp"
    mutant.write_text(source.replace(before, after))
    exe = tmp_path / name
    result = subprocess.run(
        ["nice", "-n", "15", "g++", "-O2", "-std=c++20", "-Wall", "-Wextra", "-Werror",
         str(mutant), "-o", str(exe)],
        capture_output=True, text=True, env=ENV, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    return exe


def named_line(result, name):
    # The summary pads the name to 40 columns, so the name plus a space pins the exact check.
    line = next(l for l in result.stdout.splitlines() if l.strip().startswith(name + " "))
    return line


@pytest.mark.parametrize("reader,kind", [
    ("layout", "w4_word_fwd"),          # forward applied in the inverse step order
    ("tk04", "tk04_construct"),         # E4M3->f16 widening shifted one bit
    ("srow", "scale_row"),              # the fake's weight scale read off by one row
])
def test_source_mutation_rejected(hostref, tmp_path, reader, kind):
    if reader == "layout":
        before = "return w4_step_nibbles(w4_step_bytes(x)); }   // canonical -> stored"
        after = "return w4_step_bytes(w4_step_nibbles(x)); }   // canonical -> stored"
        named = ("st-layout-steps", "st-layout-roundtrip")
    elif reader == "tk04":
        before = "return (uint16_t)(((v & 0x7Fu) << 7) | ((v & 0x80u) << 8));"
        after = "return (uint16_t)(((v & 0x7Fu) << 6) | ((v & 0x80u) << 8));"
        named = ("st-codes256-tk04", "st-codes256-tk04-packed")
    else:
        before = "const uint8_t* srow = Fixture::scale_row(f, cls, ix, n, t);"
        after = "const uint8_t* srow = Fixture::scale_row(f, cls, ix, n ? n - 1 : 0, t);"
        named = ("st-powers-gu-class0-entry0-row1", "st-fixture-envelope")
    exe = build_mutant(tmp_path, before, after, f"mut-{reader}")
    result = subprocess.run(["nice", "-n", "15", str(exe), "--selftest"],
                            capture_output=True, text=True, env=ENV, timeout=120)
    assert result.returncode == 1, result.stdout + result.stderr
    for name in named:
        line = named_line(result, name)
        assert line.split()[-2:] == ["1", "failed"], (name, line)


@pytest.mark.parametrize("name,before,after,check", [
    ("weight-group", "m.group ? (d / 2 + 1) % (K / 64) : d / 2;",
     "m.group ? (d / 2 + 1) % (K / 64) : (d / 2 + 1) % (K / 64);", "st-two-group-hand"),
    ("part-column", "t.part_pitch + (n - t.N[cls] / 2) : n;",
     "t.part_pitch + (n - t.N[cls] / 2) + 1 : n;", "st-fixture-envelope"),
    ("second-level", "return s == 0x1p-13f;", "return s == 0x1p-12f;", "st-planes-second"),
    ("positive-dims", "if (K <= 0 || N <= 0 || N % 16 || K % 128) return false;",
     "if (K < 0 || N < 0 || N % 16 || K % 128) return false;", "st-planes-dims"),
    ("lane-reuse", "lane[d % 32] = r32(lane[d % 32] + r32(part * s));",
     "lane[d % 32] = r32(r32(part * s));", "st-long-k"),
])
def test_additional_source_mutations(hostref, tmp_path, name, before, after, check):
    exe = build_mutant(tmp_path, before, after, name)
    result = run(exe, "--selftest")
    assert result.returncode == 1, result.stdout + result.stderr
    assert int(named_line(result, check).split()[-2]) > 0, result.stdout
