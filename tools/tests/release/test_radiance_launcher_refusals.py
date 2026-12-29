"""Review upstream launch refusals before accepting a new Radiance pin."""
from collections import Counter
import re
import subprocess
import sys
from pathlib import Path

import pytest

from bigcherry.core.csource import find_braced_block, strip_noise
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from _vtp_promotion_support import CANDIDATE_COMMIT, REPO, radiance_checkout

# Move only after reviewing the reported additions against the calling rows.
REVIEWED = "9de96b5faed138c869a36611e8f269d229454c4c"
SYMBOL = re.compile(r"\b\w+_rad_\w+\b")
LAUNCH = re.compile(
    r"\bint\s+(\w+_rad_\w+)\s*\(\s*const\s+RadArgs\s*\*[^;{}()]*\bRadStream\b[^;{}()]*\)\s*\{"
)


def consumers():
    root = REPO / "engines/radiance/components"
    names = set()
    for folder in root.iterdir():
        if not folder.name.startswith("lib") and folder.name != "kernel-shared":
            continue
        for path in folder.rglob("*"):
            if path.suffix in {".cpp", ".hip", ".h", ".inc", ".rw", ".cmake"}:
                names.update(SYMBOL.findall(strip_noise(path.read_text())))
    return names


def refusals(text, names):
    """Keep the guard as well as the return code, including string-valued parameter keys."""
    clean = strip_noise(text)
    result = Counter()
    for match in LAUNCH.finditer(clean):
        name = match[1]
        if name not in names:
            continue
        block = find_braced_block(clean, match.end() - 1)
        assert block, f"Inspect unbalanced launcher {name} manually"
        start, end = block
        for ret in re.finditer(r"\breturn\b[^;{}]*\bRAD_E_\w+[^;{}]*;", clean[start:end]):
            pos = start + ret.start()
            prev = max(clean.rfind(ch, start, pos) for ch in ";{}")
            # Include the guard of a braced single-return condition too.
            if prev > start and clean[prev] == "{":
                prev = max(clean.rfind(ch, start, prev) for ch in ";{}")
            statement = " ".join(text[prev + 1:start + ret.end()].split())
            result[name, statement] += 1
    return result


def added(checkout, old, new, names):
    def git(*args):
        return subprocess.check_output(["git", "-C", checkout, *args])

    changed = git("diff", "--no-renames", "--name-only", "-z", old, new, "--",
                  "lib*/*.hip", "lib*/*.cpp", "lib*/*.h", "kernelcommon/*.h")
    paths = [p.decode() for p in changed.split(b"\0") if p]

    def snapshot(rev):
        found = Counter()
        if not paths:
            return found
        for path in git("ls-tree", "-r", "--name-only", "-z", rev, "--", *paths).split(b"\0"):
            if path:
                text = git("show", f"{rev}:{path.decode()}").decode()
                if names.intersection(SYMBOL.findall(text)):
                    found.update(refusals(text, names))
        return found

    return snapshot(new) - snapshot(old)


def test_new_upstream_launcher_refusals():
    if REVIEWED == CANDIDATE_COMMIT:
        return
    checkout = radiance_checkout()
    if not checkout:
        pytest.skip("set RADIANCE_SRC to a checkout containing the Radiance pin")
    names = consumers()
    assert "r3d_rad_moe_gemm_mxfp4a8" in names
    changes = added(checkout, REVIEWED, CANDIDATE_COMMIT, names)
    assert not changes, "Review new launch refusals before moving REVIEWED:\n" + "\n".join(
        f"{name}: {guard}" for name, guard in sorted(changes.elements())
    )


def test_mxfp4_tail_refusal_is_visible():
    name = "r3d_rad_moe_gemm_mxfp4a8"
    old = f'int {name}(const RadArgs* a, RadStream s) {{ return RAD_OK; }}'
    guard = 'if (r3d_geti_or(a, "no_zero_tail", 0) != 0) return R3D_NO(RAD_E_UNSUPPORTED);'
    new = old.replace("return RAD_OK;", guard + "\nreturn RAD_OK;")
    names = {name}
    assert refusals(new, names) - refusals(old, names) == {(name, guard): 1}
    assert not refusals(new, set())
    assert not refusals(old.replace("return RAD_OK;", f"/* {guard} */ return RAD_OK;"), names)
