"""The packer and the Python restore agree with the native restore on what a bundle may hold (RSP02)."""

from __future__ import annotations

from bigcherry.core.paths import REPO_ROOT
from bigcherry.release import runtime_assets as ra

INVENTORY = REPO_ROOT / "engines/radiance/components/serving/release_testdata/inventory.txt"


def test_restore_membership_matches_the_shared_inventory():
    lines = [line.split() for line in INVENTORY.read_text(encoding="utf-8").splitlines() if line]
    assert len(lines) >= 10
    for want, name in lines:
        found = any(ra.member_of(name, pattern) for pattern, _ in ra.RUN_MANIFEST)
        assert found == (want == "yes"), name
