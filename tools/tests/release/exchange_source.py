"""The exchange libraries' source as their build makes it: upstream's libr4d with the block rules of kernel-shared/exchange."""
import io
import subprocess
import sys
import tarfile
from pathlib import Path

from bigcherry.core import paths

ENGINE = paths.REPO_ROOT / "engines" / "radiance"
SHARED = ENGINE / "components" / "kernel-shared" / "exchange"
PLUGIN = ENGINE / "components" / "libexchange"
sys.path.insert(0, str(ENGINE / "rewrite"))
from r3_rewrite import rewrite  # noqa: E402


def generated(source: Path, rules: str = "rewrites-gfx12.txt") -> dict[str, str]:
    """{file name: text} for the Radiance tree `source`; AssertionError when a rule no longer finds its text."""
    texts, failures, _ = rewrite(source / "libr4d", PLUGIN / rules, None)
    assert not failures, failures
    return texts


def pinned(checkout: Path, commit: str, out: Path) -> Path:
    """Upstream's libr4d, kernelcommon and abi at `commit` under `out`, without any patch of ours."""
    archive = subprocess.check_output(["git", "-C", str(checkout), "archive", commit, "abi", "libr4d", "kernelcommon"])
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(out, filter="data")
    return out
