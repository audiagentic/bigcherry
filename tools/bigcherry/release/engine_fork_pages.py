"""The public pages of one release for its fork branch (RUM81).

The blocks are written by the release's own generator from the release's own layouts and records, so a release fills
its pages with no one running a command, and building the same release again gives the same bytes. A release without
pages in `docs/public/` gets the earlier front page."""
from __future__ import annotations

import io
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

# What the release's generator reads, with the engine's page folder.
INPUTS = ("tools", "layouts", "engines")


def build(git, root, release, engine, fork, tag, upstream_tag, scratch):
    """{page path: text}, README.md for the root of the branch and the rest for `<prefix>/docs/`, or None."""
    pages_folder = f"docs/public/{engine}"
    if "upstream-docs" not in fork or not git(root, "ls-tree", release, "--", f"{pages_folder}/README.md"):
        return None
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        source = Path(tmp)
        with tarfile.open(fileobj=io.BytesIO(git(root, "archive", "--format=tar", release, "--", *INPUTS, pages_folder))) as tar:
            tar.extractall(source, filter="data")
        # No token or key of the publish job reaches the release's code.
        # LD_LIBRARY_PATH: the runner's Python finds its own library through it.
        env = {name: os.environ[name] for name in ("PATH", "LD_LIBRARY_PATH") if name in os.environ}
        env |= {"PYTHONPATH": str(source / "tools"), "PYTHONDONTWRITEBYTECODE": "1"}
        subprocess.run([sys.executable, "-c", "from bigcherry.analysis import public_pages; public_pages.write()"],
                       cwd=source, env=env, check=True, timeout=600)
        folder = source / pages_folder
        pages = {path.relative_to(folder).as_posix(): path.read_text(encoding="utf-8")
                 for path in sorted(folder.rglob("*")) if path.suffix in (".md", ".svg")}
    values = {"UPSTREAM_DOCS": fork["upstream-docs"].format(tag=upstream_tag),
              "UPSTREAM_VERSION": upstream_tag.removeprefix("v"), "RELEASE": tag.rsplit("-", 1)[1]}
    for name, value in values.items():
        pages["README.md"] = pages["README.md"].replace(name, value)
    return pages
