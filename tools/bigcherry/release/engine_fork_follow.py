"""The version branch of the public forks, `bc/vX.Y.Z`, follows main (RUM81).

`engine-fork generate` makes the tree of a main commit under a local tag that is never pushed; CI builds that tree and
only then this adds it to the branch of the pinned upstream version, on both hosts. The branch only moves forward, so a
pin bump starts the next branch and leaves the old one where it was. Releases keep their tags; once a branch follows
main the publisher adds those tags and leaves the branch alone."""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from ..core import paths
from .engine_fork import check_diff, check_public, commit, git, oid, oid_of
from .engine_fork_sync import HOSTS, address, ancestor, read_refs

# the local tag the workflow generates under
TAG = "bc-radiance-0.0.0"
MARK = "BigCherry-Commit: "


def relabel(text: str, source: str) -> str:
    """The generated text names the local tag; say which main commit it is instead."""
    label = f"BigCherry main at {source[:12]}, not a release"
    # the fork has no commit or tag to link to, and no bundle will follow
    text = re.sub(r"\[Source at this tag\]\([^)]*\)\n\n|Bundle not yet attached\.\n\n", "", text)
    return (text.replace(TAG, source).replace("BC Radiance 0.0.0", label)
            .replace("release 0.0.0", label))


def rewrite(repo: str, head: str, root, source: str, scratch) -> str:
    """The tree of `head` with its README and pages relabelled."""
    env = {**os.environ, "GIT_INDEX_FILE": str(Path(scratch) / "index")}
    git(repo, "read-tree", head, env=env)
    for entry in git(repo, "ls-tree", "-rz", head, "--", "README.md", "bigcherry/README.md",
                     "bigcherry/publication.json", "bigcherry/docs").split(b"\0")[:-1]:
        meta, name = entry.split(b"\t", 1)
        mode, _, blob = meta.split()
        if not name.endswith((b".md", b"publication.json")):
            continue
        text = git(repo, "cat-file", "blob", blob.decode()).decode()
        new = relabel(text, source)
        if new != text:
            git(repo, "update-index", "--cacheinfo", mode.decode(), oid_of(repo, new.encode()), name.decode(), env=env)
    tree = git(repo, "write-tree", env=env).decode().strip()
    # only what was changed here: the rest of each file was checked by `generate`, and holds upstream's own text
    check_diff(root, repo, head, tree)
    return tree


def source_of(repo: str, tip: str) -> str | None:
    for line in git(repo, "show", "-s", "--format=%B", tip).decode().splitlines():
        if line.startswith(MARK):
            return line.removeprefix(MARK)
    return None


def branch_of(repo: str) -> str:
    """The one version branch `generate` wrote."""
    ref, = oid(repo, "for-each-ref", "--format=%(refname)", "refs/heads/bc").splitlines()
    return ref


def newest(repo: str, tips: list[str]) -> str | None:
    """The tip that every other host's tip leads to."""
    for tip in tips:
        if all(ancestor(repo, other, tip) for other in tips):
            return tip
    if tips:
        raise ValueError("the hosts' branches have diverged")
    return None


def needs_build(repo: str, published: str) -> bool:
    """Whether the generated tree holds code that the fork's branch tip in `published` does not: anything but Markdown
    pages and publication.json. That tip was built before it was added, so pages alone need no build."""
    ref = branch_of(repo)
    if ref not in read_refs(repo, published):
        return True
    git(repo, "fetch", "--quiet", "--no-tags", "--", address(published), ref)
    changed = git(repo, "diff", "--no-renames", "--name-only", "-z", "FETCH_HEAD", f"refs/tags/{TAG}^{{commit}}")
    return any(not (name == b"bigcherry/publication.json"
                    or name.endswith(b".md") and (name == b"README.md" or name.startswith(b"bigcherry/")))
               for name in changed.split(b"\0")[:-1])


def run_needs_build(args) -> int:
    changed = needs_build(str(Path(args.generated).resolve()), str(Path(args.against).resolve()))
    print(f"build={str(changed).lower()}")
    return 0


def follow(root, repo: str, source: str, hosts: dict[str, str], *, dry_run: bool = False) -> dict:
    head = oid(repo, "rev-parse", f"refs/tags/{TAG}^{{commit}}")
    patched = oid(repo, "rev-parse", head + "^")
    ref = branch_of(repo)
    refs = {host: read_refs(repo, remote) for host, remote in hosts.items()}
    for host, remote in hosts.items():
        if ref in refs[host]:
            git(repo, "fetch", "--quiet", "--no-tags", "--", address(remote), ref)
    tip = newest(repo, sorted({found[ref] for found in refs.values() if ref in found}))
    if tip:
        published = source_of(repo, tip)
        if not published:
            raise ValueError(f"{ref} holds a commit that was not made from BigCherry")
        # a slower run of an older main commit must not put it back
        if published != source and ancestor(str(root), source, published):
            return {"skipped": f"{ref} already holds the later {published}", "pushed": []}
    with tempfile.TemporaryDirectory() as scratch:
        tree = rewrite(repo, head, root, source, scratch)
    if tip and tree == oid(repo, "rev-parse", tip + "^{tree}"):
        new = tip
    else:
        parents = [tip] if tip else []
        if not tip or not ancestor(repo, patched, tip):
            parents.append(patched)
        message = f"BigCherry main {source[:12]}\n\n{MARK}{source}\n"
        check_public(root, message)
        new = commit(repo, tree, parents, oid(str(root), "show", "-s", "--format=%ct", source), message)
    pushed = []
    for host, remote in hosts.items():
        if refs[host].get(ref) == new:
            continue
        if not dry_run:
            # no force: the host refuses anything that does not move the branch forward
            git(repo, "push", "--no-follow-tags", "--", address(remote), f"{new}:{ref}")
            if read_refs(repo, remote).get(ref) != new:
                raise ValueError(f"{host}: readback differs: {ref}")
        pushed.append(host)
    return {"commit": new, "pushed": pushed}


def run(args) -> int:
    hosts = {key: value for key in HOSTS if (value := os.getenv("BC_FORK_" + key))}
    if not hosts:
        raise ValueError("no fork hosts configured")
    try:
        result = follow(paths.REPO_ROOT, str(Path(args.generated).resolve()), args.commit, hosts, dry_run=args.dry_run)
    except (ValueError, subprocess.CalledProcessError) as exc:
        print(json.dumps({"error": str(exc) if isinstance(exc, ValueError) else "git failed"}))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0
