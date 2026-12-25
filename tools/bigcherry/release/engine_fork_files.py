"""RUM70 step 4: a GitHub release in the fork with the three files of BigCherry's release, byte for byte.

Nothing is built or changed. Only gh() talks to GitHub; a page is a draft until all three files read back equal.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from bigcherry.release import engine_fork as generator
from bigcherry.release.ci_bundle import TAG
from bigcherry.release.runtime_assets import (CI_ARCHIVE, CI_RECEIPT_SUFFIX, SCHEMA, BundleError,
                                             check_layout_free_archive)
from bigcherry.source.identity import source_slice_id

SOURCE = "audiagentic/bigcherry"


def gh(*args):
    return subprocess.check_output(["gh", *args], timeout=1800)


def pages(run, repo):
    """Every release of a repository, drafts included, by tag."""
    lines = run("api", "--paginate", "--jq", ".[]", f"repos/{repo}/releases?per_page=100")
    return {page["tag_name"]: page for page in map(json.loads, lines.splitlines())}


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            value.update(chunk)
    return value.hexdigest()


def download(run, repo, tag, names, into):
    into.mkdir()
    for name in names:
        run("release", "download", tag, "--repo", repo, "--pattern", name, "--dir", str(into))
    return {name: (into / name).stat().st_size for name in names}


def version(tag):
    return tuple(int(part) for part in tag.rsplit("-", 1)[1].split("."))


def has_layouts(receipt):
    return any(n.startswith(("configs/", "layouts/", "heat/")) for n in receipt["file_names"])


def check_receipt(release, info, receipt, name):
    """The receipt describes this archive and the source the fork's tag was generated from."""
    origin = receipt.get("release_tag", "")
    if (
        receipt.get("schema") != SCHEMA
        or receipt.get("name") != name
        or name != f"bigcherryrad-{receipt.get('plan_id')}.tar.gz"
    ):
        raise ValueError("receipt does not describe the archive")
    # A reused bundle keeps the receipt of the release that built it.
    if not TAG.fullmatch(origin) or version(origin) > version(release.tag):
        raise ValueError("receipt is for another release")
    if receipt.get("source_slice_id") != source_slice_id(
        upstream_revision=info["upstream_commit"], tree_oid=info["source_tree_oid"]
    ):
        raise ValueError("receipt is for another source tree")
    if info.get("bundle_sha256") not in (None, receipt.get("sha256")):
        raise ValueError("bundle differs from the one the tag names")


def publish_one(run, fork, release, info, page, source_page, newest, scratch, root):
    name = release.receipt.removesuffix(CI_RECEIPT_SUFFIX) + ".tar.gz"
    if not CI_ARCHIVE.fullmatch(name):
        raise ValueError("invalid archive name")
    files = [release.receipt, name, name + ".sha256"]
    have = {a["name"]: a["size"] for a in page["assets"]} if page else {}
    if page and not page["draft"] and set(files) <= set(have):
        return None
    ours = scratch / "ours"
    download(run, SOURCE, release.tag, files[:1], ours)
    receipt = json.loads((ours / release.receipt).read_text())
    if has_layouts(receipt):
        return "layouts"
    check_receipt(release, info, receipt, name)
    for other in files[1:]:
        run("release", "download", release.tag, "--repo", SOURCE, "--pattern", other, "--dir", str(ours))
    if digest(ours / name) != receipt["sha256"] or (ours / (name + ".sha256")).read_text() != f"{receipt['sha256']}  {name}\n":
        raise ValueError("wrong checksum")
    try:    # the archive's own members, whatever the receipt says
        check_layout_free_archive(ours / name)
    except BundleError as exc:
        raise ValueError(str(exc)) from exc
    if not page:
        notes = scratch / "notes.md"
        notes.write_text(source_page.get("body") or release.title)
        generator.check_public(root, release.title + "\n" + notes.read_text())
        run("release", "create", release.tag, "--repo", fork, "--verify-tag", "--draft",
            "--title", release.title, "--notes-file", str(notes))
    missing = [str(ours / f) for f in files if f not in have]
    if missing:
        run("release", "upload", release.tag, *missing, "--repo", fork)
    theirs = scratch / "theirs"
    sizes = download(run, fork, release.tag, files, theirs)
    for f in files:
        if sizes[f] != (ours / f).stat().st_size or digest(theirs / f) != digest(ours / f):
            raise ValueError(f"{f} in the fork differs")
    # A release published late must not become the fork's "Latest".
    run("release", "edit", release.tag, "--repo", fork, "--draft=false",
        *(() if release.tag == newest else ("--latest=false",)))
    return "published"


def publish_files(fork, releases, published, root, scratch, run=gh):
    """`published` maps each release tag on the fork to its publication.json."""
    result = {"published": [], "no_page": [], "errors": []}
    wanted = [r for r in releases if r.receipt and r.tag in published]
    if not wanted:
        return result
    there, here = pages(run, fork), pages(run, SOURCE)
    newest = max((tag for tag, page in here.items() if TAG.fullmatch(tag) and not page["draft"]), key=version)
    for r in wanted:
        try:
            with tempfile.TemporaryDirectory(dir=scratch) as tmp:
                done = publish_one(run, fork, r, published[r.tag], there.get(r.tag), here[r.tag], newest, Path(tmp), root)
        except subprocess.SubprocessError:
            result["errors"].append(f"{r.tag}: files: retry required")
            continue
        except (KeyError, OSError, ValueError, RuntimeError) as exc:
            reason = str(exc) if type(exc) is ValueError else type(exc).__name__
            result["errors"].append(f"{r.tag}: files: {reason}")
            continue
        if done:
            result["published" if done == "published" else "no_page"].append(r.tag)
    return result
