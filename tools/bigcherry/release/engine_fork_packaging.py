"""RUM72: apply BigCherry's edits to upstream Radiance's packaging files (engines/radiance/fork/packaging.toml).

Every edit names upstream's exact text and applies exactly once; anything else is refused by the edit's name, so a
pin bump that moves the text fails here and not at a user's build.
"""

import hashlib
import tomllib


class PackagingError(ValueError):
    """An edit that does not apply to the file it names."""


def load(text):
    """The declared edits, in the order they apply."""
    edits = tomllib.loads(text).get("edit", [])
    seen = set()
    for edit in edits:
        keys = set(edit)
        if keys not in ({"file", "name", "old", "new"}, {"file", "name", "from", "to", "sha256", "new"}):
            raise PackagingError(f"{edit.get('name', '?')}: unknown or missing keys")
        if (edit["file"], edit["name"]) in seen:
            raise PackagingError(f"{edit['name']}: declared twice")
        seen.add((edit["file"], edit["name"]))
    return edits


def _once(text, anchor, edit):
    found = text.count(anchor) if anchor else 0
    if found != 1:
        raise PackagingError(f"{edit['file']}: {edit['name']}: anchor found {found} times, expected once")
    return text.index(anchor)


def apply(text, edit):
    """`text` with one edit applied."""
    if "old" in edit:
        start = _once(text, edit["old"], edit)
        end = start + len(edit["old"])
    else:
        start = _once(text, edit["from"], edit)
        end = _once(text, edit["to"], edit) if edit["to"] else len(text)
        if end <= start or hashlib.sha256(text[start:end].encode()).hexdigest() != edit["sha256"]:
            raise PackagingError(f"{edit['file']}: {edit['name']}: upstream changed the text this replaces")
    return text[:start] + edit["new"] + text[end:]


def packaged(read, edits):
    """{path: new content} of every edited file; `read(path)` gives upstream's content."""
    files = {}
    for edit in edits:
        path = edit["file"]
        files[path] = apply(files[path] if path in files else read(path), edit)
    return files
