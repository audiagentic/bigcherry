"""patch-lint rules that keep a bump from breaking patches for no reason (RUM79).

* A patch does not edit an upstream test file. Upstream changes those files every release; an edit anchored inside one
  breaks although nothing we ship changed. Our tests live in files of our own and reach the upstream file by one
  ``#include``: at its end, or as the first lines of config_test's option-value table. Anything added at the end of a
  file (a CMake registration) is allowed too: no upstream change moves the end. The edits that remain are listed, each
  with a reason, in the engine's ``patches/upstream-test-edits.toml``.
* A field added at the end of an ABI struct is anchored on the closing line alone, so upstream may add its own before it.
"""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

from . import registry as patch_registry

LIST_FILE = "upstream-test-edits.toml"
END = r"\Z"
#: The one place inside an upstream file where our include goes: the first line of config_test's legal_values().
OPTION_TABLE = re.escape("const std::map<std::string, std::vector<std::string>> v = {\n")
_STRUCT_END = re.compile(r"\} ?(Rad\w+);")
_OWN_INCLUDE = re.compile(r'#include "[^"\n]+\.inc"\n')


def _allowed(path: str, edit) -> bool:
    if edit.mode != "insert_after":
        return False
    if edit.anchor == END:
        return True
    return (path == "tests/config_test.cpp" and edit.anchor == OPTION_TABLE
            and _OWN_INCLUDE.fullmatch(edit.text) is not None)


def _field_problem(edit) -> str | None:
    # An anchor is a regular expression; drop the escapes to read what it names.
    plain = edit.anchor.replace("\\n", "\n").replace("\\", "")
    match = _STRUCT_END.search(plain)
    if match is None or edit.anchor.removesuffix("\\\n") == re.escape(f"}} {match.group(1)};"):
        return None
    return (f"anchors the end of struct {match.group(1)} together with other text; a field added at the end is anchored "
            "on the closing line alone")


def problems(engine: str, patches_dir: Path) -> list[str]:
    registry = patch_registry.load_registry(engine, patches_dir)
    loaded = []
    for descriptor in registry.descriptors:
        try:
            loaded.append((descriptor.patch_id,
                           patch_registry.load_implementation(engine, descriptor, root=registry.root)))
        except (OSError, TypeError, ValueError):
            continue        # the catalog gates report a package that does not load
    ours = {file_patch.path for _, file_patches in loaded for file_patch in file_patches if file_patch.create}

    listed: dict[tuple[str, str], str] = {}
    found: list[str] = []
    list_path = registry.root / LIST_FILE
    if list_path.is_file():
        for entry in tomllib.loads(list_path.read_text(encoding="utf-8")).get("keep", []):
            reason = str(entry.get("reason", "")).strip()
            if not reason:
                found.append(f"{LIST_FILE}: {entry.get('patch')}: an entry without a reason")
            for edit_id in entry.get("edits", []):
                listed[(entry.get("patch"), edit_id)] = reason

    needed: set[tuple[str, str]] = set()
    for patch_id, file_patches in loaded:
        for file_patch in file_patches:
            path = file_patch.path
            if path.startswith("abi/"):
                found.extend(f"{patch_id}:{path}:{edit.id}: {why}" for edit in file_patch.edits
                             if (why := _field_problem(edit)))
            if not path.startswith("tests/") or path in ours or Path(path).name.startswith("bc_"):
                continue
            for edit in file_patch.edits:
                if _allowed(path, edit):
                    continue
                needed.add((patch_id, edit.id))
                if (patch_id, edit.id) not in listed:
                    found.append(f"{patch_id}:{path}:{edit.id}: edits an upstream test file; put the test in a file of "
                                 f"our own and include it at the end, or list the edit with its reason in {LIST_FILE}")
    found.extend(f"{LIST_FILE}: {patch_id}:{edit_id} is listed and no such edit of an upstream test file exists"
                 for patch_id, edit_id in sorted(set(listed) - needed))
    return found
