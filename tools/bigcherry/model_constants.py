"""Model-constant execution guard (RCS12 step 1, static half).

BigCherry must not hardcode a model's shape into the core: a new model is added by data (container, manifest,
layout, arch). This scans the radiance components, patch payloads and lab scripts for model-shaped literals and
for the symbols the audit found them behind, and fails on any hit that is not listed in
engines/radiance/model_constant_guard.toml with a category and a reason.

Categories: A a bounded capacity that validates the real shape and refuses; B diagnostic or test-only; C a
model-specific value on an execution, selection or planning branch (a defect for any other shape); D configuration
that belongs in the manifest, layout or arch data; E naming, a message or a comment only. C and D entries must name
an OPEN plan item as owner: when that item is completed (or does not exist) the entry is invalid and the guard
fails, so an execution-path debt cannot outlive the change that owns it, and no calendar date is invented.

The names half (config `[names]`, entries `[[name_allow]]`): no code path may name a model or a serving config. A line of
code (comments, docstrings and the prose keys of TOML are not code) that contains one of the model-name tokens, or the stem of
any engines/radiance/configs/*.yaml, must match a `[[name_allow]]` entry (a path glob and a regex on the line) with a category
and a reason. Category T is an architecture target: a patch names the upstream architecture directory or plugin it edits, one
per architecture; the entry's reason names it. Adding a model is then a config file, not a code edit.

Archived patches and Radiance lab archives are retired evidence that is never loaded, composed or built,
so they are not an execution path and are not scanned.
"""
from __future__ import annotations

import ast
import fnmatch
import io
import re
import tokenize
import tomllib
from dataclasses import dataclass
from pathlib import Path

from bigcherry.patch.registry import ARCHIVE_DIR

CONFIG = Path("engines/radiance/model_constant_guard.toml")
PLANNING = Path("docs/planning/active")
CATEGORIES = {"A", "B", "C", "D", "E", "T"}
OWNED = {"C", "D"}


@dataclass(frozen=True)
class Hit:
    path: str
    line: int
    text: str


def load(root: Path) -> dict:
    return tomllib.loads((root / CONFIG).read_text(encoding="utf-8"))


def _is_test(path: str, patterns: list[str]) -> bool:
    return any(re.search(p, path) for p in patterns)


def _code(line: str) -> str:
    """The line without comments; whole-line comments and preprocessor lines other than includes yield nothing."""
    line = re.sub(r"/\*.*?\*/", "", line)
    line = re.sub(r"//.*$", "", line)
    stripped = line.strip()
    if stripped.startswith(("#", "*", "/*")) and not stripped.startswith("#include"):
        return ""
    return line


def scan(root: Path, config: dict) -> list[Hit]:
    scope = config["scope"]
    exts = tuple(scope["extensions"])
    literal = re.compile(
        r"(?<![\w.])(" + "|".join(str(n) for n in scope["literals"]) + r")(?![\w.])"
        r"|\.rad\b|\b(" + "|".join(scope["symbols"]) + r")\b")
    hits: list[Hit] = []
    for base in scope["roots"]:
        for path in sorted((root / base).rglob("*")):
            rel = path.relative_to(root).as_posix()
            if (not path.is_file() or not rel.endswith(exts) or "/build" in rel
                    or f"/patches/{ARCHIVE_DIR}/" in rel
                    or rel.startswith("tools/lab/radiance/archive/")
                    or _is_test(rel, scope["test_patterns"])):
                continue
            for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                code = _code(line)
                if code.strip() and literal.search(code):
                    hits.append(Hit(rel, number, line.strip()))
    return hits


def open_plan_items(root: Path) -> set[str]:
    ids: set[str] = set()
    for item in (root / PLANNING).rglob("*.md"):
        match = re.match(r"^[A-Z]+\d+", item.name)
        if match:
            ids.add(match.group(0))
    return ids


def check(root: Path) -> list[str]:
    """Every problem with the guard against the tree at `root`; empty means the tree is clean."""
    config = load(root)
    problems: list[str] = []
    allow = config.get("allow", [])
    open_items = open_plan_items(root)
    for index, entry in enumerate(allow):
        label = f"allow[{index}] {entry.get('path')}"
        for key in ("path", "anchor", "category", "reason"):
            if not entry.get(key):
                problems.append(f"{label}: missing {key}")
        if entry.get("category") not in CATEGORIES:
            problems.append(f"{label}: category must be one of {sorted(CATEGORIES)}")
        if entry.get("category") in OWNED:
            owner = entry.get("owner", "")
            if owner not in open_items:
                problems.append(f"{label}: category {entry.get('category')} needs an open plan item as owner, got {owner!r}")
    used = [0] * len(allow)
    for hit in scan(root, config):
        matched = False
        for index, entry in enumerate(allow):
            if entry.get("path") == hit.path and entry.get("anchor") and entry["anchor"] in hit.text:
                used[index] += 1
                matched = True
        if not matched:
            problems.append(f"{hit.path}:{hit.line}: model-shaped literal not in the allowlist: {hit.text[:110]}")
    for index, entry in enumerate(allow):
        if not used[index]:
            problems.append(f"allow[{index}] {entry.get('path')}: stale, no line contains {entry.get('anchor')!r}")
    return problems + check_names(root, config)


# ---- the names half ---------------------------------------------------------------------------------------------------------

def _py_code_lines(text: str) -> dict[int, str]:
    """line number -> the line of a Python file with comments and docstrings removed (other strings are code)."""
    lines = text.splitlines()
    blank: set[int] = set()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        tree = None
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                    blank.update(range(first.lineno, first.end_lineno + 1))
    comments: dict[int, int] = {}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                comments[tok.start[0]] = tok.start[1]
    except (tokenize.TokenError, IndentationError):
        pass
    out = {}
    for number, line in enumerate(lines, 1):
        if number in blank:
            continue
        out[number] = line[:comments[number]] if number in comments else line
    return out


def _other_code_lines(text: str, path: str, prose_keys: list[str]) -> dict[int, str]:
    """C-like, CMake, TOML and text files: comments and (TOML) prose-valued keys removed."""
    toml = path.endswith(".toml")
    hash_comment = toml or path.endswith((".txt", ".cmake", ".sh"))
    prose = re.compile(r"^\s*(" + "|".join(map(re.escape, prose_keys)) + r")\s*=") if toml and prose_keys else None
    out = {}
    for number, line in enumerate(text.splitlines(), 1):
        if hash_comment and line.lstrip().startswith("#"):
            continue
        if prose and prose.match(line):
            continue
        out[number] = line if hash_comment else _code(line)
    return out


def name_pattern(root: Path, names: dict) -> re.Pattern:
    stems = sorted(p.stem for p in (root / names.get("configs", "engines/radiance/configs")).glob("*.yaml"))
    tokens = list(names["tokens"]) + [re.escape(stem) for stem in stems]
    return re.compile("|".join(tokens), re.I)


def _declared_architectures(root: Path, rel: str, names: dict, cache: dict) -> list[str]:
    """The architecture stems (``qwen35`` of ``qwen35_fp8``) the patch package holding ``rel`` declares in its patch.toml."""
    for base in names.get("patch_roots", []):
        if rel.startswith(base + "/"):
            package = rel[len(base) + 1:].split("/", 1)[0]
            if package not in cache:
                toml = root / base / package / "patch.toml"
                data = tomllib.loads(toml.read_text(encoding="utf-8")) if toml.is_file() else {}
                cache[package] = [a.split("_", 1)[0].lower() for a in data.get(names.get("architecture_key", "architectures"), [])]
            return cache[package]
    return []


def _names_architecture(line: str, pattern: re.Pattern[str], stems: list[str]) -> bool:
    """True when every name on the line is the start of a declared architecture's stem (Qwen4-Exp of qwen4exp_fp8)."""
    found = [m.group(0).lower().replace("-", "") for m in pattern.finditer(line)]
    return bool(found) and all(any(stem.startswith(f) for stem in stems) for f in found)


def scan_names(root: Path, config: dict) -> list[Hit]:
    names = config.get("names")
    if not names:
        return []
    scope = config["scope"]
    pattern = name_pattern(root, names)
    exts = tuple(names["extensions"])
    hits: list[Hit] = []
    arch_cache: dict[str, list[str]] = {}
    for base in names["roots"]:
        for path in sorted((root / base).rglob("*")):
            rel = path.relative_to(root).as_posix()
            if (not path.is_file() or not rel.endswith(exts) or "/build" in rel or "__pycache__" in rel
                    or f"/patches/{ARCHIVE_DIR}/" in rel or rel.startswith("tools/lab/radiance/archive/")
                    or _is_test(rel, scope["test_patterns"] + names.get("excluded", []))):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            code = _py_code_lines(text) if rel.endswith(".py") else _other_code_lines(text, rel, names.get("prose_keys", []))
            lines = text.splitlines()
            stems = _declared_architectures(root, rel, names, arch_cache)
            for number, line in code.items():
                if pattern.search(line) and not _names_architecture(line, pattern, stems):
                    hits.append(Hit(rel, number, lines[number - 1].strip()))
    return hits


def check_names(root: Path, config: dict) -> list[str]:
    problems: list[str] = []
    allow = config.get("name_allow", [])
    open_items = open_plan_items(root)
    for index, entry in enumerate(allow):
        label = f"name_allow[{index}] {entry.get('path')}"
        for key in ("path", "match", "category", "reason"):
            if not entry.get(key):
                problems.append(f"{label}: missing {key}")
        if entry.get("category") not in CATEGORIES:
            problems.append(f"{label}: category must be one of {sorted(CATEGORIES)}")
        if entry.get("category") in OWNED and entry.get("owner", "") not in open_items:
            problems.append(f"{label}: category {entry.get('category')} needs an open plan item as owner, got {entry.get('owner')!r}")
    used = [0] * len(allow)
    for hit in scan_names(root, config):
        matched = False
        for index, entry in enumerate(allow):
            if (entry.get("path") and entry.get("match") and fnmatch.fnmatchcase(hit.path, entry["path"])
                    and re.search(entry["match"], hit.text)):
                used[index] += 1
                matched = True
        if not matched:
            problems.append(f"{hit.path}:{hit.line}: model or config name in code, not in name_allow: {hit.text[:110]}")
    for index, entry in enumerate(allow):
        if not used[index]:
            problems.append(f"name_allow[{index}] {entry.get('path')}: stale, no code line matches {entry.get('match')!r}")
    return problems
