"""PA45 / MEN25: promote qualified patches into an engine's production patch set.

Engine-agnostic: the patch tree, recipes, production patch set and production source all come from the engine's own
declaration (engines/<name>/engine.toml, [layout] and [promotion]); nothing here names an engine."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from ..core import engines
from ..patch import profile_evidence
from ..patch.package_tests import package_test_files
from ..patch.registry import is_reserved_part
from . import notes as release_notes
from . import pin_release


class PatchPromoteError(RuntimeError):
    pass


@dataclass(frozen=True)
class PatchInfo:
    patch_id: str
    root: Path
    state: str
    kind: str
    plan_ids: tuple[str, ...]


@dataclass(frozen=True)
class PromotionResult:
    branch: str
    title: str
    pr_url: str
    changed_files: tuple[str, ...]
    release_pending: bool = False


def _run(root: Path, *cmd: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    tools = str(root / "tools")
    env["PYTHONPATH"] = tools + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    done = subprocess.run(
        list(cmd),
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    if check and done.returncode != 0:
        detail = (done.stderr or done.stdout).strip()
        raise PatchPromoteError(
            f"{' '.join(cmd)} failed ({done.returncode}): {detail[-1200:]}"
        )
    return done


def _git(root: Path, *args: str, check: bool = True) -> str:
    return _run(root, "git", *args, check=check).stdout.strip()


def _layout(root: Path, engine: str) -> engines.EngineLayout:
    try:
        layout = engines.load(root, engine)
    except engines.EngineError as exc:
        raise PatchPromoteError(str(exc)) from exc
    if not layout.promotion_patch_set or not layout.promotion_source:
        raise PatchPromoteError(
            f"engine {engine!r} declares no [promotion] patch-set/source in its engine.toml, so it has no production set "
            "to promote into"
        )
    return layout


def _load_patch(root: Path, layout: engines.EngineLayout, patch_id: str) -> PatchInfo:
    patch_root = layout.patches_root(root) / patch_id
    path = patch_root / "patch.toml"
    if not path.is_file():
        raise PatchPromoteError(f"unknown patch {patch_id!r}: {path} is missing")
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    if raw.get("id") != patch_id:
        raise PatchPromoteError(f"{path}: id does not match directory")
    state = str(raw.get("state", ""))
    if state not in {"untested", "evaluated", "validated"}:
        raise PatchPromoteError(
            f"{patch_id}: state {state!r} is not promotable"
        )
    kind = str(raw.get("kind", ""))
    plan_ids = tuple(str(x) for x in raw.get("plan-ids", []))
    if not plan_ids and raw.get("plan-item"):
        plan_ids = (str(raw["plan-item"]),)
    return PatchInfo(patch_id, patch_root, state, kind, plan_ids)


def _read_evidence(spec: str) -> tuple[Path, str]:
    if not spec.startswith("@") or len(spec) == 1:
        raise PatchPromoteError("--evidence must be @<file>")
    path = Path(spec[1:]).expanduser().resolve()
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PatchPromoteError(f"cannot read evidence file {path}: {exc}") from exc
    if not text.strip():
        raise PatchPromoteError("evidence file is empty")
    return path, text.rstrip()


def _named_models(evidence: str) -> set[str]:
    models: set[str] = set()
    for line in evidence.splitlines():
        match = re.match(r"\s*(?:model|model-id)\s*:\s*(\S.*)\s*$", line, re.I)
        if match:
            models.add(match.group(1).strip().casefold())
    return models


def _replace_once(text: str, pattern: str, replacement: str, *, label: str, flags: int = 0) -> str:
    out, count = re.subn(pattern, replacement, text, count=1, flags=flags)
    if count != 1:
        raise PatchPromoteError(f"{label}: expected one match, found {count}")
    return out


def _set_state(info: PatchInfo, *, target_state: str = "validated") -> list[Path]:
    changed: list[Path] = []
    toml_path = info.root / "patch.toml"
    py_path = info.root / "patch.py"
    summary_path = info.root / "SUMMARY.md"
    for path in (toml_path, summary_path):
        if not path.is_file():
            raise PatchPromoteError(f"{info.patch_id}: required file missing: {path.name}")

    text = toml_path.read_text(encoding="utf-8")
    text = _replace_once(
        text,
        r'(?m)^state[ \t]*=[ \t]*"[^"]+"[ \t]*$',
        f'state = "{target_state}"',
        label=f"{info.patch_id}/patch.toml state",
    )
    toml_path.write_text(text, encoding="utf-8", newline="\n")
    changed.append(toml_path)

    if py_path.is_file():
        text = py_path.read_text(encoding="utf-8")
        # [ \t], not \s: \s would also take the line break and any blank lines after the field, which changes the
        # file beyond the state and with it the digest the evidence records as provenance
        if re.search(r'(?m)^STATE[ \t]*=[ \t]*"[^"]+"[ \t]*$', text):
            text = _replace_once(
                text,
                r'(?m)^STATE[ \t]*=[ \t]*"[^"]+"[ \t]*$',
                f'STATE = "{target_state}"',
                label=f"{info.patch_id}/patch.py STATE",
            )
            py_path.write_text(text, encoding="utf-8", newline="\n")
            changed.append(py_path)

    text = summary_path.read_text(encoding="utf-8")
    text = _replace_once(
        text,
        r"(?m)^\*\*Status:\*\*[ \t]+\S+[ \t]*$",
        f"**Status:** {target_state}",
        label=f"{info.patch_id}/SUMMARY.md status",
    )
    summary_path.write_text(text, encoding="utf-8", newline="\n")
    changed.append(summary_path)
    return changed


def _promote_default_on(info: PatchInfo, evidence: str) -> list[Path]:
    models = _named_models(evidence)
    if len(models) < 2:
        raise PatchPromoteError(
            f"{info.patch_id}: --default-on requires evidence with at least two "
            "distinct 'Model:' or 'Model-ID:' lines"
        )
    py_path = info.root / "patch.py"
    text = py_path.read_text(encoding="utf-8")
    env_matches = re.findall(
        r'EnvDoc\(\s*"([^"]+)"[\s\S]{0,240}?"0 \(off\)"',
        text,
    )
    if len(env_matches) != 1:
        raise PatchPromoteError(
            f"{info.patch_id}: --default-on requires exactly one EnvDoc defaulted "
            f"to '0 (off)', found {len(env_matches)}"
        )
    flag = env_matches[0]
    if text.count(f'getenv("{flag}")') != 1:
        raise PatchPromoteError(
            f"{info.patch_id}: cannot identify one runtime gate for {flag}"
        )
    return_patterns = (
        r"return s != nullptr && atoi\(s\) != 0;",
        r"return s && atoi\(s\) != 0;",
    )
    matches = [p for p in return_patterns if re.search(p, text)]
    if len(matches) != 1:
        raise PatchPromoteError(
            f"{info.patch_id}: unsupported default-off gate shape for {flag}"
        )
    text = _replace_once(
        text,
        matches[0],
        "return s == nullptr || atoi(s) != 0;",
        label=f"{info.patch_id} default gate",
    )
    text = _replace_once(
        text,
        r'"0 \(off\)"',
        '"1 (on)"',
        label=f"{info.patch_id} EnvDoc default",
    )
    py_path.write_text(text, encoding="utf-8", newline="\n")

    note = (
        f"\n\nDefault-on promotion: `{flag}` now defaults on; set "
        f"`{flag}=0` to restore the prior path. Qualified on "
        f"{len(models)} named models.\n"
    )
    summary = info.root / "SUMMARY.md"
    summary.write_text(
        summary.read_text(encoding="utf-8").rstrip() + note,
        encoding="utf-8",
        newline="\n",
    )
    return [py_path, summary]


def _write_release_evidence(root: Path, info: PatchInfo, evidence: str) -> Path:
    path = root / "releases" / "evidence" / f"{info.patch_id}-promotion.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"# {info.patch_id} promotion evidence\n\n{evidence.strip()}\n",
        encoding="utf-8",
        newline="\n",
    )
    return path


def _summary_paragraph(info: PatchInfo) -> str:
    """The first paragraph under ``## Summary`` of the package's SUMMARY.md, or its status line when it has none."""
    summary = info.root / "SUMMARY.md"
    text = summary.read_text(encoding="utf-8") if summary.is_file() else ""
    match = re.search(r"(?ms)^## Summary\s*\n+(.+?)(?:\n\s*\n|\Z)", text)
    return match.group(1).strip() if match else f"{info.patch_id}: see SUMMARY.md."


def _write_promotion_record(info: PatchInfo, evidence: str, *, diagnostic: bool = False) -> Path:
    """Record the promotion evidence in the package README, keeping the README layout every package doc has
    (## Summary, ## Outcome, ## Detail; tools/tests/test_docs_catalog.py): a new README is created in that layout,
    an existing one gets the record appended under its Detail section."""
    readme = info.root / "README.md"
    target = "Diagnostic" if diagnostic else "Validated"
    record = f"### Promotion record\n\nTier: {profile_evidence.DIAGNOSTIC_TIER if diagnostic else profile_evidence.TIER}\n\n{evidence.strip()}\n"
    if not readme.is_file():
        readme.write_text(
            f"# {info.patch_id}\n\n## Summary\n\n{_summary_paragraph(info)}\n\n## Outcome\n\n"
            f"{target} on the promotion evidence below.\n\n## Detail\n\n{record}",
            encoding="utf-8", newline="\n",
        )
        return readme
    existing = readme.read_text(encoding="utf-8")
    if "### Promotion record" in existing:
        record = f"### Promotion evidence\n\n{evidence.strip()}\n"
    if not all(re.search(rf"(?m)^## {h}\s*$", existing) for h in ("Summary", "Outcome", "Detail")):
        # bring an older README into the layout: its body becomes the start of Detail
        title, _, body = existing.partition("\n")
        title = title if title.startswith("# ") else f"# {info.patch_id}"
        existing = (f"{title}\n\n## Summary\n\n{_summary_paragraph(info)}\n\n## Outcome\n\n"
                    f"{target} on the promotion evidence below.\n\n## Detail\n\n{body.strip()}\n")
    readme.write_text(existing.rstrip() + "\n\n" + record, encoding="utf-8", newline="\n")
    return readme


def _refresh_generated_docs(root: Path, engine: str) -> list[Path]:
    """Regenerate what a promotion changes in the docs: the enhancement catalogs, and the validated-patch count in
    the root README (both checked by tools/tests/test_docs_catalog.py in CI)."""
    _check_command(root, [sys.executable, "tools/docs/generate_engine_enhancement_summaries.py"], "enhancement catalogs")
    patches = [p for p in (root / "engines" / engine / "patches").glob("*/patch.toml") if not is_reserved_part(p.parent.name)]
    validated = sum(tomllib.loads(p.read_text(encoding="utf-8"))["state"] == "validated" for p in patches)
    readme = root / "README.md"
    text = readme.read_text(encoding="utf-8")
    # The README names the engine by its upstream project (llama.cpp, Radiance): matched case-insensitively, the
    # README's own capitalisation kept.
    label = engines.load(root, engine).upstream_name
    updated = re.sub(
        rf"({re.escape(label)}) has \d+ validated patch(es)?",
        lambda m: f"{m.group(1)} has {validated} validated patch" + ("es" if validated != 1 else ""),
        text, count=1, flags=re.IGNORECASE,
    )
    readme.write_text(updated, encoding="utf-8", newline="\n")
    catalogs = (root / "docs/reference/engines/radiance/ENHANCEMENTS.md", root / "docs/reference/engines/llamacpp/PATCHES.md")
    return [readme, *(c for c in catalogs if c.is_file())]


def _replace_section_patches(text: str, section: str, patches: Iterable[str], recipes: str, *, field: str = "patches") -> str:
    section_re = re.compile(
        rf"(?ms)(^\[{re.escape(section)}\]\s*\n)(.*?)(?=^\[|\Z)"
    )
    match = section_re.search(text)
    if not match:
        raise PatchPromoteError(f"{recipes}: missing [{section}]")
    body = match.group(2)
    rendered_items = list(patches)
    if len(rendered_items) <= 1:
        rendered = f"{field} = [" + ", ".join(json.dumps(x) for x in rendered_items) + "]"
    else:
        rendered = f"{field} = [\n" + "".join(
            f"  {json.dumps(x)},\n" for x in rendered_items
        ) + "]"
    new_body, count = re.subn(
        rf"(?ms)^{re.escape(field)}\s*=\s*\[.*?\]",
        rendered,
        body,
        count=1,
    )
    if count != 1:
        raise PatchPromoteError(f"{recipes}: [{section}] has no {field} array")
    return text[: match.start(2)] + new_body + text[match.end(2) :]


def _remove_section_patches(text: str, section: str, current: Iterable[str], removed: Iterable[str],
                            recipes: str) -> str:
    """Remove ids from a section's patches array in place: every other line, comment and indent is kept."""
    removed = set(removed)
    current = list(current)
    if not removed & set(current):
        return text
    section_re = re.compile(rf"(?ms)(^\[{re.escape(section)}\]\s*\n)(.*?)(?=^\[|\Z)")
    match = section_re.search(text)
    if not match:
        raise PatchPromoteError(f"{recipes}: missing [{section}]")
    array = re.search(r"(?ms)^patches\s*=\s*\[[ \t]*\n(.*?)^[ \t]*\]", match.group(2))
    if not array:
        # a one-line or empty array has no per-entry comments to keep
        return _replace_section_patches(text, section, [p for p in current if p not in removed], recipes)
    kept = []
    item = re.compile(r'"([^"]+)"[ \t]*,?[ \t]*')
    for line in array.group(1).splitlines(keepends=True):
        code, hash_, comment = line.partition("#")
        new_code = item.sub(lambda m: "" if m.group(1) in removed else m.group(0), code)
        if new_code == code:
            kept.append(line)
        elif new_code.strip():   # other entries stay on this line, with its comment
            kept.append(new_code.rstrip() + (" " + hash_ + comment if hash_ else "\n"))
        # a line that held only removed entries goes, with the comment that annotated them
    body = match.group(2)
    new_body = body[: array.start(1)] + "".join(kept) + body[array.end(1):]
    return text[: match.start(2)] + new_body + text[match.end(2):]


def _append_section_patches(text: str, section: str, current: Iterable[str], added: Iterable[str],
                            recipes: str) -> str:
    """Append ids to a section's patches array in place: every existing line, comment and indent is kept."""
    added = list(added)
    if not added:
        return text
    section_re = re.compile(rf"(?ms)(^\[{re.escape(section)}\]\s*\n)(.*?)(?=^\[|\Z)")
    match = section_re.search(text)
    if not match:
        raise PatchPromoteError(f"{recipes}: missing [{section}]")
    array = re.search(r"(?ms)^patches\s*=\s*\[[ \t]*\n(.*?)^\]", match.group(2))
    if not array:
        # a one-line or empty array has no per-entry comments to keep
        return _replace_section_patches(text, section, [*current, *added], recipes)
    body = array.group(1)
    indents = re.findall(r'(?m)^([ \t]*)"[^"\n]+"', body)
    indent = indents[-1] if indents else "    "
    lines = body.splitlines(keepends=True)
    for i in range(len(lines) - 1, -1, -1):  # the last entry needs a trailing comma before more follow
        entry = re.match(r'^([ \t]*"[^"\n]+")([ \t]*)(#.*)?(\r?\n?)$', lines[i])
        if entry:
            lines[i] = f"{entry.group(1)},{entry.group(2)}{entry.group(3) or ''}{entry.group(4)}"
            break
        if re.match(r'^[ \t]*"[^"\n]+",', lines[i]):
            break
    body = "".join(lines)
    if body and not body.endswith("\n"):
        body += "\n"
    body += "".join(f"{indent}{json.dumps(x)},\n" for x in added)
    start = match.start(2) + array.start(1)
    end = match.start(2) + array.end(1)
    return text[:start] + body + text[end:]


def _update_recipes(root: Path, layout: engines.EngineLayout, patch_ids: tuple[str, ...]) -> Path:
    path = layout.recipes_path(root)
    text = path.read_text(encoding="utf-8")
    raw = tomllib.loads(text)
    sets = raw.get("patch-set", {})
    target = layout.promotion_patch_set
    production = list(sets.get(target, {}).get("patches", []))
    text = _append_section_patches(
        text, f"patch-set.{target}", production, [p for p in patch_ids if p not in production], layout.recipes
    )

    # A promoted patch lives only in the production set: it leaves every other patch set (e.g. a diagnostic set that
    # carried it while untested), so it cannot sit in a set whose required state no longer describes it. A source that
    # reached the patch through such a set without also selecting the production set would silently lose it, so that
    # fails the promotion instead.
    promoted = set(patch_ids)
    sources = raw.get("source", {})
    for set_name, config in sets.items():
        if set_name == target:
            continue
        selected = list(config.get("patches", []))
        reduced = [p for p in selected if p not in promoted]
        if reduced == selected:
            continue
        for source_name, source in sources.items():
            source_sets = list(source.get("patch-sets", []))
            if set_name in source_sets and target not in source_sets:
                lost = sorted(promoted & set(selected))
                raise PatchPromoteError(
                    f"source {source_name!r} selects {', '.join(lost)} through patch set {set_name!r} but not the "
                    f"production set {target!r}; promoting would drop it from that source. Add {target!r} to the "
                    "source first."
                )
        text = _remove_section_patches(text, f"patch-set.{set_name}", selected, promoted, layout.recipes)

    # Experiments: the promoted patch leaves them, because an experiment layered on a source that now carries it
    # through the production set would repeat a base module, which resolution refuses. A source that pairs an
    # experiment with a base lacking the production set (a control or native baseline) builds that experiment
    # without the patch afterwards: that is the promotion retiring the experiment, not a silent loss. Production-
    # derived sources must carry the production set (radiance: test_radiance_sources_share_production).
    experiments = raw.get("experiment", {})
    for name, config in experiments.items():
        selected = list(config.get("patches", []))
        if promoted & set(selected):
            text = _remove_section_patches(text, f"experiment.{name}", selected, promoted, layout.recipes)
    expected = {
        **{f"patch-set.{n}": [p for p in c.get("patches", []) if n == target or p not in promoted]
           for n, c in sets.items()},
        **{f"experiment.{n}": [p for p in c.get("patches", []) if p not in promoted] for n, c in experiments.items()},
    }
    expected[f"patch-set.{target}"] = production + [p for p in patch_ids if p not in production]
    # Semantic postcondition: whatever the array layout, the edited file must hold exactly these lists.
    try:
        edited = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise PatchPromoteError(f"{layout.recipes}: recipe edit produced invalid TOML: {exc}") from exc
    actual = {
        **{f"patch-set.{n}": list(c.get("patches", [])) for n, c in edited.get("patch-set", {}).items()},
        **{f"experiment.{n}": list(c.get("patches", [])) for n, c in edited.get("experiment", {}).items()},
    }
    if actual != expected:
        wrong = sorted(k for k in expected if actual.get(k) != expected[k])
        raise PatchPromoteError(f"{layout.recipes}: recipe edit did not produce the expected patch lists: {wrong}")
    path.write_text(text, encoding="utf-8", newline="\n")
    # Parse the emitted TOML so a formatting bug cannot escape to the checks.
    tomllib.loads(text)
    return path


def _check_command(root: Path, args: list[str], label: str) -> None:
    done = _run(root, *args, check=False)
    if done.returncode != 0:
        detail = (done.stderr or done.stdout).strip()
        raise PatchPromoteError(f"{label} failed:\n{detail[-1600:]}")


def _run_checks(root: Path, layout: engines.EngineLayout, infos: tuple[PatchInfo, ...], *, diagnostic: bool = False) -> None:
    for info in infos:
        central = root / "tools" / "tests" / "patch" / f"test_{info.patch_id}.py"
        tests = [path for path in (central,) if path.is_file()] + package_test_files(root, layout.name, info.patch_id)
        if tests:
            _check_command(root, [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *map(str, tests)],
                           f"{info.patch_id} tests")
        if not diagnostic:
            _check_command(
            root,
            [
                sys.executable,
                "-m",
                "bigcherry",
                "--engine",
                layout.name,
                "patch-verify-evidence",
                info.patch_id,
                "--no-legacy-grandfather",
            ],
            f"{info.patch_id} evidence verification",
        )
    for test in (
        "tools/tests/patch/test_patch_catalog.py",
        "tools/tests/patch/test_patch_governance.py",
        "tools/tests/patch/test_recipes.py",
    ):
        _check_command(root, [sys.executable, test], test)
    _check_command(root, [sys.executable, "-m", "bigcherry", "patch-lint"], "patch-lint")
    _check_command(
        root,
        [sys.executable, "-m", "bigcherry", "--engine", layout.name, "patch-rebase-check", "--source",
         layout.promotion_source],
        "production composition/rebase check",
    )


_CHECK_LABELS = {
    "mechanics": "mechanics",
    "activation": "activation",
    "identity": "identity",
    "a/b": "ab",
    "no-regression": "no-regression",
}


def _evidence_checks(evidence: str) -> dict[str, str]:
    """The 'Mechanics:', 'Activation:', 'Identity:', 'A/B:' and 'No-regression:' lines of an evidence file."""
    checks: dict[str, str] = {}
    for line in evidence.splitlines():
        match = re.match(r"\s*(?:[-*]\s*)?([A-Za-z/-]+)\s*:\s*(\S.*?)\s*$", line)
        if match and match.group(1).casefold() in _CHECK_LABELS:
            checks.setdefault(_CHECK_LABELS[match.group(1).casefold()], match.group(2))
    return checks


def _model_names(evidence: str) -> tuple[str, ...]:
    names: list[str] = []
    for line in evidence.splitlines():
        match = re.match(r"\s*(?:model|model-id)\s*:\s*(\S.*?)\s*$", line, re.I)
        if match and match.group(1).casefold() not in {n.casefold() for n in names}:
            names.append(match.group(1))
    return tuple(names)


def _is_default_on(info: PatchInfo) -> bool:
    """True when the patch declares a runtime flag that is on unless switched off."""
    py_path = info.root / "patch.py"
    if not py_path.is_file():
        return False
    return re.search(r'EnvDoc\(\s*"[^"]+"[\s\S]{0,240}?"1 \(on\)"', py_path.read_text(encoding="utf-8")) is not None


def _profile_evidence(root: Path, layout: engines.EngineLayout, info: PatchInfo,
                      evidence: str, *, diagnostic: bool = False) -> profile_evidence.ProfileEvidence:
    """The lightweight promotion record for a patch, built after any default flip."""
    record = profile_evidence.ProfileEvidence(
        patch_id=info.patch_id,
        default_on=False if diagnostic else _is_default_on(info),
        models=() if diagnostic else _model_names(evidence),
        checks=({key: value for key, value in _evidence_checks(evidence).items()
                 if key in profile_evidence.DIAGNOSTIC_CHECKS}
                if diagnostic else _evidence_checks(evidence)),
        tier=profile_evidence.DIAGNOSTIC_TIER if diagnostic else profile_evidence.TIER,
    )
    lacking = profile_evidence.problems(record)
    if lacking:
        guidance = (
            "It needs only 'Mechanics:' and 'Activation:' lines (patch tests, lint and a marker/count)."
            if diagnostic else
            "It needs 'Model:', 'Mechanics:', 'Activation:', 'Identity:' and 'A/B:' lines, and for a "
            "default-on patch a 'No-regression:' line and a second 'Model:' line."
        )
        raise PatchPromoteError(
            f"{info.patch_id}: the evidence file does not meet the {record.tier} tier: "
            + "; ".join(lacking) + ". " + guidance
        )
    return record


def _preflight(root: Path, layout: engines.EngineLayout, infos: tuple[PatchInfo, ...], *, diagnostic: bool = False) -> None:
    """Promotion gates for each patch, against a rebase report made now for exactly that patch over production."""
    recipes = tomllib.loads(layout.recipes_path(root).read_text(encoding="utf-8"))
    for info in infos:
        source = layout.promotion_source
        overlay = True
        if diagnostic:
            candidates = [
                name for name, config in recipes.get("source", {}).items()
                if config.get("class") == "diagnostic"
            ]
            if not candidates:
                raise PatchPromoteError("no declared diagnostic source for this engine")
            source = next(
                (name for name in candidates if any(
                    info.patch_id in recipes["patch-set"][set_name]["patches"]
                    for set_name in recipes["source"][name]["patch-sets"]
                )), candidates[0]
            )
            overlay = not any(
                info.patch_id in recipes["patch-set"][set_name]["patches"]
                for set_name in recipes["source"][source]["patch-sets"]
            )
        if diagnostic:
            # Confirm mechanics and repository lint BEFORE G5, rather than
            # trusting only the declarative evidence text.
            tests_root = root / "tools" / "tests" / "patch"
            mechanics_tests = tuple(path for path in (
                tests_root / f"test_{layout.name}_patch_packages.py",
                tests_root / f"test_{layout.name}_{info.patch_id.split('_', 1)[0]}.py",
                tests_root / f"test_{info.patch_id}.py",
            ) if path.is_file()) + tuple(package_test_files(root, layout.name, info.patch_id))
            if not mechanics_tests:
                raise PatchPromoteError(f"{info.patch_id}: diagnostic mechanics test is missing")
            _check_command(
                root, ["pytest", "-q", *(str(path) for path in mechanics_tests)],
                f"{info.patch_id} mechanics",
            )
            _check_command(
                root, [sys.executable, "-m", "bigcherry", "patch-lint"],
                f"{info.patch_id} repository lint",
            )
        report = root / "artifacts" / "patch-promote" / f"{info.patch_id}-rebase.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        _check_command(
            root,
            [
                sys.executable, "-m", "bigcherry", "--engine", layout.name, "patch-rebase-check",
                "--source", source, *(("--focal-overlay", info.patch_id) if overlay else ()), "--json", str(report),
            ],
            f"{info.patch_id} rebase check over production",
        )
        _check_command(
            root,
            [
                sys.executable,
                "-m",
                "bigcherry",
                "--engine",
                layout.name,
                "patch-gates",
                info.patch_id,
                "--intent",
                "promote",
                "--source",
                source,
                *(("--focal-overlay",) if overlay else ()),
                *(("--diagnostic",) if diagnostic else ()),
                "--no-legacy-grandfather",
                "--rebase-report",
                str(report),
            ],
            f"{info.patch_id} promotion gates",
        )


def _remove_from_experiments(text: str, experiments: dict, patch_id: str, recipes: Path) -> str:
    """An experiment holds only unpromoted patches: drop a promoted one, and the experiment when that empties it."""
    for name, data in experiments.items():
        if patch_id not in data.get("patches", ()):
            continue
        remaining = tuple(p for p in data["patches"] if p != patch_id)
        if remaining:
            text = _remove_section_patches(text, f"experiment.{name}", data["patches"], (patch_id,), recipes)
        else:
            text, count = re.subn(
                rf'(?m)^\[experiment\.{re.escape(name)}\]\npatches = \[[^\]]*\]\n\n?', "", text, count=1)
            if count != 1:
                raise PatchPromoteError(f"{recipes}: cannot remove the emptied experiment {name!r}")
    return text


def _update_diagnostic_recipes(root: Path, layout: engines.EngineLayout,
                               patch_ids: tuple[str, ...], *, source: str | None = None) -> Path:
    """Keep each patch set's exact required-state after diagnostic promotion.

    A set may still contain untested patches, so isolate promoted members in
    single-patch diagnostic sets and add them to the same diagnostic sources.
    """
    path = layout.recipes_path(root)
    text = path.read_text(encoding="utf-8")
    original = tomllib.loads(text)
    sets = original.get("patch-set", {})
    sources = original.get("source", {})
    for patch_id in patch_ids:
        containing = [name for name, data in sets.items() if patch_id in data["patches"]]
        owners = [
            name for name, data in sources.items()
            if any(set_name in data["patch-sets"] for set_name in containing)
        ]
        if not owners:
            # A patch that is only in an experiment joins the diagnostic source the caller names.
            if source is None:
                raise PatchPromoteError(
                    f"{patch_id}: not in a diagnostic source; name one with --diagnostic-source "
                    f"({', '.join(n for n, c in sources.items() if c.get('class') == 'diagnostic')})")
            if sources.get(source, {}).get("class") != "diagnostic":
                raise PatchPromoteError(f"{patch_id}: {source!r} is not a declared diagnostic source")
            owners = [source]
        text = _remove_from_experiments(text, original.get("experiment", {}), patch_id, layout.recipes)
        for owner in owners:
            if sources[owner].get("class") != "diagnostic":
                raise PatchPromoteError(f"{patch_id}: non-diagnostic source {owner!r} selects it")
        new_set = patch_id.split("_", 1)[0] + "-diagnostic"
        if new_set in sets:
            raise PatchPromoteError(f"{patch_id}: diagnostic patch set {new_set!r} already exists")
        for name in containing:
            text = _remove_section_patches(text, f"patch-set.{name}",
                sets[name]["patches"], (patch_id,), layout.recipes)
        section = (
            f"[patch-set.{new_set}]\n"
            f"patches = [{json.dumps(patch_id)}]\n"
            'required-state = "diagnostic"\n\n'
        )
        # Insert before the first source so patch sets stay grouped.
        first_source = re.search(r"(?m)^\[source\.", text)
        if first_source is None:
            raise PatchPromoteError(f"{layout.recipes}: no source definitions")
        text = text[:first_source.start()] + section + text[first_source.start():]
        for owner in owners:
            patch_sets = sources[owner]["patch-sets"]
            text = _replace_section_patches(
                text, f"source.{owner}", (*patch_sets, new_set),
                layout.recipes, field="patch-sets",
            )
            sources[owner]["patch-sets"] = (*patch_sets, new_set)
    rendered = tomllib.loads(text)
    for patch_id in patch_ids:
        new_set = patch_id.split("_", 1)[0] + "-diagnostic"
        if (
            rendered["patch-set"][new_set]["patches"] != [patch_id]
            or rendered["patch-set"][new_set]["required-state"] != "diagnostic"
        ):
            raise PatchPromoteError(f"{layout.recipes}: diagnostic set {new_set!r} was not preserved")
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def _snapshot(paths: Iterable[Path]) -> dict[Path, bytes | None]:
    return {path: path.read_bytes() if path.exists() else None for path in paths}


def _restore(snapshot: dict[Path, bytes | None]) -> None:
    for path, content in snapshot.items():
        if content is None:
            path.unlink(missing_ok=True)
        else:
            path.write_bytes(content)


def _discard_promotion_slice(root: Path, worktree: Path, branch: str) -> None:
    # This worktree/branch was created by patch-promote and has not been
    # pushed yet. Restore its HEAD, remove it without --force, then drop the
    # ephemeral local ref. The primary checkout is never switched.
    _git(worktree, "reset", "--hard", "HEAD", check=False)
    _git(root, "worktree", "remove", str(worktree), check=False)
    _git(root, "update-ref", "-d", f"refs/heads/{branch}", check=False)
    _git(root, "worktree", "prune", check=False)


def _branch_name(infos: tuple[PatchInfo, ...]) -> str:
    numeric = "-".join(info.patch_id.split("_", 1)[0] for info in infos)
    item = infos[0].plan_ids[0].lower() if len(infos) == 1 and infos[0].plan_ids else "pa45"
    return f"feat/{item}-promote-{numeric}"


def _title(infos: tuple[PatchInfo, ...]) -> tuple[str, str]:
    enhancement = any(info.kind == "enhancement" for info in infos)
    prefix = "feat" if enhancement else "fix"
    ids = ", ".join(info.patch_id for info in infos)
    return prefix, f"{prefix}(patch): promote {ids}"


def _ledger_payload(infos: tuple[PatchInfo, ...], changed: Iterable[str], title: str) -> dict:
    plan_ids = sorted({p for info in infos for p in info.plan_ids})
    return {
        "change_class": "feature" if title.startswith("feat") else "code-fix",
        "files": sorted(set(changed)),
        "summary": title,
        "plan_item_ids": plan_ids,
    }


def _release_version(root: Path, layout: engines.EngineLayout, bump: str) -> tuple[str, str, int]:
    """The pin, the next release version and its major, by the engine's own version source (build-tag or pinned-version)."""
    pinned = str(tomllib.loads(layout.recipes_path(root).read_text(encoding="utf-8"))["pinned"])
    config = release_notes.load_config(root, layout.name)
    try:
        build = release_notes.pin_version(root, config, pinned).major
    except release_notes.ReleaseNotesError as exc:
        raise PatchPromoteError(str(exc)) from exc
    remote = _git(root, "ls-remote", "--tags", "--refs", "origin", f"refs/tags/{config.tag_prefix}{build}.*", check=False)
    local = _git(root, "tag", "--list", f"{config.tag_prefix}{build}.*", check=False)
    names = {line.split("refs/tags/")[-1] for line in remote.splitlines() if "refs/tags/" in line}
    names.update(local.split())
    existing = [name[len(config.tag_prefix):] for name in names if name.startswith(config.tag_prefix)]
    version = pin_release.next_version(existing, build, bump)
    return pinned, version, build


def _finish_release_if_ready(root: Path, layout: engines.EngineLayout, bump: str) -> bool:
    pinned, version, build = _release_version(root, layout, bump)
    config = release_notes.load_config(root, layout.name)
    branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD")
    plan = pin_release.Plan(
        repo_root=root,
        engine=layout.name,
        package=layout.release_package(),
        upstream_name=config.upstream_name,
        llama_tag=pinned,
        build=build,
        release_tag=f"{config.tag_prefix}{version}",
        version=version,
        branch=branch,
    )
    # Radiance releases are bundled by CI after release-please publishes them (radiance-release-bundle.yml, on
    # release: published): the tag comes first, the verified runtime bundle is attached to it, and release-install
    # verifies that bundle against the tag. Promotion therefore does not wait for a lab-staged bundle.
    pr = pin_release._release_pr(plan)
    if pr is None:
        pin_release._open_release_pr(plan)
        pr = pin_release._release_pr(plan)
    if pr is None:
        print(
            f"release pending: promotion must merge first; release-please will propose {version}"
        )
        return False
    pin_release.phase_release(plan)
    print(f"released {plan.release_tag}")
    return True


def apply_promotion(worktree, layout, work_infos, evidence, *, default_on=False, diagnostic=False,
                    diagnostic_source=None):
    """Run the same promotion gates on a dedicated slice or a reviewed bump branch."""
    patch_ids = tuple(info.patch_id for info in work_infos)
    changed: list[Path] = []
    # The record is written and the gates run while the patch is still unpromoted: the gates evaluate it as a
    # candidate over production, with the evidence that authorises the state change already in the package.
    for info in work_infos:
        if default_on:
            changed.extend(_promote_default_on(info, evidence))
        changed.append(profile_evidence.write(info.root, _profile_evidence(worktree, layout, info, evidence, diagnostic=diagnostic)))
    if not diagnostic:
        _preflight(worktree, layout, work_infos, diagnostic=diagnostic)
    for info in work_infos:
        changed.extend(_set_state(info, target_state="diagnostic" if diagnostic else "validated"))
        changed.append(_write_promotion_record(info, evidence, diagnostic=diagnostic))
        if not diagnostic:
            changed.append(_write_release_evidence(worktree, info, evidence))
    changed.append(
        _update_diagnostic_recipes(worktree, layout, patch_ids, source=diagnostic_source)
        if diagnostic else _update_recipes(worktree, layout, patch_ids)
    )
    if diagnostic:
        # A diagnostic source admits only diagnostic patches, so the repository lint, the rebase check and the gates
        # judge the promoted state: run them after the change is applied.
        _preflight(worktree, layout, work_infos, diagnostic=True)
    changed.extend(_refresh_generated_docs(worktree, layout.name))
    _run_checks(worktree, layout, work_infos, diagnostic=diagnostic)
    return changed


def promote(
    root: Path,
    engine: str,
    patch_ids: tuple[str, ...],
    evidence_spec: str,
    *,
    default_on: bool = False,
    profile_only: bool = False,
    release: bool = False,
    diagnostic: bool = False,
    diagnostic_source: str | None = None,
) -> PromotionResult:
    root = root.resolve()
    layout = _layout(root, engine)
    if not patch_ids:
        raise PatchPromoteError("at least one patch id is required")
    _, evidence = _read_evidence(evidence_spec)
    if diagnostic and (default_on or release or profile_only):
        raise PatchPromoteError(
            "--diagnostic cannot be combined with --default-on, --release or --profile-only"
        )
    if not diagnostic and not profile_only and len(_named_models(evidence)) < 2:
        raise PatchPromoteError(
            "promotion requires evidence with at least two distinct "
            "'Model:' or 'Model-ID:' lines; use --profile-only only for "
            "an explicitly profile-scoped promotion"
        )
    infos = tuple(_load_patch(root, layout, patch_id) for patch_id in patch_ids)
    if diagnostic and any(info.state not in {"untested", "evaluated"} for info in infos):
        raise PatchPromoteError("--diagnostic accepts only untested or evaluated patches")
    if not diagnostic and all(info.state == "validated" for info in infos):
        if not release:
            raise PatchPromoteError("all requested patches are already validated")
        bump = "minor" if any(i.kind == "enhancement" for i in infos) else "patch"
        _finish_release_if_ready(root, layout, bump)
        return PromotionResult("", _title(infos)[1], "", (), release_pending=True)
    if not diagnostic and any(info.state == "validated" for info in infos):
        raise PatchPromoteError("cannot batch already-validated and unvalidated patches")

    if _git(root, "status", "--porcelain"):
        raise PatchPromoteError("working tree must be clean")
    _git(root, "fetch", "-q", "origin", "main")
    current = _git(root, "rev-parse", "--abbrev-ref", "HEAD")
    if current != "main":
        raise PatchPromoteError(f"run patch-promote from main, not {current!r}")
    if _git(root, "rev-parse", "HEAD") != _git(root, "rev-parse", "origin/main"):
        raise PatchPromoteError("local main must exactly match origin/main")

    for info in infos:  # fail on an incomplete evidence file before anything is created
        _profile_evidence(root, layout, info, evidence, diagnostic=diagnostic)
    branch = _branch_name(infos)
    from ..cli.slice import start_slice

    try:
        worktree = start_slice(branch, why=f"patch promotion: {', '.join(patch_ids)}", primary_root=root)
    except RuntimeError as exc:
        raise PatchPromoteError(str(exc)) from exc

    work_infos = tuple(_load_patch(worktree, layout, patch_id) for patch_id in patch_ids)
    try:
        changed = apply_promotion(worktree, layout, work_infos, evidence, default_on=default_on,
                                  diagnostic=diagnostic, diagnostic_source=diagnostic_source)
    except Exception:
        _discard_promotion_slice(root, worktree, branch)
        raise

    prefix, title = _title(work_infos)
    if diagnostic:
        prefix, title = "fix", f"fix(patch): classify {', '.join(patch_ids)} as diagnostic"
    relative = tuple(
        sorted({str(path.resolve().relative_to(worktree)).replace("\\", "/") for path in changed})
    )
    _git(worktree, "add", "--", *relative)
    _git(worktree, "commit", "-m", title)
    _git(worktree, "push", "-u", "origin", branch)
    pr_body = (
        "## What this slice does\n\n"
        f"Promotes {', '.join(patch_ids)} into {layout.name}'s `[patch-set.{layout.promotion_patch_set}]` "
        "using the supplied qualification evidence, recorded in both the patch README "
        "and releases/evidence/.\n\n"
        "## Verified\n\n"
        "- promotion gates with qualifying evidence\n"
        "- patch-local tests where present\n"
        "- catalog/governance/recipe tests\n"
        "- patch-lint and production patch-rebase-check\n\n"
        "## Could not verify\n\n"
        "- hardware measurements were not rerun; the supplied evidence is recorded verbatim in the patch README.\n"
    )
    if diagnostic:
        pr_body = (
            "## What this slice does\n\n"
            f"Classifies {', '.join(patch_ids)} as diagnostic (not validated). "
            "Records mechanics and emitted activation marker evidence, and "
            "restricts the packages to diagnostic-class sources and experiments. "
            "No production patch set or performance claim changes.\n\n"
            "## Verified\n\n"
            "- offline patch mechanics tests and patch-lint\n"
            "- diagnostic G0-G5 qualification\n"
            "- catalog, governance and recipe checks\n\n"
            "## Not verified\n\n"
            "- no GPU or performance/identity campaigns were run\n"
        )
    made = _run(
        worktree,
        "gh",
        "pr",
        "create",
        "--base",
        "main",
        "--head",
        branch,
        "--title",
        title,
        "--body",
        pr_body,
        check=False,
    )
    if made.returncode != 0:
        raise PatchPromoteError(
            "promotion committed and pushed, but PR creation failed: "
            + (made.stderr or made.stdout).strip()[-800:]
        )
    pr_url = made.stdout.strip()
    payload = _ledger_payload(work_infos, relative, title)
    print("record_change_event " + json.dumps(payload, sort_keys=True))

    pending = False
    if release:
        bump = "minor" if prefix == "feat" else "patch"
        pending = not _finish_release_if_ready(root, layout, bump)

    return PromotionResult(branch, title, pr_url, relative, pending)


def cmd_patch_promote(args) -> int:
    from ..core import paths as core_paths

    try:
        result = promote(
            core_paths.REPO_ROOT,
            args.engine,
            tuple(args.patch_ids),
            args.evidence,
            default_on=args.default_on,
            profile_only=args.profile_only,
            release=args.release,
            diagnostic=args.diagnostic,
            diagnostic_source=args.diagnostic_source,
        )
    except PatchPromoteError as exc:
        print(f"patch-promote: {exc}", file=sys.stderr)
        return 1
    if result.pr_url:
        print(f"patch-promote: {result.pr_url}")
    return 0
