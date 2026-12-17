"""pin-triage's repair pass: a proposed and checked repair for each anchor a pin move breaks.

The core is engine-independent. An anchor is a span of text at the current pin that our edit replaces with ``ours``.
The upstream diff between the two pins locates that span at the target (line by line, and character by character
inside a line); our edit is carried onto the target text only when upstream's changes and ours touch different parts
of the anchor. When both touch the same part, or the boundary of the anchor cannot be placed, the anchor is manual:
how the two edits combine is a decision, never a guess. An anchor that now occurs more often than it must is widened
with the target's neighbouring lines, kept as they are, until it is unique again.

Two adapters drive the core with the real application machinery, in application order, so a later anchor sees the
output of every earlier (repaired) one: the shared rewrite script's textual rules and native blocks, checked with its
own in-memory ``rewrite``, and the managed patch sequence, checked with the patcher's ``apply_patch``/``apply_all``.
Each candidate is checked on its own, then the complete modified rule set or patch sequence is checked once more; a
candidate that fails either check is manual.

A verified repair is mechanically applicable at the target. It is not shown to mean what the old edit meant.
"""

from __future__ import annotations

import bisect
import dataclasses
import difflib
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from ..core import csource
from ..patch import apply as patcher

NOTE = "verified means mechanically applicable at the target, not semantically equal to the old edit"

VERIFIED = "verified"
MANUAL = "manual"


# ---------------------------------------------------------------------------------------------------- core


@dataclass
class Proposal:
    status: str                         # "candidate" or MANUAL
    reason: str
    new_find: str = ""
    new_replace: str = ""
    candidates: list[dict[str, Any]] = field(default_factory=list)
    hunk: str = ""


def _lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def _offsets(lines: list[str]) -> list[int]:
    out = [0]
    for line in lines:
        out.append(out[-1] + len(line))
    return out


def _opcodes(old: Sequence, new: Sequence) -> list[tuple[str, int, int, int, int]]:
    return difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes()


def _project_range(ops, a0: int, a1: int) -> tuple[int, int] | str:
    """Map the old element range [a0, a1) onto the new sequence, or say why it cannot be mapped."""
    b0 = b1 = None
    held = False
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            if i1 <= a0 < i2:
                b0 = j1 + a0 - i1
            if i1 < a1 <= i2:
                b1 = j1 + a1 - i1
            held = held or (i1 < a1 and a0 < i2)
            continue
        if i1 == i2:                      # an insertion: inside the anchor it is upstream's edit; at a boundary, outside
            continue
        if i1 < a0 < i2 or i1 < a1 < i2:
            return "an upstream change straddles the anchor boundary"
        if a0 <= i1 and i2 <= a1:
            if i1 == a0:
                b0 = j1
            if i2 == a1:
                b1 = j2
    if not held:
        return "upstream rewrote all of the anchor: nothing of it is left to hold on to"
    if b0 is None or b1 is None or b1 < b0:
        return "the anchor boundary cannot be projected onto the target"
    return b0, b1


def _line_aligned(text: str, start: int, end: int) -> bool:
    return (start == 0 or text[start - 1] == "\n") and (end == len(text) or text[end - 1] == "\n")


def project(old: str, new: str, start: int, end: int) -> tuple[int, int] | str:
    """The span of ``new`` that corresponds to ``old[start:end]``: whole lines first, then characters inside them."""
    old_lines, new_lines = _lines(old), _lines(new)
    old_at, new_at = _offsets(old_lines), _offsets(new_lines)
    a0, a1 = _line_span(old_at, start, end)
    ops = _opcodes(old_lines, new_lines)
    if _line_aligned(old, start, end):
        mapped = _project_range(ops, a0, a1)
        if isinstance(mapped, str):
            return mapped
        return new_at[mapped[0]], new_at[mapped[1]]
    # The anchor starts or ends inside a line. Unchanged lines carry it over as they are; inside one changed line
    # it is placed character by character. Across several changed lines a character match is no projection.
    region = _region(ops, a0, a1)
    if region is None:
        return "the anchor boundary cannot be projected onto the target"
    r0, r1, s0, s1 = region
    if old_lines[r0:r1] == new_lines[s0:s1]:
        shift = new_at[s0] - old_at[r0]
        return start + shift, end + shift
    if r1 - r0 != 1 or s1 - s0 != 1:
        return "the anchor starts or ends inside lines upstream rewrote"
    old_part, new_part = old[old_at[r0]:old_at[r1]], new[new_at[s0]:new_at[s1]]
    inner = _project_range(_opcodes(old_part, new_part), start - old_at[r0], end - old_at[r0])
    if isinstance(inner, str):
        return inner
    return new_at[s0] + inner[0], new_at[s0] + inner[1]


def _line_span(old_at: list[int], start: int, end: int) -> tuple[int, int]:
    """The lines [a0, a1) the character span [start, end) touches."""
    return bisect.bisect_right(old_at, start) - 1, bisect.bisect_right(old_at, max(start, end - 1))


def _region(ops, a0: int, a1: int) -> tuple[int, int, int, int] | None:
    """The old lines [r0, r1) and new lines [s0, s1) of every change at or inside lines [a0, a1), with the unchanged
    lines of the anchor between them."""
    r0, r1, s0, s1 = a0, a1, None, None
    for tag, i1, i2, j1, j2 in ops:
        if i1 > a1 or i2 < a0:
            continue
        if tag == "equal":
            lo, hi = max(i1, a0), min(i2, a1)
            if lo >= hi:
                continue
            j1, j2, i1, i2 = j1 + lo - i1, j1 + hi - i1, lo, hi
        r0, r1 = min(r0, i1), max(r1, i2)
        s0 = j1 if s0 is None else min(s0, j1)
        s1 = j2 if s1 is None else max(s1, j2)
    return None if s0 is None else (r0, r1, s0, s1)


def _touch(a: tuple[int, int, list], b: tuple[int, int, list]) -> bool:
    (a1, a2, _), (b1, b2, _) = a, b
    if a1 == a2 or b1 == b2:            # an insertion conflicts with a change at or around its point
        return max(a1, b1) <= min(a2, b2)
    return max(a1, b1) < min(a2, b2)


def merge(base: Sequence, ours: Sequence, theirs: Sequence) -> list | None:
    """Three-way merge: both sides' changes to ``base``, or None when they touch the same part."""
    def changes(other: Sequence) -> list[tuple[int, int, list]]:
        return [(i1, i2, list(other[j1:j2])) for tag, i1, i2, j1, j2 in _opcodes(base, other) if tag != "equal"]

    mine, upstream = changes(ours), changes(theirs)
    if any(_touch(a, b) for a in mine for b in upstream):
        return None
    out: list = []
    position = 0
    for i1, i2, replacement in sorted(mine + upstream, key=lambda change: (change[0], change[1])):
        out.extend(base[position:i1])
        out.extend(replacement)
        position = i2
    out.extend(base[position:])
    return out


def nearest(new: str, old_find: str) -> list[dict[str, Any]]:
    """For each line of the old anchor the target no longer has, the target line most like it."""
    new_lines = new.splitlines()
    present = {line.strip() for line in new_lines}
    out = []
    for wanted in dict.fromkeys(line.strip() for line in old_find.splitlines()):
        if not wanted or wanted in present:
            continue
        folded = wanted.casefold()
        scored = [(difflib.SequenceMatcher(None, folded, line.strip().casefold()).ratio(), number)
                  for number, line in enumerate(new_lines, 1)]
        if scored:
            score, number = max(scored, key=lambda item: (item[0], -item[1]))
            out.append({"for": wanted, "line": number, "text": new_lines[number - 1].strip(), "score": round(score, 3)})
    return out


def occurrences(new: str, find: str) -> list[dict[str, Any]]:
    out, at = [], new.find(find)
    while at >= 0 and find:
        out.append({"line": new.count("\n", 0, at) + 1, "text": find.splitlines()[0].strip() if find.strip() else ""})
        at = new.find(find, at + len(find))
    return out


def hunk(old: str, new: str, start: int, end: int) -> str:
    """The upstream diff around the anchor: every change that touches its lines, as a unified hunk."""
    old_lines, new_lines = _lines(old), _lines(new)
    a0, a1 = _line_span(_offsets(old_lines), start, end)
    region = _region(_opcodes(old_lines, new_lines), a0, a1)
    if region is None:
        return ""
    r0, r1, s0, s1 = region
    before, after = old_lines[r0:r1], new_lines[s0:s1]
    return "".join(difflib.unified_diff(before, after, "current", "target", n=max(len(before), len(after)), lineterm="\n"))


def _manual(reason: str, old: str, new: str, start: int, end: int, candidates: list | None = None) -> Proposal:
    find = old[start:end]
    return Proposal(MANUAL, reason, candidates=candidates if candidates is not None else nearest(new, find),
                    hunk=hunk(old, new, start, end))


def propose(old: str, new: str, start: int, end: int, ours: str, want: int | None, *,
            widen_before: bool = True, widen_after: bool = True) -> Proposal:
    """Carry the edit ``old[start:end] -> ours`` onto ``new``.

    ``want`` is how often the repaired find must occur in ``new`` (None: at least once). ``widen_*`` say on which
    side unchanged context may be added to make the find unique (an insertion point must not move)."""
    old_find = old[start:end]
    mapped = project(old, new, start, end)
    if isinstance(mapped, str):
        return _manual(mapped, old, new, start, end)
    b0, b1 = mapped
    new_find = new[b0:b1]
    split = _lines if _line_aligned(old, start, end) else list
    merged = merge(split(old_find), split(ours), split(new_find))
    if merged is None:
        return _manual("upstream changed the part of the anchor our edit changes: combine them by hand", old, new, start, end)
    new_replace = "".join(merged)
    found = new.count(new_find)
    if want is None:
        if not found:
            return _manual("the projected anchor does not occur in the target", old, new, start, end)
    elif found != want:
        if want != 1 or not _line_aligned(new, b0, b1):
            return _manual(f"the projected anchor occurs {found} time(s), expected {want}", old, new, start, end,
                           occurrences(new, new_find))
        widened = _widen(new, b0, b1, before=widen_before, after=widen_after)
        if widened is None:
            return _manual(f"the projected anchor occurs {found} time(s) and no unchanged context makes it unique",
                           old, new, start, end, occurrences(new, new_find))
        c0, c1 = widened
        new_replace = new[c0:b0] + new_replace + new[b1:c1]
        new_find = new[c0:c1]
        reason = (f"anchor occurred {found} time(s); widened with {new.count(chr(10), c0, b0)} line(s) before and "
                  f"{new.count(chr(10), b1, c1)} after")
        return Proposal("candidate", reason, new_find, new_replace)
    reason = "anchor unchanged upstream" if new_find == old_find else "upstream edited the anchor; our edit carried over"
    return Proposal("candidate", reason, new_find, new_replace)


def _widen(text: str, start: int, end: int, *, before: bool, after: bool) -> tuple[int, int] | None:
    """Add whole neighbouring lines, alternately before and after, until ``text[start:end]`` occurs once."""
    lines = _lines(text)
    at = _offsets(lines)
    lo, hi = at.index(start), at.index(end)
    while text.count(text[at[lo]:at[hi]]) != 1:
        grew = False
        if before and lo > 0:
            lo, grew = lo - 1, True
            if text.count(text[at[lo]:at[hi]]) == 1:
                break
        if after and hi < len(lines):
            hi, grew = hi + 1, True
        if not grew:
            return None
    return at[lo], at[hi]


def entry(kind: str, anchor: str, source: str, old_find: str, old_replace: str, proposal: Proposal | None = None,
          *, reason: str = "") -> dict[str, Any]:
    proposal = proposal or Proposal(MANUAL, reason)
    return {
        "kind": kind, "anchor": anchor, "source": source,
        "old_find": old_find, "old_replace": old_replace,
        "new_find": proposal.new_find if proposal.status != MANUAL else "",
        "new_replace": proposal.new_replace if proposal.status != MANUAL else "",
        "reason": reason or proposal.reason, "candidates": proposal.candidates, "hunk": proposal.hunk,
    }


def _downgrade(item: dict[str, Any], reason: str) -> dict[str, Any]:
    """A candidate a real check rejected: manual, with the rejected text kept as the first candidate."""
    rejected = {"rejected": True, "new_find": item["new_find"], "new_replace": item["new_replace"]}
    return {**item, "new_find": "", "new_replace": "", "candidates": [rejected, *item["candidates"]],
            "reason": f"{reason} (rejected candidate: {item['reason']})"}


# ------------------------------------------------------------------------------------------- rewrite adapter


@dataclass
class _Pending:
    entry: dict[str, Any]
    key: str                  # the rewrite failure key: "native/<file>.rw" or the rules file name
    match: str                # the start of the failure text that names this anchor
    line: int                 # where the edit starts in its file: edits are written bottom-up
    write: Callable[[Path], None]


def _rule_line(find: str, replace: str) -> str | None:
    if "\n" in find or "\n" in replace or " ==> " in find or not find.strip() or find.lstrip().startswith("#"):
        return None
    return f"{find} ==> {replace}"


def _replace_lines(path: Path, first: int, last: int, body: str) -> None:
    """Lines first..last (1-based, inclusive; last = first - 1 inserts nothing removed) become ``body``."""
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    lines[first - 1:last] = _lines(body)
    path.write_text("".join(lines), encoding="utf-8", newline="")


def rewrite_repairs(rw, name: str, rules_file: Path, native_dir: Path | None, old_source: Path, new_source: Path,
                    scratch: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Repairs for one rewriting component: its textual rules, then each source's native blocks, in the rewrite's order.

    ``rw`` is the shared rewrite script as a module. ``old_source``/``new_source`` are the rewritten source directory
    at the current pin and the target. Returns (verified, manual)."""
    rules = rw.rule_entries(rules_file)
    native = {p.name[:-3]: (p, rw.block_entries(p)) for p in sorted(native_dir.glob("*.rw"))} if native_dir and native_dir.is_dir() else {}
    old_texts = {p.name: p.read_text(encoding="utf-8") for p in rw.sources(old_source)}
    new_texts = {p.name: p.read_text(encoding="utf-8") for p in rw.sources(new_source)}
    manual: list[dict[str, Any]] = []
    pending: list[_Pending] = []

    # Textual rules: every source, in order; a rule fails only when it matches nowhere.
    for rule in rules:
        anchor = f"{name}/{rules_file.name}:{rule.line}"
        if sum(text.count(rule.find) for text in new_texts.values()):
            _apply_rule(old_texts, rule.find, rule.replace)
            _apply_rule(new_texts, rule.find, rule.replace)
            continue
        proposals: dict[tuple[str, str], list[str]] = {}
        refused: list[tuple[str, Proposal]] = []
        for file, text in old_texts.items():
            at = text.find(rule.find)
            while at >= 0:
                if file not in new_texts:
                    refused.append((file, Proposal(MANUAL, f"upstream removed {file}")))
                else:
                    proposal = propose(text, new_texts[file], at, at + len(rule.find), rule.replace, None)
                    if proposal.status == MANUAL:
                        refused.append((file, proposal))
                    else:
                        proposals.setdefault((proposal.new_find, proposal.new_replace), []).append(file)
                at = text.find(rule.find, at + len(rule.find))
        source = ", ".join(sorted({f for files in proposals.values() for f in files} | {f for f, _ in refused}))
        if not proposals and not refused:
            manual.append(entry("rule", anchor, source, rule.find, rule.replace, reason="the rule matches nothing at the current pin either"))
            continue
        if refused or len(proposals) != 1:
            first = refused[0][1] if refused else Proposal(MANUAL, "")
            reason = first.reason if refused else "the rule's occurrences project to different target texts"
            candidates = [{"new_find": f, "new_replace": r, "files": files} for (f, r), files in proposals.items()] or first.candidates
            manual.append(entry("rule", anchor, source, rule.find, rule.replace,
                                Proposal(MANUAL, reason, candidates=candidates, hunk=first.hunk)))
            continue
        (new_find, new_replace), files = next(iter(proposals.items()))
        line = _rule_line(new_find, new_replace)
        if line is None:
            manual.append(entry("rule", anchor, source, rule.find, rule.replace,
                                reason="the projected rule cannot be written as one rewrites.txt line"))
            continue
        item = entry("rule", anchor, source, rule.find, rule.replace,
                     Proposal("candidate", f"upstream edited the rule's text in {', '.join(files)}; rule carried over", new_find, new_replace))
        pending.append(_Pending(item, rules_file.name, f"rule matched nothing: {new_find!r}", rule.line,
                                lambda root, number=rule.line, text=line: _replace_lines(root / rules_file.name, number, number, text + "\n")))
        _apply_rule(old_texts, rule.find, rule.replace)
        _apply_rule(new_texts, new_find, new_replace)

    # Native blocks: per source, in block order. A manual block is skipped on both sides, as the rewriter skips a
    # failing block, so a later block that needed its output is found manual too.
    for file, (path, blocks) in native.items():
        key = f"native/{path.name}"
        if file not in old_texts and file not in new_texts:
            continue                     # a source a patch creates: checked on the patched tree, not here
        old_cur, new_cur = old_texts.get(file), new_texts.get(file)
        for index, block in enumerate(blocks, 1):
            anchor = f"{name}/native/{path.name} block {index}"
            source = f"{new_source.name}/{file}"
            if new_cur is None:
                manual.append(entry("native-block", anchor, source, block.find, block.replace, reason=f"upstream has no source {file}"))
                continue
            found = new_cur.count(block.find)
            if found == block.count or (block.optional and found == 0):
                if found:
                    new_cur = new_cur.replace(block.find, block.replace)
                if old_cur is not None and old_cur.count(block.find) == block.count:
                    old_cur = old_cur.replace(block.find, block.replace)
                continue
            if old_cur is None or old_cur.count(block.find) != block.count:
                manual.append(entry("native-block", anchor, source, block.find, block.replace,
                                    Proposal(MANUAL, "the block does not apply at the current pin in this order either",
                                             candidates=occurrences(new_cur, block.find))))
                continue
            if block.count != 1 or block.optional:
                manual.append(entry("native-block", anchor, source, block.find, block.replace,
                                    Proposal(MANUAL, f"only a single-occurrence, non-optional block is repaired (found {found}, expected {block.count})",
                                             candidates=occurrences(new_cur, block.find))))
                continue
            start = old_cur.index(block.find)
            proposal = propose(old_cur, new_cur, start, start + len(block.find), block.replace, block.count)
            if proposal.status == MANUAL:
                manual.append(entry("native-block", anchor, source, block.find, block.replace, proposal))
                continue
            item = entry("native-block", anchor, source, block.find, block.replace, proposal)

            def write(root: Path, rel=path.name, block=block, find=proposal.new_find, replace=proposal.new_replace) -> None:
                # Replace first: it lies below the find, so the find's line numbers stay valid.
                _replace_lines(root / "native" / rel, block.replace_line + 1, block.end - 1, replace)
                _replace_lines(root / "native" / rel, block.header + 1, block.replace_line - 1, find)

            pending.append(_Pending(item, key, f"block {index} ", block.header, write))
            old_cur = old_cur.replace(block.find, block.replace)
            new_cur = new_cur.replace(proposal.new_find, proposal.new_replace)

    return _verify_rewrites(rw, rules_file, native_dir, new_source, scratch, pending, manual)


def _apply_rule(texts: dict[str, str], find: str, replace: str) -> None:
    for file, text in texts.items():
        texts[file] = text.replace(find, replace)


def _verify_rewrites(rw, rules_file: Path, native_dir: Path | None, new_source: Path, scratch: Path,
                     pending: list[_Pending], manual: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Each candidate with the real rewrite, on top of the ones already accepted; then all of them together."""
    def check(accepted: list[_Pending]) -> dict[str, list[str]] | str:
        root = scratch / "rewrite-check"
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True)
        shutil.copyfile(rules_file, root / rules_file.name)
        if native_dir and native_dir.is_dir():
            shutil.copytree(native_dir, root / "native")
        for item in sorted(accepted, key=lambda p: (p.key, -p.line)):
            item.write(root)
        try:
            _, failures, _ = rw.rewrite(new_source, root / rules_file.name, root / "native" if (root / "native").is_dir() else None)
        except SystemExit as exc:       # the rewriter refuses a file it cannot parse
            return f"the rewrite refused the repaired rules: {exc}"
        return failures

    if not pending:
        return [], manual
    baseline = check([])
    if isinstance(baseline, str):
        raise RuntimeError(baseline)
    accepted: list[_Pending] = []
    for item in pending:
        failures = check(accepted + [item])
        if isinstance(failures, str):
            manual.append(_downgrade(item.entry, failures))
        elif any(problem.startswith(item.match) for problem in failures.get(item.key, [])):
            manual.append(_downgrade(item.entry, "the rewrite check still fails this anchor"))
        else:
            accepted.append(item)
    if accepted:
        # The complete modified rule set: a failure the unrepaired target did not have, or one that names an accepted
        # anchor, fails every repair in that file.
        failures = check(accepted)
        if isinstance(failures, str):
            bad = {item.key for item in accepted}
        else:
            bad = {key for key, problems in failures.items() for problem in problems
                   if problem not in baseline.get(key, []) or any(problem.startswith(i.match) for i in accepted if i.key == key)}
        for item in [i for i in accepted if i.key in bad]:
            manual.append(_downgrade(item.entry, "the complete rewrite check failed for this file"))
        accepted = [i for i in accepted if i.key not in bad]
    return [item.entry for item in accepted], manual


# ------------------------------------------------------------------------------------------- patch adapter


def literal(pattern: str) -> str | None:
    """The text an anchor regex matches when it is a plain escaped literal, else None."""
    out: list[str] = []
    escapes = {"n": "\n", "t": "\t"}
    index = 0
    while index < len(pattern):
        char = pattern[index]
        if char == "\\":
            if index + 1 >= len(pattern):
                return None
            following = pattern[index + 1]
            if following.isalnum():
                if following not in escapes:
                    return None
                out.append(escapes[following])
            else:
                out.append(following)
            index += 2
            continue
        if char in ".^$*+?{}[]|()":
            return None
        out.append(char)
        index += 1
    text = "".join(out)
    return text if re.fullmatch(pattern, text) else None


def _text_before(fp: patcher.FilePatch, edits: Sequence[patcher.Edit], root: Path, texts: dict[str, str]) -> str:
    """The file's text once ``edits`` have been applied in order, by the patcher itself."""
    view = dict(texts)
    patcher.apply_patch(dataclasses.replace(fp, edits=tuple(edits)), root, dry_run=True, texts=view)
    if fp.path in view:
        return view[fp.path]
    target = patcher.resolve_contained_target(root, fp.path)
    return target.read_text(encoding="utf-8") if target.is_file() else ""


def _status(result: patcher.PatchResult, edit_id: str) -> tuple[str, str]:
    for item in result.results:
        if item.edit_id == edit_id:
            return item.status, item.detail
    return "failed", "no result"


def patch_repairs(sequence: Sequence[tuple[str, patcher.FilePatch]], old_root: Path, new_root: Path,
                  ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Repairs for the failing edits of a managed patch sequence, in its application order. Returns (verified, manual).

    A regex anchor is not rewritten: only an anchor that is an escaped literal gets a candidate, whose find is the
    escaped target text. Every other failing edit is manual, with the upstream hunk at its old match."""
    old_texts: dict[str, str] = {}
    new_texts: dict[str, str] = {}
    verified: list[tuple[str, str, dict[str, Any]]] = []      # (path, edit id, entry)
    manual: list[dict[str, Any]] = []
    manual_ids: set[tuple[str, str, str]] = set()
    modified: list[patcher.FilePatch] = []
    for patch_id, fp in sequence:
        edits = list(fp.edits)
        result = patcher.apply_patch(fp, new_root, dry_run=True, texts=dict(new_texts))
        skipped: set[int] = set()
        if not result.ok:
            whole = next((r for r in result.results if r.edit_id == "<file>"), None)
            if whole is not None:
                manual.append(entry("patch-edit", f"{patch_id} {fp.path}", fp.path, "", "", reason=whole.detail))
                manual_ids.update((patch_id, fp.path, e.id) for e in edits)
                skipped = set(range(len(edits)))
            else:
                for index, edit in enumerate(edits):
                    status, detail = _status(patcher.apply_patch(dataclasses.replace(fp, edits=tuple(edits[:index + 1])),
                                                                 new_root, dry_run=True, texts=dict(new_texts)), edit.id)
                    if status != "failed":
                        continue
                    kept_old = [e for i, e in enumerate(edits[:index]) if i not in skipped]
                    repaired, item = _repair_edit(patch_id, fp, edits, index, detail, kept_old, old_root, new_root, old_texts, new_texts)
                    if repaired is None:
                        manual.append(item)
                        manual_ids.add((patch_id, fp.path, edit.id))
                        skipped.add(index)
                    else:
                        edits[index] = repaired
                        verified.append((fp.path, f"{patch_id}:{edit.id}", item))
        new_fp = dataclasses.replace(fp, edits=tuple(edits))
        modified.append(new_fp)
        patcher.apply_patch(new_fp, new_root, dry_run=True, texts=new_texts)
        patcher.apply_patch(dataclasses.replace(fp, edits=tuple(e for i, e in enumerate(fp.edits) if i not in skipped)),
                            old_root, dry_run=True, texts=old_texts)

    if verified:
        # The complete modified sequence, through the patcher's own all-or-nothing trial.
        results = patcher.apply_all(modified, new_root, dry_run=True)
        failed_paths = set()
        for (patch_id, _), fp, res in zip(sequence, modified, results):
            for item in res.failed:
                if (patch_id, fp.path, item.edit_id) not in manual_ids:
                    failed_paths.add(fp.path)
        kept = []
        for path, _, item in verified:
            if path in failed_paths:
                manual.append(_downgrade(item, "the complete patch sequence does not apply"))
            else:
                kept.append(item)
        return kept, manual
    return [], manual


def _repair_edit(patch_id: str, fp: patcher.FilePatch, edits: list[patcher.Edit], index: int, detail: str,
                 kept_old: list[patcher.Edit], old_root: Path, new_root: Path,
                 old_texts: dict[str, str], new_texts: dict[str, str]) -> tuple[patcher.Edit | None, dict[str, Any]]:
    edit = edits[index]
    anchor = f"{patch_id} {fp.path} {edit.id}"
    old_text = _text_before(fp, kept_old, old_root, old_texts)
    new_text = _text_before(fp, edits[:index], new_root, new_texts)
    dialect = fp.dialect()
    old_stripped, new_stripped = csource.strip_noise(old_text, dialect), csource.strip_noise(new_text, dialect)

    def manual(reason: str, proposal: Proposal | None = None) -> tuple[None, dict[str, Any]]:
        return None, entry("patch-edit", anchor, fp.path, edit.anchor, edit.text, proposal, reason=reason if proposal is None else "")

    status, _ = _status(patcher.apply_patch(dataclasses.replace(fp, edits=(edit,)), old_root, dry_run=True,
                                            texts={fp.path: old_text}), edit.id)
    if status == "failed":
        return manual(f"fails at the target ({detail}); at the current pin it applies only after an earlier edit "
                      f"that is manual here: repair that one first")
    if status != "applied":
        return manual(f"fails at the target ({detail}) and was {status} at the current pin")
    if edit.mode == "replace_all" or edit.expect_matches != 1 or edit.occurrence:
        return manual(f"fails at the target ({detail}); a multi-match edit is repaired by hand")
    try:
        match = patcher._find_anchor(old_stripped, edit)
    except patcher.PatchError as exc:
        return manual(f"its anchor cannot be placed at the current pin: {exc}")
    start, end = match.span()
    found = literal(edit.anchor)
    if found is None:
        return manual("", _manual(f"fails at the target ({detail}); a regex anchor is repaired by hand",
                                  old_stripped, new_stripped, start, end))
    if edit.mode == "insert_after":
        ours, before, after = found + edit.text, True, False
    elif edit.mode == "insert_before":
        ours, before, after = edit.text + found, False, True
    else:
        if old_text[start:end] != found:
            return manual("", _manual("the replaced span holds comments or literals: repaired by hand",
                                      old_stripped, new_stripped, start, end))
        ours, before, after = edit.text, True, True
    proposal = propose(old_stripped, new_stripped, start, end, ours, 1, widen_before=before, widen_after=after)
    if proposal.status == MANUAL:
        return manual("", proposal)
    new_find = proposal.new_find
    if edit.mode == "insert_after":
        text = edit.text if proposal.new_replace == new_find + edit.text else None
    elif edit.mode == "insert_before":
        text = edit.text if proposal.new_replace == edit.text + new_find else None
    else:
        span = new_stripped.find(new_find)
        text = proposal.new_replace if new_text[span:span + len(new_find)] == new_find else None
    if text is None:
        return manual("", Proposal(MANUAL, "upstream changed the anchor where our edit attaches: combine them by hand",
                                   candidates=nearest(new_stripped, found), hunk=hunk(old_stripped, new_stripped, start, end)))
    # A guard that is the escaped old text follows the text; any other guard is the author's and stays.
    guard = re.escape(text) if edit.guard is not None and edit.guard == re.escape(edit.text) else edit.guard
    repaired = dataclasses.replace(edit, anchor=re.escape(new_find), text=text, guard=guard)
    trial = list(edits)
    trial[index] = repaired
    status, why = _status(patcher.apply_patch(dataclasses.replace(fp, edits=tuple(trial[:index + 1])), new_root,
                                              dry_run=True, texts=dict(new_texts)), edit.id)
    item = entry("patch-edit", anchor, fp.path, edit.anchor, edit.text,
                 Proposal("candidate", proposal.reason, repaired.anchor, repaired.text))
    if status != "applied":
        return None, _downgrade(item, f"the patcher rejected the candidate: {why}")
    # Idempotent, as every managed edit must be: applied again to its own output, its guard holds.
    patched = _text_before(fp, trial[:index + 1], new_root, new_texts)
    again, _ = _status(patcher.apply_patch(dataclasses.replace(fp, edits=(repaired,)), new_root, dry_run=True,
                                           texts={fp.path: patched}), edit.id)
    if again != "already-applied":
        return None, _downgrade(item, f"the candidate is not idempotent: applied again it is {again}")
    return repaired, item
