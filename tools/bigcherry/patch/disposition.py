"""HI152: patch coverage/disposition schema + gate.

`patch-rebase-check --source <name>` only ever checks that source's
selected subset -- a patch outside that subset can go permanently unchecked
by the pin-bump procedure, with nothing recording that fact (HI149).

A `Disposition` is a recorded "known broken" decision for one patch outside
the build recipe. It is not a patch lifecycle state, and it stays until
someone changes it.

Storage: JSON files under engines/llamacpp/dispositions/ (NOT releases/*.json,
whose loader accepts only release records).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

CLEAN_STATUSES = ("CLEAN", "CLEAN_NOOP", "NOT_APPLICABLE_BY_DESIGN")


class DispositionError(RuntimeError):
    pass


@dataclass(frozen=True)
class Disposition:
    patch_id: str
    disposition: str  # currently only "known_broken"
    failure_status: str
    reason: str
    owner: str
    tracking_item: str


def _path(dispositions_dir: Path, patch_id: str) -> Path:
    safe = patch_id.replace("/", "_")
    return dispositions_dir / f"{safe}.json"


def load_disposition(dispositions_dir: Path, patch_id: str) -> Disposition | None:
    path = _path(dispositions_dir, patch_id)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return Disposition(**data)


def save_disposition(dispositions_dir: Path, record: Disposition) -> Path:
    if record.disposition != "known_broken":
        raise DispositionError(
            f"unsupported disposition kind {record.disposition!r} (only "
            "'known_broken' exists today)"
        )
    dispositions_dir.mkdir(parents=True, exist_ok=True)
    path = _path(dispositions_dir, record.patch_id)
    path.write_text(json.dumps(asdict(record), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def clear_disposition(dispositions_dir: Path, patch_id: str) -> bool:
    path = _path(dispositions_dir, patch_id)
    if not path.is_file():
        return False
    path.unlink()
    return True


def list_dispositions(dispositions_dir: Path) -> dict[str, Disposition]:
    if not dispositions_dir.is_dir():
        return {}
    out: dict[str, Disposition] = {}
    for path in sorted(dispositions_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            record = Disposition(**data)
        except (OSError, json.JSONDecodeError, TypeError):
            continue
        out[record.patch_id] = record
    return out


@dataclass(frozen=True)
class CoverageResult:
    discovered_patch_ids: tuple[str, ...]
    checked_patch_ids: tuple[str, ...]
    excluded: tuple[dict[str, str], ...]
    uncovered_patch_ids: tuple[str, ...]
    complete: bool

    def as_dict(self) -> dict:
        return {
            "discovered_patch_ids": list(self.discovered_patch_ids),
            "checked_patch_ids": list(self.checked_patch_ids),
            "excluded": [dict(entry) for entry in self.excluded],
            "uncovered_patch_ids": list(self.uncovered_patch_ids),
            "complete": self.complete,
        }


def compute_coverage(
    *,
    catalog_states: dict[str, str],
    all_report: dict,
    recipe_patch_ids: frozenset[str],
    dispositions: dict[str, Disposition],
) -> CoverageResult:
    """`all_report` must come from `patch-rebase-check --all` (every
    non-rejected registry patch, individually statused). `catalog_states`
    is patch_id -> CatalogEntry.state for the WHOLE registry (including
    rejected), used only to compute `excluded`.

    Policy (HI150 round 2, converged with gpt):
    - a RECIPE-selected patch must be CLEAN/CLEAN_NOOP/NOT_APPLICABLE_BY_DESIGN;
      no disposition can excuse it, ever;
    - a NON-selected patch may be clean OR carry a known_broken disposition
      naming the status it now fails with;
    - a retired patch (state == 'rejected' or 'superseded') never appears in
      `all_report` at all -- it is reported as `excluded`, not uncovered;
    - anything else (bad status, no disposition) is uncovered ->
      `complete` is False.
    """
    checked_by_id = {entry["patch_id"]: entry for entry in all_report.get("patches", ())}
    checked_ids = tuple(sorted(checked_by_id))

    excluded = tuple(
        {"patch_id": patch_id, "reason": f"state={state}"}
        for patch_id, state in sorted(catalog_states.items())
        if state in ("rejected", "superseded")
    )
    excluded_ids = {entry["patch_id"] for entry in excluded}

    discovered_ids = tuple(sorted(set(catalog_states) | set(checked_ids)))

    uncovered: list[str] = []
    for patch_id, entry in checked_by_id.items():
        status = entry.get("status")
        if status in CLEAN_STATUSES:
            continue
        # Upstream already carries the patch: retire it via lifecycle; a
        # known_broken disposition cannot excuse it for any patch.
        if patch_id in recipe_patch_ids or status == "UPSTREAM_ABSORBED":
            uncovered.append(patch_id)
            continue
        disposition = dispositions.get(patch_id)
        # The disposition covers the failure it reviewed; a different one is new.
        if (disposition is not None and disposition.disposition == "known_broken"
                and disposition.failure_status == status):
            continue
        uncovered.append(patch_id)

    undiscovered = sorted(set(discovered_ids) - set(checked_ids) - excluded_ids)
    uncovered.extend(undiscovered)

    complete = not uncovered
    return CoverageResult(
        discovered_patch_ids=discovered_ids, checked_patch_ids=checked_ids,
        excluded=excluded, uncovered_patch_ids=tuple(sorted(set(uncovered))),
        complete=complete,
    )
