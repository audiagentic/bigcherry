"""Production patch-evidence report shared by campaign builds and pin-bump. Records are provenance: nothing here stops.

G4 is evaluated with patch.gates.evaluate_evidence_gate, the SAME authority
used by patch-gates --intent build. No CLI subprocess or parallel verifier.
Evidence carries across pin bumps and patch edits.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..core import config as recipes_config
from . import catalog, gates, patchset, registry


@dataclass(frozen=True)
class EvidenceAudit:
    engine: str
    source: str
    pin: str
    validated: tuple[str, ...]
    failed: tuple[tuple[str, str], ...]
    skipped: tuple[tuple[str, str], ...]

    @property
    def summary_line(self) -> str:
        return (
            f"evidence warning for {self.engine}: {len(self.failed)} of "
            f"{len(self.validated)} validated patches have no qualifying record at {self.pin}"
        )

    def record(self) -> dict:
        return {
            "result": "warnings" if self.failed else "passed",
            "pin": self.pin,
            "validated_count": len(self.validated),
            "warning_count": len(self.failed),
            "message": self.summary_line if self.failed else "",
            "warnings": [{"patch": patch, "reason": reason} for patch, reason in self.failed],
            "skipped_sets": [
                {"set": name, "required_state": state}
                for name, state in self.skipped
            ],
        }


def evaluate_source(
    *, engine: str, cfg: recipes_config.Config, source_name: str,
    patches_dir: Path, pinned_ref: str,
) -> EvidenceAudit:
    """Evaluate G4 on each validated set member, not on exempt sets.

    A set omitted from recipes' required-state uses the validated default.
    The shared evaluator returns a non-PASS for missing or ineligible evidence.
    """
    source = cfg.sources[source_name]
    validated: list[str] = []
    skipped: list[tuple[str, str]] = []
    seen: set[str] = set()
    for name in source.patch_sets:
        set_cfg = cfg.patch_sets[name]
        if set_cfg.required_state != "validated":
            skipped.append((name, set_cfg.required_state))
            continue
        for patch_id in set_cfg.patches:
            if patch_id not in seen:
                validated.append(patch_id)
                seen.add(patch_id)

    if not validated:
        return EvidenceAudit(engine, source_name, pinned_ref, (), (), tuple(skipped))

    descriptors = registry.load_registry(engine, patches_dir).by_id
    composition = patchset.resolve_exact(
        engine,
        tuple(dict.fromkeys(p for name in source.patch_sets for p in cfg.patch_sets[name].patches)),
        directory=patches_dir,
        allow_rejected=False,
    )
    failures: list[tuple[str, str]] = []
    for patch_id in validated:
        descriptor = descriptors[patch_id]
        context = gates.GateContext(
            engine=engine,
            descriptor=descriptor,
            composition=composition,
            pinned_ref=pinned_ref,
            intent=gates.GateIntent.BUILD,
            patch_context=catalog.PatchContext(backend=source.backend, source=source_name),
            patches_dir=patches_dir,
            catalog_path=patches_dir / "catalog.toml",
        )
        result = gates.evaluate_evidence_gate(context)
        if result.status is not gates.GateStatus.PASS:
            failures.append((patch_id, "; ".join(result.detail) or f"G4 {result.status.value}"))
    return EvidenceAudit(
        engine, source_name, pinned_ref,
        tuple(validated), tuple(failures), tuple(skipped),
    )


def report_lines(audit: EvidenceAudit) -> tuple[str, ...]:
    """Human-visible messages: each patch without a qualifying record and what is missing."""
    lines = [
        f"evidence check skipped for set {name} (required-state {state})"
        for name, state in audit.skipped
    ]
    if audit.failed:
        lines.append(audit.summary_line)
        lines.extend(f"  warning: {patch}: {reason}" for patch, reason in audit.failed)
    return tuple(lines)
