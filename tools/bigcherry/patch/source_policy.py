"""State-based source admission for patch recipes.

The source class is explicit recipe metadata. Lifecycle state and patch kind
are distinct: production sources require validated, non-diagnostic patches.
"""
from __future__ import annotations
import sys
from collections.abc import Mapping
from ..core import config, engines, paths
from . import profile_evidence, registry

def _warn(message: str) -> None:
    """A missing or outdated record is provenance: say which patch and what, and go on."""
    print(f"record warning: {message}", file=sys.stderr)


def source_state_problems(
    recipes: config.Config,
    states: Mapping[str, str],
    *,
    kinds: Mapping[str, str],
    diagnostic_records: Mapping[str, profile_evidence.ProfileEvidence] | None = None,
) -> tuple[str, ...]:
    """Check every source/experiment by declared class, state and patch kind."""
    records = diagnostic_records or {}
    problems: list[str] = []
    for name, source in sorted(recipes.sources.items()):
        allowed = registry.SOURCE_ALLOWED_STATES[source.source_class]
        selected = {
            patch_id
            for set_name in source.patch_sets
            for patch_id in recipes.patch_sets[set_name].patches
        }
        for patch_id in sorted(selected):
            if source.source_class == "production" and kinds.get(patch_id) == "diagnostic":
                problems.append(f"source {name} (production): {patch_id} kind diagnostic not allowed")
            state = states.get(patch_id)
            if state in allowed:
                if state == "diagnostic":
                    record = records.get(patch_id)
                    if record is None:
                        _warn(f"source {name}: {patch_id} diagnostic activation record missing")
                    else:
                        issues = profile_evidence.problems(record)
                        if record.patch_id != patch_id or record.tier != profile_evidence.DIAGNOSTIC_TIER:
                            issues += ("record identity or tier mismatch",)
                        for issue in issues:
                            _warn(f"source {name}: {patch_id}: {issue}")
                continue
            problems.append(f"source {name} ({source.source_class}): {patch_id} state {state!r} not allowed")
    for name, experiment in sorted(recipes.experiments.items()):
        for patch_id in experiment.patches:
            state = states.get(patch_id)
            if state not in registry.EXPERIMENT_ALLOWED_STATES:
                problems.append(f"experiment {name}: {patch_id} state {state!r} not allowed")
    return tuple(problems)


def repository_source_problems(
    engine: str, patches: registry.PatchRegistry | None = None
) -> tuple[str, ...]:
    """Shared source admission gate for patch-lint and pin-bump."""
    layout = engines.load(paths.REPO_ROOT, engine)
    if layout.promotion_source_states != "enforced":
        return ()
    patches = patches or registry.load_registry(engine, layout.patches_root(paths.REPO_ROOT))
    recipes = config.load(layout.recipes_path(paths.REPO_ROOT))
    records = {}
    problems = []
    for descriptor in patches.descriptors:
        if descriptor.state != "diagnostic":
            continue
        try:
            record = profile_evidence.load(patches.root / descriptor.package_root)
        except (OSError, ValueError) as exc:
            _warn(f"{descriptor.patch_id}: invalid diagnostic promotion record: {exc}")
            continue
        if record is not None:
            records[descriptor.patch_id] = record
    return (*problems, *source_state_problems(
        recipes,
        {descriptor.patch_id: descriptor.state for descriptor in patches.descriptors},
        diagnostic_records=records,
        kinds={descriptor.patch_id: descriptor.kind for descriptor in patches.descriptors},
    ))
