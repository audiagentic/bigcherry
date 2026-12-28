"""Exercise both AQL packet submission paths in the 2.12 serving patch."""
from pathlib import Path

from bigcherry.patch import registry
from bigcherry.patcher import apply_patch


def test_peer_barrier_on_shared_cards_only():
    package = Path(__file__).resolve().parents[1]
    root = package.parent
    entry = registry.load_registry("radiance", root).get(package.name)
    patch, = registry.load_implementation("radiance", entry, root=root)
    assert patch.path == "core/device/aql.cpp"
    original = (
        "                        !s->peer_inflight && s->unbarred < kChainUnbarredMax);\n"
        "        if (chain && s->peer_inflight) ordered = true;\n"
    )
    texts = {patch.path: original}
    assert apply_patch(patch, root, dry_run=True, texts=texts).ok
    expected = (
        "                        !(s->peer_inflight && card_shared(s)) && s->unbarred < kChainUnbarredMax);\n"
        "        if (chain && s->peer_inflight && card_shared(s)) ordered = true;\n"
    )
    assert texts[patch.path] == expected
    assert apply_patch(patch, root, dry_run=True, texts=texts).ok
    assert texts[patch.path] == expected
    for line in original.splitlines(keepends=True):
        assert not apply_patch(patch, root, dry_run=True, texts={patch.path: line}).ok
