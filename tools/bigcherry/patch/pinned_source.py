"""Patch mechanics use the checkout's pinned commit, independent of shared vendor HEAD."""
from __future__ import annotations

from pathlib import Path

from ..core import engines, paths
from ..source.pinned_tree import PinMissingError, copy_writable, pinned_tree


def pinned_checkout(engine: str, *, vendor_root: Path | None = None) -> Path:
    return pinned_tree(engine, repository=vendor_root)


def _source(engine: str, src, vendor_root: Path | None) -> Path:
    # Some patch fixtures still express a relative path under the old checkout.
    # Both sides resolved: a relative or linked root must still be recognised, or the working tree is read instead.
    base = Path(vendor_root or engines.load(paths.REPO_ROOT, engine).vendor_root(paths.primary_root())).resolve()
    path = Path(src).resolve()
    if path.is_relative_to(base):
        return pinned_checkout(engine, vendor_root=vendor_root) / path.relative_to(base)
    return path


def copy_pinned(engine: str, src, dst, *, vendor_root: Path | None = None):
    copy_writable(_source(engine, src, vendor_root), dst)


def read_pinned(engine: str, src, *, vendor_root: Path | None = None) -> str:
    return _source(engine, src, vendor_root).read_text(encoding="utf-8")


# Composed file texts by the tuple of production patch ids applied to reach them. Mechanics tests of several patches
# run in one process; a later request starts from the longest sequence already composed instead of from the pin.
_COMPOSED: dict[tuple[str, str, str, tuple[str, ...]], dict[str, str]] = {}


def production_source(engine: str, source_name: str, files, out, *, stop_before: str | None = None, without: str | None = None) -> Path:
    """Write `files` into `out` as the production composition (the selected source) leaves them.

    A production patch is written against the composed source (earlier patches create files and move the text its
    anchors sit in), so its mechanics test needs that source, not the bare pin. The selection is applied in the
    composer's order on a pristine pinned tree:
      stop_before=<id>  everything ordered before that patch (the source the patch itself is applied to);
      without=<id>      the whole set except that patch (for a patch whose test applies it last, in or out of the set).
    A patch of the set that does not apply raises RuntimeError naming it.
    """
    from . import rebase  # imported here: rebase imports this package's patch loader

    selected = rebase.resolve_selection(engine=engine, source_name=source_name, all_patches=False,
                                        focal_overlay_patch_id=stop_before or without)
    modules = []
    for module in selected.modules:
        if module.patch_id == stop_before:
            break
        if module.patch_id != without:
            modules.append(module)
    want = tuple(module.patch_id for module in modules)
    vendor = pinned_checkout(engine)
    candidates = [
        ids for (cached_engine, commit, cached_source, ids) in _COMPOSED
        if cached_engine == engine and commit == vendor.name and cached_source == source_name and want[:len(ids)] == ids
    ]
    start = max(candidates, key=len, default=())
    cache_key = (engine, vendor.name, source_name, start)
    texts = dict(_COMPOSED[cache_key]) if start else rebase._overlay_texts(engine)
    overlay_paths = frozenset(rebase._overlay_texts(engine))
    for module in modules[len(start):]:
        probe = rebase.probe_patch(engine, module, vendor, texts, context_lines=3, previous_revision=None,
                                   revision="production-source", overlay_paths=overlay_paths)
        if probe.status not in (rebase.STATUS_CLEAN, rebase.STATUS_CLEAN_NOOP):
            raise RuntimeError(f"{module.patch_id} does not apply in the production composition: {probe.status}")
    _COMPOSED[(engine, vendor.name, source_name, want)] = dict(texts)
    out = Path(out)
    for rel in files:
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if rel in texts:
            target.write_text(texts[rel], encoding="utf-8")
        else:
            copy_pinned(engine, vendor / rel, target)
    return out


def production_order(engine: str, source_name: str) -> list[str]:
    """Patch ids of the production selection in the composer's order."""
    from . import rebase

    return [module.patch_id for module in rebase.resolve_selection(engine=engine, source_name=source_name, all_patches=False).modules]
