"""VTP44: merged expert route record and replay (pinned source, hardware-free mechanics).

The recorded ids are checked on the card (a recorded run's histograms equal --expert-stats'). These tests cover the
transform on the pinned source: it applies, replays idempotently and fails closed."""
from __future__ import annotations

import difflib
import importlib.util
from pathlib import Path
import shutil
import sys
import tempfile

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
from bigcherry.patcher import apply_all  # noqa: E402
from bigcherry.patch.pinned_source import pinned_checkout  # noqa: E402

CHECKED = ("core/runtime/ctx.h", "core/runtime/ctx.cpp", "core/engine.cpp")   # additions only, but for one line
DRAIN_ANCHOR = "        const int rf = route_flush();\n        if (rf < 0 && step_status_ >= 0) step_status_ = rf;\n    }\n"


NAMES = ("rad0044_expert_route_record_replay",)


def _patches(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "engines/radiance/patches" / name / "patch.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(mod)
    return list(mod.PATCHES)


def patches():
    return _patches(NAMES[0])


def _fixture(dst: Path) -> dict:
    """The pinned files the merged patch touches, copied to `dst`; their text."""
    pin = pinned_checkout("radiance")
    paths = sorted({p.path for name in NAMES for p in _patches(name)})
    for rel in paths:
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pin / rel, dst / rel)
    return {rel: (dst / rel).read_text(encoding="utf-8") for rel in paths}


def test_applies_adds_lines_and_is_idempotent():
    with tempfile.TemporaryDirectory(dir=REPO) as temp:
        root = Path(temp)
        before = _fixture(root)
        ps = patches()
        first = apply_all(ps, root)
        assert all(p.ok for p in first), first
        assert all(e.status == "applied" for p in first for e in p.results), first
        after = {rel: (root / rel).read_text(encoding="utf-8") for rel in before}
        # Only the tape condition is changed in place; everything else is additions.
        for rel in CHECKED:
            removed = [l for l in difflib.unified_diff(before[rel].splitlines(), after[rel].splitlines(), n=0)
                       if l.startswith("-") and not l.startswith("---")]
            assert len(removed) <= 1, (rel, removed)
            if removed:
                assert "tape_on_ = record_passes_" in removed[0] and rel == "core/runtime/ctx.cpp"
        ctx = after["core/runtime/ctx.cpp"]
        assert "&& !taps && route_rec_cap_ == 0 && !route_rp_;" in ctx
        # Copy at the report, drain after the pass's flush, free with the other staging.
        report = ctx.index("route_record_copy(layer, r)")
        assert ctx.index("s.reported = step;") < report
        assert ctx.index("route_record_drain();", ctx.index("step_status_ = rf;")) > 0
        assert "rad_dev_free(route_rec_dev_" in ctx
        # The first problem is kept; only one-sequence prefill without drafting is recorded.
        assert "batch_->phase != RAD_PHASE_PREFILL || batch_->n_seq != 1 || batch_->n_spec != 0 || batch_->draft_pass != 0" in ctx
        assert 'opt_str("--expert-route-record", "FILE",' in after["core/config.cpp"]
        engine = after["core/engine.cpp"]
        assert engine.index("xstats_close();") < engine.index("BC_VTP44_ROUTE_RECORD_WRITE")
        assert 'std::rename(tmp.c_str(), cfg_.expert_route_record.c_str())' in engine
        assert "RADROUTE1" in engine

        snapshot = after
        second = apply_all(ps, root)
        assert all(p.ok for p in second), second
        assert all(e.status == "already-applied" for p in second for e in p.results)
        assert {rel: (root / rel).read_text(encoding="utf-8") for rel in before} == snapshot


def test_anchor_drift_and_duplicate_fail_closed():
    ps = patches()
    for how in ("drift", "duplicate"):
        with tempfile.TemporaryDirectory(dir=REPO) as temp:
            root = Path(temp)
            src = _fixture(root)["core/runtime/ctx.cpp"]
            assert src.count(DRAIN_ANCHOR) == 1
            bad = src.replace(DRAIN_ANCHOR, DRAIN_ANCHOR.replace("rf < 0", "rf != 0") if how == "drift" else DRAIN_ANCHOR * 2)
            (root / "core/runtime/ctx.cpp").write_text(bad, encoding="utf-8")
            result = apply_all(ps, root)
            assert any(not p.ok for p in result), (how, result)
            assert (root / "core/runtime/ctx.cpp").read_text(encoding="utf-8") == bad
