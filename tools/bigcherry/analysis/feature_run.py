"""What a run's logs and counters show each feature did. A feature with no readable sign is 'unknown', never 'acted'.

A run folder holds the engine's logs. Most counts live on the engine's /metrics endpoint, which the folder does not
keep: save them into it as metrics.prom before stopping the server.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .radiance_catalog import CATALOG
from .radiance_features import _OFF_SWITCH

# feature ID -> counters on /metrics that are above zero only when the feature did something
COUNTERS = {
    "prefix_cache": ("radiance:attn_cached_tokens_total", "radiance:linear_cached_tokens_total"),
    "speculation": ("radiance:draft_tokens_total",),
    "suffix": ("radiance:suffix_accepted_total",),
    "mixed_prefill": ("radiance:engine_steps_mixed_total",),
}
# feature ID -> patterns in an engine log; the group is a count
LOG_COUNTS = {
    "prefix_cache": (r" done from .*\(cache (\d+)\)",),
    "helper_combine": (r"combine steps (\d+),",),
}
# A helper says it is ready before any request, so ready counts as acted only when the same start also made tokens.
READY = {"helper_prequeue": r"native prequeue on\b"}
GENERATED = r" done from .*\bgen=([1-9]\d*)"
# feature ID -> a line saying a helper was refused, and one saying other settings of this layout rule the feature out
REFUSED = {"helper_prequeue": r"native prequeue.*refused"}
RULED_OUT = {"helper_prequeue": r"native prequeue not used"}
_OFF = (False, "off", "0")


def read_counters(text: str) -> dict[str, float]:
    """Sum of every series of each metric in a Prometheus text page."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        match = re.match(r"(radiance:[a-z0-9_]+)(?:\{[^}]*\})?\s+([0-9.eE+-]+)\s*$", line)
        if match:
            out[match[1]] = out.get(match[1], 0.0) + float(match[2])
    return out


def read_run(run_dir: Path) -> tuple[str, dict[str, float] | None]:
    logs = sorted(p for p in run_dir.glob("engine*.log") if "measuring" not in p.name)
    if not logs:
        raise ValueError(f"{run_dir}: no engine log")
    start = logs[-1].stem.rsplit("-", 1)[-1]   # the process id that ends the engine's and its helpers' log names
    helpers = sorted(p for p in run_dir.glob(f"helper*-{start}.log") if "measuring" not in p.name)
    saved = run_dir / "metrics.prom"
    return ("".join(p.read_text(encoding="utf-8", errors="replace") for p in [logs[-1], *helpers]),
            read_counters(saved.read_text(encoding="utf-8")) if saved.exists() else None)


def _not_applicable(feature, config: dict) -> str:
    needs = feature.requires.split()
    if "multi_rank" in needs and int(config.get("tp", 1)) <= 1:
        return "one engine card"
    if "helpers" in needs and not config["x"].get("helpers"):
        return "no helper cards"
    return ""


def answers_for_run(run_dir: Path, config: dict | None = None) -> dict[str, dict]:
    """Use the owner's startup observation when available, retaining counts for activity."""
    states = {}
    try:
        doc = json.loads((run_dir / "effective.v1.json").read_text(encoding="utf-8"))
        if isinstance(doc, dict) and doc.get("version") == 1 and isinstance(doc.get("features"), dict):
            for key in ("expert_workers", "helper_prequeue", "speculation", "kv_host_tier", "pipelined_prefill"):
                row = doc["features"].get(key)
                if isinstance(row, dict) and row.get("state") in ("on", "off", "does not apply", "not acting"):
                    states[key] = row["state"]
    except (OSError, ValueError):
        pass
    return answers(*read_run(run_dir), config, states=states)


def answers(log: str, counters: dict[str, float] | None, config: dict | None = None,
            *, states: dict[str, str] | None = None) -> dict[str, dict]:
    """feature ID -> {answer, reason}. acted and idle come from the run; off and does_not_apply need the config."""
    rows = {}
    for feature in CATALOG:
        if feature.maturity != "implemented":
            continue
        fid = feature.feature_id
        names = COUNTERS.get(fid, ())
        counts = [int(n) for pattern in LOG_COUNTS.get(fid, ()) for n in re.findall(pattern, log)]
        counted = sum(counters.get(name, 0.0) for name in names) if counters is not None and names else None
        readable = bool(counts) or counted is not None
        blocker = _not_applicable(feature, config) if config else ""
        state = (states or {}).get(fid)
        ready = fid in READY and (state == "on" if state else re.search(READY[fid], log))
        # one lane may be refused while another is on: a helper that reported it on wins
        if sum(counts) > 0 or (counted or 0) > 0:
            answer, reason = "acted", f"count {int(max(sum(counts), counted or 0))}"
        elif state == "not acting":
            answer, reason = "ignored", "not acting at startup"
        elif state in ("off", "does not apply"):
            answer, reason = state.replace(" ", "_"), "reported by the session owner"
        elif state == "on" and not ready:
            answer, reason = ("idle" if readable else "unknown"), "ready at startup, no recorded activity"
        elif fid in REFUSED and not ready and re.search(REFUSED[fid], log):
            answer, reason = "ignored", "a helper was refused"
        elif fid in RULED_OUT and not ready and re.search(RULED_OUT[fid], log):
            answer, reason = "ignored", "other settings of this layout rule it out"
        elif ready and re.search(GENERATED, log):
            answer, reason = "acted", "a helper reported it on and the run made tokens"
        elif ready:
            answer, reason = "idle", "ready, but no request made tokens"
        elif blocker:
            answer, reason = "does_not_apply", blocker
        elif config and config.get(_OFF_SWITCH.get(fid)) in _OFF:
            answer, reason = "off", "switched off in the config"
        elif readable:
            answer, reason = "idle", "nothing in this run called for it"
        elif names:
            answer, reason = "unknown", "needs metrics.prom in the run folder"
        else:
            answer, reason = "unknown", "no sign of it is read yet"
        rows[fid] = {"answer": answer, "reason": reason}
    return rows


def records(rows: dict[str, dict], model: str, release: str) -> list[dict]:
    """The proof records a run adds: only answers that say something about the feature on the model. What one layout
    cannot use (one card, no helpers) says nothing about the model's other layouts."""
    return [{"feature_id": fid, "model": model, "release": release, **row}
            for fid, row in rows.items() if row["answer"] == "acted" or (row["answer"], row["reason"]) == ("ignored", "a helper was refused")]
