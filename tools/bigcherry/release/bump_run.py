"""Run the reviewed Radiance port through the release gates, with receipts per phase."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Phase:
    name: str
    lease: str
    inputs: tuple[str, ...]


PHASES = (
    Phase("ready", "none", ("port", "review")),
    Phase("build", "build", ("port", "recipe")),
    Phase("suite", "build", ("port", "recipe", "tests", "docs")),
    Phase("quick", "gpu", ("port", "recipe", "layouts", "gate", "old")),
    Phase("compare", "gpu, quiet build for timings", ("port", "recipe", "layouts", "gate", "old", "reference", "accept")),
    Phase("record", "build", ("port", "recipe", "layouts", "gate", "old", "reference", "accept", "summary")),
    Phase("publish", "build for suite", ("port", "recipe", "layouts", "gate", "old", "reference", "accept",
                                          "summary", "tests", "docs")),
    Phase("gate-e", "gpu", ("release", "layouts", "pages", "port")),
)


class Stop(RuntimeError):
    def __init__(self, code: str, detail: str):
        self.code = code
        super().__init__(detail)


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def acceptances(values: list[str], deciders: list[str]) -> dict:
    """Bind each accepted loss to the specific check, plan and person who decided."""
    result = {}
    people = {}
    for entry in deciders:
        label, sep, person = entry.partition("=")
        if not sep or not person.strip() or label in people:
            raise Stop("LOSS", f"expected one --accepted-by LAYOUT/CHECK=NAME for {label}")
        people[label] = person.strip()
    for entry in values:
        label, _, plan = entry.partition("=")
        if (not re.fullmatch(r"[\w-]+/[\w-]+", label) or not re.fullmatch(r"[A-Z]+[0-9]+", plan)
                or label not in people or label in result):
            raise Stop("LOSS", f"invalid or unattributed acceptance {entry}")
        result[label] = {"plan": plan, "by": people.pop(label)}
    if people:
        raise Stop("LOSS", f"no corresponding --accept for {sorted(people)}")
    return result


class Journal:
    def __init__(self, directory: Path):
        self.directory = directory
        self.path = directory / "run.json"
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {"done": {}, "events": []}

    def event(self, phase, status, **details):
        self.state["events"].append({"time": time.time(), "phase": phase, "status": status, **details})
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2, sort_keys=True) + "\n")
        tmp.replace(self.path)

    def run(self, workflow, *, dry_run=False, through="gate-e", health_checked=False, log=print):
        done = self.state["done"]
        workflow.previous = self.state.get("passed_candidate")
        if not dry_run:
            if self.state.get("fault") and not health_checked:
                raise Stop("FAULT", "a GPU health check is required before resuming")
            if self.state.pop("fault", False):
                self.event("ready", "health-checked")
        inputs = workflow.inputs()
        for number, phase in enumerate(PHASES, 1):
            key = digest({name: inputs[name] for name in phase.inputs})
            previous = done.get(phase.name, {})
            valid = previous.get("key") == key and workflow.valid(phase.name, previous["result"])
            label = "done" if valid else "pending"
            log(f"{number}. {phase.name} [{phase.lease}] {label}")
            if not dry_run and (not valid or phase.name == "ready"):
                if phase.name not in ("ready", "suite", "publish"):
                    for later in PHASES[number:]:
                        if phase.name != "build" or later.name != "suite":
                            done.pop(later.name, None)
                done.pop(phase.name, None)
                self.event(phase.name, "start", key=key)
                try:
                    result = workflow.perform(phase.name, done)
                except (RuntimeError, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                    fallback = {"record": "DOCS_FAILED", "suite": "SUITE_FAILED", "publish": "CI_FAILED",
                                "gate-e": "PAGES_STALE", "build": "BUILD_FAILED"}
                    code = exc.code if isinstance(exc, Stop) else fallback.get(phase.name, "STOP")
                    if code == "CODE_CHANGED":
                        for name in ("build", "quick", "compare"):
                            done.pop(name, None)
                    self.state["fault"] = code == "FAULT"
                    self.event(phase.name, "stop", code=code, detail=str(exc))
                    raise Stop(code, f"{phase.name} {exc} (see {self.path}, retained {', '.join(done) or 'none'}). Resolve {code} and resume the same command.") from exc
                if phase.name == "compare":
                    self.state["passed_candidate"] = done["build"]["result"]
                if phase.name == "record":
                    # Promotion changes recipes, the record changes docs. Bind the equal-code
                    # proof and completed checks to the resulting tree.
                    inputs = workflow.inputs()
                    for earlier in PHASES[:number]:
                        if earlier.name in done and earlier.name != "suite":
                            done[earlier.name]["key"] = digest({name: inputs[name] for name in earlier.inputs})
                    key = digest({name: inputs[name] for name in phase.inputs})
                done[phase.name] = {"key": key, "result": result}
                self.event(phase.name, "pass", key=key)
            if phase.name == through:
                break
        if not dry_run:
            self.event(through, "end")


FAULT = re.compile(r"GPU fault|GPU reset|HSA_STATUS_ERROR|memory access fault|GPU page fault|"
                   r"decode stalled|bc-serve exited|server did not (?:run|stop)|server .* is still running|"
                   r"never reached running|serve exit code [1-9]|connection reset by peer|"
                   r"remote end closed connection|timed out|timeout expired", re.IGNORECASE)


def log_files(roots):
    return {path: (path.stat().st_mtime_ns, path.stat().st_size)
            for folder in roots for path in folder.rglob("*.log") if path.is_file()}


def run_command(command: list[str], root: Path, logfile: Path, code: str, *, lease="", allowed=(0,),
                watch=(), env=None) -> int:
    """Acquire only the resources for this invocation. Always take the quiet host before GPUs."""
    argv = command
    for resource in ("gpu", "build"):
        if resource not in lease:
            continue
        exclusive = ["--exclusive"] if resource == "build" and "quiet" in lease else []
        argv = ["agent-lease", "acquire", resource, *exclusive, "--wait", "--ttl", "6h",
                "--purpose", f"Radiance bump {logfile.stem}", "--", *argv]
    logfile.parent.mkdir(parents=True, exist_ok=True)
    before = log_files(watch)
    with logfile.open("w") as stream:
        status = subprocess.run(argv, cwd=root, check=False, stdout=stream, stderr=subprocess.STDOUT,
                                env={**os.environ, **(env or {}), "PYTHONPATH": str(root / "tools") + os.pathsep + str(root)}).returncode
    for path, stamp in log_files(watch).items():
        if before.get(path) == stamp:
            continue
        with path.open(errors="replace") as stream:
            for line in stream:
                if FAULT.search(line):
                    raise Stop("FAULT", f"{line.strip()[:200]} (log {path})")
    if status:
        text = logfile.read_text(errors="replace")
        if re.search(r"GPU fault|GPU reset|HSA_STATUS_ERROR|memory access fault", text, re.IGNORECASE) or (
                watch and (FAULT.search(text) or status < 0)):
            code = "FAULT"
        elif "wrong switch answer" in text or "lost conversation" in text or "cache restore failed" in text:
            code = "SWITCH"
        elif "WRONG_ANSWER" in text:
            code = "WRONG_ANSWER"
        elif status in allowed:
            return status
        elif "release:hold" in text:
            code = "HELD"
        elif match := re.search(r"pin-bump: STOPPED at phase .*? \(([A-Z_0-9]+)\)", text):
            code = "ROW_DIFFERS" if match[1] == "HARDWARE_CHECKS_FAILED" else match[1]
        lines = text.strip().splitlines()
        last = lines[-1] if lines else status
        if "gpu" in lease:
            # A failed start or chat can stop the gate before a row is written.
            arm = next((line for line in reversed(lines) if re.search(
                r"\['(?:quick|quality|speed|long-prompt|switch|soak)'", line)), "")
            last = f"{arm} {last}".strip()
        raise Stop(code, f"{last} (log {logfile})")
    return status
