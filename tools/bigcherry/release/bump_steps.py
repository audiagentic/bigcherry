"""Adapters for the existing release, comparison and hardware commands."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import tomllib
from pathlib import Path

from ..core import engines
from . import pin_bump, pin_release, runtime_assets
from .bump_run import Stop, digest, run_command

BC = [sys.executable, "-m", "bigcherry", "--engine", engines.RADIANCE]
LAB = Path("tools/lab/radiance")


class RadianceBump:
    def __init__(self, root, directory, args, summary, decisions):
        self.root, self.directory, self.args = root, directory, args
        self.target, self.old = args.target, args.old.resolve()
        self.summary, self.decisions = summary, decisions
        self.report = pin_bump.default_report_dir(engines.RADIANCE, self.target)
        self.work = Path(os.environ.get("BC_WORK_ROOT", self.root.parent / "work"))
        self.previous = None
        self.promotion = directory / "promotion.json"
        self.out = directory / "comparison"
        self.logs = directory / "logs" / str(time.time_ns())

    def git(self, *args):
        result = subprocess.run(["git", *args], cwd=self.root, capture_output=True, text=True, check=False)
        if result.returncode:
            raise Stop("NOT_REVIEWED", result.stderr.strip() or "git " + " ".join(args))
        return result.stdout.strip()

    def promoted(self):
        if not self.args.experiment or not self.promotion.exists():
            return {}
        proof = json.loads(self.promotion.read_text())
        if proof["experiment"] != self.args.experiment or proof["reviewed"] != self.args.reviewed:
            return {}
        return proof

    def experiment(self):
        return None if self.promoted() else self.args.experiment

    def inputs(self):
        def tree(*paths):
            return digest(self.git("ls-tree", "-rz", "HEAD", "--", *map(str, paths)))

        def stamp(directory):
            return digest([(str(p), p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ctime_ns)
                           for p in sorted(directory.rglob("*")) if p.is_file()])

        work = self.work
        return {"port": pin_bump._radiance_build_inputs(self.root),
                "review": (self.args.reviewed, self.args.reviewer), "recipe": (self.target, self.args.experiment),
                "tests": tree("tools/tests", ".github/workflows"), "docs": tree("docs", "README.md"),
                "gate": (tree(LAB, "tools/bigcherry"), self.args.format_changed), "layouts": tree("layouts/radiance"),
                "old": (str(self.old), stamp(self.old)), "reference": stamp(work / "references/kld"),
                "summary": digest([self.summary, self.args.record_step, self.args.reviewed, self.args.reviewer]), "accept": self.decisions, "release": self.target,
                "pages": tree("tools/bigcherry/analysis", "tools/bigcherry/cli/feature_report.py")}

    def valid(self, phase, result):
        if phase in ("build", "record"):
            candidate = Path(result["path"])
            try:
                return runtime_assets.candidate_payload_sha256(candidate, self.root) == result["payload"]
            except (OSError, runtime_assets.BundleError):
                return False
        if phase in {"quick", "compare"}:
            file = self.out / "comparison.json"
            if not file.exists():
                return False
            state = json.loads(file.read_text())
            if phase == "compare":
                table = self.out / "comparison.md"
                return (digest(state) == result["results"] and table.exists()
                        and digest(table.read_text()) == result["table"])
            return state["stamp"] == result["stamp"]
        return True

    def cmd(self, name, command, code, **kwargs):
        if "gpu" in kwargs.get("lease", ""):
            kwargs["watch"] = (self.report,) if name == "hardware" else (self.out,)
        return run_command([str(arg) for arg in command], self.root, self.logs / (name + ".log"), code, **kwargs)

    def perform(self, phase, done):
        if phase == "ready":
            return self.ready(done)
        if phase == "build":
            return self.build()
        candidate = Path(done["build"]["result"]["path"])
        if phase == "suite":
            return self.suite(candidate, "first")
        if phase == "quick":
            return self.quick(candidate)
        if phase == "compare":
            return self.compare(candidate)
        if phase == "record":
            if not self.valid("build", done["build"]["result"]):
                raise Stop("CODE_CHANGED", "candidate payload changed during qualification")
            return self.record(candidate)
        if phase == "publish":
            receipt = done["record"]["result"]
            if not self.valid("record", receipt):
                raise Stop("CODE_CHANGED", "recorded payload changed before publication")
            return self.publish(Path(receipt["path"]))
        return self.gate_e(done["publish"]["result"]["release"])

    def patch_id(self, start, end):
        diff = subprocess.run(["git", "diff", "--binary", "--no-renames", start, end, "--", "engines/radiance"],
                              cwd=self.root, check=True, capture_output=True).stdout
        return subprocess.run(["git", "patch-id", "--verbatim"], cwd=self.root, input=diff, check=True,
                              capture_output=True).stdout

    def ready(self, done):
        if os.environ.get("AGENT_INSTANCE") and self.args.reviewer == os.environ["AGENT_INSTANCE"]:
            raise Stop("NOT_REVIEWED", "the bump needs an independent reviewer")
        if self.git("status", "--porcelain") or self.git("branch", "--show-current") in ("", "main"):
            raise Stop("NOT_REVIEWED", "use a clean bump branch")
        if not re.fullmatch(r"[a-fA-F0-9]{7,40}", self.args.reviewed):
            raise Stop("NOT_REVIEWED", "expected a commit ID")
        reviewed = self.git("rev-parse", "--verify", self.args.reviewed + "^{commit}")
        if self.git("merge-base", reviewed, "HEAD") != reviewed:
            raise Stop("NOT_REVIEWED", "reviewed commit is not an ancestor")
        record = done.get("record", {}).get("result", {})
        base = self.promoted().get("commit", reviewed)
        if self.git("merge-base", base, "HEAD") != base:
            raise Stop("NOT_REVIEWED", "promotion is not on this branch")
        self.git("fetch", "origin", "main")
        ancestor = self.git("merge-base", "origin/main", "HEAD")
        published = record and ancestor == self.git("rev-parse", "HEAD")
        if not published:
            if ancestor != self.git("rev-parse", "origin/main"):
                raise Stop("BEHIND_MAIN", "merge origin/main and resume")
            original = self.git("merge-base", "origin/main", base)
            if self.patch_id(original, base) != self.patch_id("origin/main", "HEAD"):
                raise Stop("NOT_REVIEWED", "engine changed since review")
        if not (self.old / "bin/radiance").is_file():
            raise Stop("STOP", f"missing installed baseline {self.old}")
        if not (self.report / "state.json").is_file():
            raise Stop("RESUME_STATE_MISSING", "start the port with pin-bump --through-build")
        self.cmd("status", BC + ["pin-status"], "STOP")
        return {"reviewed": reviewed}

    def pin(self, experiment, pause):
        command = BC + ["pin-bump", self.target, "--resume", "--report-dir", self.report]
        if experiment:
            command.extend(["--experiment", experiment])
        if pause:
            command.append("--through-build")
        self.cmd("build" if pause else "hardware", command, "BUILD_FAILED" if pause else "ROW_DIFFERS",
                 lease="build" if pause else "gpu")
        state = pin_bump.PinBumpState.load(self.report)
        if (state.lane_build_status != "passed" or state.to_ref != self.target or state.compile_status != "passed"
                or (not pause and (state.hardware_checks_status != "passed" or state.cpu_smoke_status != "passed"))):
            raise Stop("BUILD_FAILED", "pin-bump did not produce a passed candidate lane")
        candidate = Path(state.lane_build_dir)
        if runtime_assets.candidate_payload_sha256(candidate, self.root) != state.lane_build_payload_sha256:
            raise Stop("BUILD_FAILED", "candidate files differ from the recorded build")
        return {"path": str(candidate), "payload": state.lane_build_payload_sha256}

    def build(self):
        return self.pin(self.experiment(), True)

    def suite(self, candidate, prefix):
        self.cmd(prefix + "-pytest", [sys.executable, "-m", "pytest", "-n", "4", "-q", "tools/tests"],
                 "SUITE_FAILED", lease="build")
        for suite in ("core", engines.RADIANCE, "bench"):
            self.cmd(prefix + "-" + suite, [sys.executable, "-m", "unittest", "discover",
                     "-s", "tools/tests/" + suite, "-p", "test_*.py"], "SUITE_FAILED", lease="build")
        cache = (candidate / "CMakeCache.txt").read_text()
        source = re.search(r"^CMAKE_HOME_DIRECTORY:INTERNAL=(.+)$", cache, re.MULTILINE)
        if not source:
            raise Stop("SUITE_FAILED", "missing scheduler source in CMakeCache.txt")
        for suite in ("release", "tuning"):
            self.cmd(prefix + "-" + suite, [sys.executable, "-m", "unittest", "discover", "-s",
                     "tools/tests/" + suite, "-t", "."], "SUITE_FAILED", lease="build")
        for module, directory in (("feature_keys", source[1]), ("kernel_lists", candidate / "radiance_home")):
            self.cmd(prefix + "-" + module, [sys.executable, "-m", "bigcherry.analysis." + module, directory],
                     "SUITE_FAILED", lease="build")
        scheduler = self.work / "bump-run" / self.target / self.logs.name / (prefix + "-scheduler")
        self.cmd(prefix + "-scheduler", [sys.executable, LAB / "scheduler_burst.py", "--source", source[1],
                 "--expected-slice", candidate.parent.name, "--component-repo", self.root,
                 "--output", scheduler, "--jobs", "4"], "SUITE_FAILED", lease="build")
        if prefix == "first":
            scanner = LAB / "wave_scan.py"
            if (self.root / scanner).is_file():
                self.cmd("waves", [sys.executable, scanner, self.old, candidate], "SUITE_FAILED", lease="build",
                         allowed=(0, 1))
                print((self.logs / "waves.log").read_text())
            else:
                print(f"Advisory kernel report unavailable ({scanner})")
        return {"suite": prefix}

    def gate_command(self, candidate):
        carry = []
        if self.previous and Path(self.previous["path"]) != candidate and self.valid("build", self.previous):
            carry = ["--carry-from", self.previous["path"]]
        return [sys.executable, LAB / "comparison_gate.py", *carry, "--old", self.old, "--new", candidate,
                "--out", self.out, "--save-graphs", "--soak-27b", *(["--format-changed"] if self.args.format_changed else [])]

    def quick(self, candidate):
        self.cmd("quick", [*self.gate_command(candidate), "--checks", "quick"], "STOP",
                 lease="gpu", allowed=(0, 2))
        state = json.loads((self.out / "comparison.json").read_text())
        roster = {p.stem for p in (self.root / "layouts/radiance/production").glob("*.yaml")}
        for layout in roster:
            if state["done"].get(layout + "/quick", {}).get("result") != "PASS":
                raise Stop("STOP", f"{layout}/quick missing or failed")
        checked = self.pin(self.experiment(), False)
        if checked["path"] != str(candidate):
            raise Stop("CODE_CHANGED", "pin-bump replaced the lane during hardware checks")
        return {"stamp": state["stamp"]}

    def carried_losses(self, state):
        for label, row in state.get("provenance", {}).get("carried", {}).items():
            if plan := row.get("accepted"):
                decision = self.decisions.get(label)
                if not decision or decision["plan"] != plan:
                    raise Stop("LOSS", f"{label} carried acceptance needs {plan} and its decider")
                yield f"{label} accepted by {decision['by']} under {plan} (carried from {row['measured_build']})"

    def compare(self, candidate):
        command = self.gate_command(candidate)
        state = json.loads((self.out / "comparison.json").read_text())
        saved = state["done"]
        for line in self.carried_losses(state):
            print(line)
        for label, decision in self.decisions.items():
            if label not in saved:
                if label not in state.get("provenance", {}).get("carried", {}):
                    print(f"{label} has no measurement yet, running without acceptance")
                continue
            losses = saved[label].get("confirmed", [])
            if not losses:
                continue
            if any("NOT CHECKED" in loss for loss in losses):
                raise Stop("LOSS", f"{label} needs a measured loss before acceptance")
            if (label.endswith("/speed") and any(loss != "mixed_first_s" for loss in losses)
                    and decision["by"] != "owner"):
                raise Stop("LOSS", f"{label} decode speed requires --accepted-by {label}=owner")
            command.extend(["--accept", label + "=" + decision["plan"]])
        status = self.cmd("quality", [*command, "--checks", "quality,soak"], "QUALITY", lease="gpu", allowed=(0, 1, 2))
        state = json.loads((self.out / "comparison.json").read_text())
        for label, row in state["done"].items():
            if label.endswith("/quality") and row["result"] == "FAIL":
                raise Stop("QUALITY", f"{label} {row.get('new')} (log {self.logs / 'quality.log'})")
        if status == 1 and not any(row["result"] == "FAIL" for row in state["done"].values()):
            path = self.logs / "quality.log"
            detail = path.read_text(errors="replace").strip().splitlines()[-1]
            raise Stop("STOP" if "/soak" in detail else "QUALITY", f"{detail} (log {path})")
        status = self.cmd("compare", command, "LOSS", lease="gpu + quiet build", allowed=(0, 1, 2))
        state = json.loads((self.out / "comparison.json").read_text())
        for label, row in state["done"].items():
            if row["result"] == "FAIL":
                code = {"quality": "QUALITY", "switch": "SWITCH"}.get(label.split("/")[-1], "LOSS")
                raise Stop(code, f"{label} {row.get('new')} (log {self.logs / 'compare.log'})")
        if status:
            path = self.logs / "compare.log"
            tail = path.read_text(errors="replace").strip().splitlines()
            raise Stop("STOP", f"{tail[-1] if tail else 'incomplete comparison'} (log {path})")
        return {"stamp": state["stamp"], "results": digest(state), "table": digest((self.out / "comparison.md").read_text())}

    def evidence(self, candidate):
        state = json.loads((self.out / "comparison.json").read_text())
        table = (self.out / "comparison.md").read_text()
        lines = [f"Model: {name.split('/')[0]}" for name in sorted(state["done"]) if name.endswith("/quick")]
        lines += [f"Reviewed: {self.args.reviewed} by {self.args.reviewer}",
                  f"Mechanics: pin-bump and host suite passed for {self.target}",
                  f"Activation: checked candidate lane {state['builds']['new']} on {len(lines)} layouts",
                  f"Identity: {runtime_assets.candidate_payload_sha256(candidate, self.root)}",
                  f"A/B: {self.old.name} vs {state['builds']['new']}",
                  "No-regression: comparison gate results and exceptions below", "", table]
        for label, row in state["done"].items():
            if row["result"].startswith("accepted "):
                decision = self.decisions[label]
                if row["result"] != "accepted " + decision["plan"]:
                    raise Stop("LOSS", label)
                lines.append(f"{label} accepted by {decision['by']} under {decision['plan']}")
        lines.extend(self.carried_losses(state))
        return "\n".join(lines) + "\n"

    def record(self, candidate):
        evidence = self.directory / "evidence.md"
        evidence.write_text(self.evidence(candidate))
        if self.args.experiment and (not self.promoted() or self.promoted()["tested"] == str(candidate)):
            candidate = self.promote(candidate, evidence)
        self.document()
        plan = pin_release.make_plan(self.root, engines.RADIANCE, self.target)
        self.cmd("record", BC + ["pin-release", self.target, "--through", "notes", "--evidence",
                 "@" + str(evidence), "--summary", self.summary], "DOCS_FAILED", lease="build")
        return {"path": str(candidate), "payload": runtime_assets.candidate_payload_sha256(candidate, self.root),
                "release": plan.release_tag, "commit": self.git("rev-parse", "HEAD"),
                "reviewed": self.git("rev-parse", self.args.reviewed)}

    def publish(self, candidate):
        self.suite(candidate, "final")
        if self.git("status", "--porcelain"):
            raise Stop("DOCS_FAILED", "suite left a dirty worktree")
        plan = pin_release.make_plan(self.root, engines.RADIANCE, self.target)
        self.cmd("publish", BC + ["pin-release", self.target, "--yes", "--through", "unpin"], "CI_FAILED")
        return {"release": plan.release_tag}

    def gate_e(self, release):
        result = self.directory / (release + ".txt")
        if not result.exists() or " | PASS " not in result.read_text():
            fresh = self.logs / "gate-e.txt"
            command = ["bash", LAB / "gate-e.sh", release, "--wait", "--result", fresh]
            folder = self.work / "bump-run" / self.target / self.logs.name / "gate-e"
            folder.mkdir(parents=True, exist_ok=True)
            options = {"watch": (folder,), "env": {"GATE_E_TMP": str(folder), "GATE_E_STOP_FIRST": "1"}}
            try:
                self.cmd("gate-e", command, "GATE_E", **options)
            except Stop as exc:
                if exc.code != "GATE_E" or "gate-e: download failed" not in str(exc):
                    raise
                self.cmd("download-retry", command, "GATE_E", **options)
            fresh.replace(result)
        if " | PASS " not in result.read_text():
            raise Stop("GATE_E", f"missing PASS row for {release}")
        return self.pages(release, result)

    def promote(self, tested, evidence):
        if self.promoted():
            return self.rebuild(tested)
        from . import patch_promote

        recipes = tomllib.loads((self.root / "engines/radiance/recipes.toml").read_text())
        ids = recipes["experiment"][self.args.experiment]["patches"]
        if not ids:
            raise Stop("NOT_REVIEWED", "empty bump experiment")
        layout = patch_promote._layout(self.root, engines.RADIANCE)
        infos = tuple(patch_promote._load_patch(self.root, layout, pid) for pid in ids)
        if any(info.state == "validated" for info in infos) or len(patch_promote._named_models(evidence.read_text())) < 2:
            raise Stop("DOCS_FAILED", "promotion needs unvalidated patches and evidence from two models")
        changed = patch_promote.apply_promotion(self.root, layout, infos, evidence.read_text())
        self.git("add", "--", *(str(path) for path in changed))
        self.git("commit", "-m", f"feat(radiance): promote {', '.join(ids)} for {self.target}")
        self.promotion.write_text(json.dumps({"experiment": self.args.experiment, "commit": self.git("rev-parse", "HEAD"),
                                               "reviewed": self.args.reviewed, "tested": str(tested)}))
        return self.rebuild(tested)

    def rebuild(self, tested):
        rebuilt = Path(self.pin(None, True)["path"])
        if rebuilt == tested:
            raise Stop("CODE_CHANGED", "rebuild overwrote tested build")
        self.cmd("same-code", [sys.executable, LAB / "comparison_gate.py", "--same-code", tested, rebuilt],
                 "CODE_CHANGED", lease="build")
        if Path(self.pin(None, False)["path"]) != rebuilt:
            raise Stop("CODE_CHANGED", "replacement after code comparison")
        return rebuilt

    def pages(self, release, result):
        from ..cli.slice import start_slice

        branch = f"docs/figures-{release}"
        marker = self.directory / "pages.path"
        if marker.exists():
            root = Path(marker.read_text())
        else:
            root = start_slice(branch, why=f"Gate E and release figures for {release}")
            marker.write_text(str(root))

        def invoke(name, command):
            run_command(command, root, self.logs / (name + ".log"), "PAGES_STALE")

        figures = BC + ["feature-report", "--release-figures"]
        invoke("pages", [*figures, "--from", str(result)])
        invoke("check-pages", [*figures, "--check"])
        title = f"docs: record Gate E and release figures for {release}"
        invoke("stage", ["git", "add", "--", "README.md", "docs", "engines/radiance", "layouts/radiance"])
        if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=root, check=False).returncode:
            invoke("commit", ["git", "commit", "-m", title])
        invoke("push", ["git", "push", "-u", "origin", branch])
        invoke("existing", ["gh", "pr", "list", "--base", "main", "--head", branch, "--json", "url",
                            "--jq", ".[].url"])
        pr = (self.logs / "existing.log").read_text().strip()
        if not pr:
            invoke("pr", ["gh", "pr", "create", "--base", "main", "--head", branch, "--title", title,
                          "--body", result.read_text()])
            pr = (self.logs / "pr.log").read_text().strip()
        invoke("merge", ["gh", "pr", "merge", pr, "--auto", "--squash"])
        return {"release": release, "pr": pr}

    def document(self):
        """Write the selection fixture, generated pages and the repository's change event."""
        title = f"docs: record qualification of Radiance {self.target}"
        if self.git("log", "-1", "--format=%s", "--fixed-strings", "--grep=" + title) == title:
            return
        if self.git("status", "--porcelain"):
            raise Stop("DOCS_FAILED", "dirty tree before generating evidence")
        for layout in sorted((self.root / "layouts/radiance/production").glob("*.yaml")):
            graph = self.out / "graphs" / (layout.stem + ".json")
            self.cmd("graph-" + layout.stem, [sys.executable, "tools/tests/release/shipped_graph_selections.py",
                     "--config", layout.stem, "--graph", graph], "DOCS_FAILED")
        self.cmd("public-pages", BC + ["feature-report", "--public-pages"], "DOCS_FAILED")
        self.cmd("check-pages", BC + ["feature-report", "--public-pages", "--check"], "DOCS_FAILED")
        try:
            from audiagentic.components.ledger import ledger_api
            from audiagentic.components.planning import planning_api
        except ImportError as exc:
            raise Stop("DOCS_FAILED", "AUDiaGentic planning and ledger are required") from exc
        items = set()
        for step in self.args.record_step:
            item, _, number = step.partition("/")
            if not re.fullmatch("[A-Z]+[0-9]+", item) or not number.isdigit():
                raise Stop("DOCS_FAILED", f"invalid --record-step {step}")
            data = planning_api.get_item(self.root, item)
            steps, count = re.subn(rf"^{number}\. \[[ x]\]", f"{number}. [x]", data["steps"], flags=re.MULTILINE)
            if count != 1:
                raise Stop("DOCS_FAILED", f"unknown step {step}")
            planning_api.update_item(self.root, item, {"steps": steps})
            items.add(item)
        ledger_api.record_change(self.root, {
            "change-class": "feature", "files": ["engines/radiance/recipes.toml", f"releases/{self.target}.json"],
            "plan-item-ids": sorted(items), "technical-summary": f"Qualify Radiance {self.target} across production layouts.",
            "user-summary-candidate": self.summary.splitlines()[0].removeprefix("## "),
        })
        self.git("add", "--", "docs", "layouts/radiance/graphs.json")
        self.git("commit", "-m", title)
