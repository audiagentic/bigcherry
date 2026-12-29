"""RUM70 step 6: the early warning for the public fork. Neither part needs a key or writes to the fork.

`preview BARE TAG` checks a tree that `engine-fork generate` made from a pull request. `watch` runs `engine-fork status`
against the public fork and keeps one issue that says when the fork is behind.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import tomllib
from datetime import UTC, datetime, timedelta

SOURCE = "audiagentic/bigcherry"
FORK = "https://github.com/audiagentic/bigcherry-radiance.git"
FORGE = "https://git.stilldeadco.de/audiagentic/bigcherry-radiance"
LABEL = "fork-watch"
TITLE = "The public Radiance fork is behind"
GRACE = timedelta(hours=24)  # a release the publisher has not had a day to take is not yet late
ATTEMPTS, PAUSE_S = 3, 240


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True)


def preview_problems(repo, tag):
    """What a generated tree is missing or holds too much of, by the engine.toml and component.toml it carries the release of."""
    info = json.loads(git(repo, "show", f"{tag}:bigcherry/publication.json"))
    files = git(repo, "ls-tree", "-r", "-z", "--name-only", f"{tag}:bigcherry").split("\0")
    declaration = tomllib.loads(git(".", "show", f"{info['commit']}:engines/radiance/engine.toml"))
    problems = []
    for name, path in declaration["components"].items():
        component = tomllib.loads(git(".", "show", f"{info['commit']}:{path}/component.toml"))
        if not component.get("experimental") and not any(f.startswith(path + "/") for f in files):
            problems.append(f"component {name} has no files")
    for path in declaration["fork"].get("exclude", []):
        if any(f == path or f.startswith(path + "/") for f in files):
            problems.append(f"excluded path is published: {path}")
    return problems


def run_status(command, attempts=ATTEMPTS, pause=PAUSE_S, run=subprocess.run, sleep=time.sleep):
    """(pending tags, errors). An unreachable host is usually the network, so it is tried again. The exit code alone
    does not say what happened: a traceback gives 1 like a reported error, so the JSON line decides."""
    for attempt in range(attempts):
        done = run(command, capture_output=True, text=True)
        try:
            report = json.loads(done.stdout.strip().splitlines()[-1])
            errors, pending = report["errors"], report["pending"]
        except (IndexError, KeyError, TypeError, ValueError):
            last = (done.stderr.strip().splitlines() or ["no output"])[-1]
            return [], [f"engine-fork status gave no report (exit {done.returncode}): {last[:300]}"]
        if not any("unreachable" in error for error in errors) or attempt == attempts - 1:
            return sorted({entry.split()[1] for entry in pending}), errors
        sleep(pause)


def verdict(pending, errors, published_at, now):
    """'current', 'young' (pending, but for less than a day) or 'late' (also any error)."""
    if errors:
        return "late"
    if not pending:
        return "current"
    return "late" if now - min(published_at[tag] for tag in pending) >= GRACE else "young"


def body(pending, errors, behind=()):
    lines = ["The fork watch compares the public fork with BigCherry's releases (RUM70). This text changes with them.", ""]
    if pending:
        lines += ["Releases that are not in the fork:", "", *(f"- {tag}" for tag in pending), ""]
    if errors:
        lines += ["Errors:", "", *(f"- {error}" for error in errors), ""]
    if behind:
        lines += ["Default branches to set:", "", *(f"- {entry}" for entry in behind), ""]
    if pending or errors:
        lines.append("A publisher pass (`engine-fork reconcile`, docs/reference/build/ENGINE_FORK.md) brings it up to date.")
    return "\n".join(lines) + "\n"


def update_issue(state, text, gh):
    """One issue, found by its label. Written only when its text changes; 'young' neither opens nor closes it."""
    found = json.loads(gh("issue", "list", "--label", LABEL, "--state", "open", "--json", "number,body", "--limit", "1"))
    if state == "young":
        return "left"
    if state == "current":
        if not found:
            return "left"
        gh("issue", "close", str(found[0]["number"]), "--comment", "The fork is up to date again.")
        return "closed"
    if not found:
        gh("label", "create", LABEL, "--force", "--description", "public fork watch (RUM70)", "--color", "B60205")
        gh("issue", "create", "--title", TITLE, "--label", LABEL, "--body", text)
        return "opened"
    if found[0]["body"].replace("\r\n", "\n").strip() == text.strip():
        return "left"
    gh("issue", "edit", str(found[0]["number"]), "--body", text)
    return "updated"


def gh(*args):
    repository = [] if args[0] == "api" else ["--repo", os.environ.get("GITHUB_REPOSITORY", SOURCE)]
    return subprocess.check_output(["gh", *args, *repository], text=True, timeout=120)


def watch(engine, upstream):
    os.environ["BC_FORK_GITHUB"] = FORK
    # The new host is compared once the publisher can write it: the workflow says whether its token is set (RUM78).
    if os.environ.get("BC_WATCH_FORGE") == "true":
        os.environ["BC_FORK_FORGE"] = FORGE
    else:
        os.environ.pop("BC_FORK_FORGE", None)
    for name in ("BC_FORK_FILES", "BC_FORK_SSH_KEY", "RADIANCE_HOST_TOKEN",
                 "RADIANCE_GITHUB_ADMIN_TOKEN"):
        os.environ.pop(name, None)
    pending, errors = run_status(
        [sys.executable, "-m", "bigcherry", "--engine", engine, "engine-fork", "status", "--upstream", upstream])
    published_at = {
        tag: datetime.fromisoformat(json.loads(gh("api", f"repos/{SOURCE}/releases/tags/{tag}"))["published_at"])
        for tag in pending
    }
    state = verdict(pending, errors, published_at, datetime.now(UTC))
    # RUM78: a default branch that could not be moved is for the owner, not a failed run
    from . import engine_fork_default

    behind = engine_fork_default.problems(
        {host: os.environ["BC_FORK_" + host] for host in ("FORGE", "GITHUB") if "BC_FORK_" + host in os.environ},
        about=engine_fork_default.about_text())
    if behind:
        state = "late"
    done = update_issue(state, body(pending, errors, behind), gh)
    print(json.dumps({"state": state, "issue": done, "pending": pending, "errors": errors, "default_branch": behind}))
    return 1 if errors else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    preview = actions.add_parser("preview")
    preview.add_argument("repo")
    preview.add_argument("tag")
    watching = actions.add_parser("watch")
    watching.add_argument("--engine", required=True)
    watching.add_argument("--upstream", required=True)
    args = parser.parse_args(argv)
    if args.action == "watch":
        return watch(args.engine, args.upstream)
    problems = preview_problems(args.repo, args.tag)
    print("\n".join(problems) or "preview tree: every component is there and no excluded path")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
